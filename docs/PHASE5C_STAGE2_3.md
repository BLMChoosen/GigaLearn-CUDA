# Phase 5C — Stage 2 Freestyle RL & Stage 3 Style Self-Play with External Pool

Phase 5C completes **Stage 2 (focused freestyle RL)** and **Stage 3 (style residual +
self-play with an external checkpoint pool)** of the three-stage pipeline:

1. **Stage 1 — Imitation (`docs/PHASE5B_IMITATION.md`):** inverse dynamics + behavioral cloning,
   exported as a portable uncompressed `.npz` policy bundle (already implemented in Phase 5B).
2. **Stage 2 — Freestyle RL:** BC warm-start (`--init-policy-weights`), 13-mutator curriculum,
   explicit mechanical/esthetic reward terms (`flip_reset`, `double_tap`, `double_tap_goal`,
   `musty_flick`, `mechanical_goal`, `air_time`) and anti-reward-hacking penalty
   (`penalty_weights.spin_without_touch`), with per-term GPU telemetry, guard evaluation and
   supervisor supervision.
3. **Stage 3 — Style self-play with external pool:** long RL with a **style residual** over the
   competitive base (`goal`/`touch`), self-play against historical snapshots and a validated pool
   of frozen external checkpoints (BC `.npz` and PPO `.pt`), pool ELO/win-rate persistence,
   guard evaluation and checkpoint promotion.

Frozen interfaces (config keys, CLI flags, structs, metrics, pool manifest, supervisor bounds)
are defined in [`PHASE5C_CONTRACTS.md`](PHASE5C_CONTRACTS.md). Architectural decisions are recorded
in [`DECISIONS.md`](DECISIONS.md) (ADR-011). Operational commands and gates are in
[`PHASE5C_RUNBOOK.md`](PHASE5C_RUNBOOK.md) and [`PHASE5B_RUNBOOK.md`](PHASE5B_RUNBOOK.md).

**Status:** local scope (Gate 5C-1) covers code, CTest/pytest suites, config templates and RTX 5060
smoke/benchmark measurements. Real Stage 2 training on RTX 4000 Ada (Gate 5C-2) and Stage 3 on
L40S (Gate 5C-3) remain pending server execution and the Phase 5B gates 5B-1/5B-2; W4 (single
padded multi-mode policy) is deferred to Phase 5D (ADR-011). Local measurement results are
recorded in [`BENCHMARKS.md`](BENCHMARKS.md); no numbers in this document are invented.

---

## 1. Scope, Modes & Invariants

### 1.1 Per-mode operation (D1)

Policies and pools are **per mode** (`1v1`, `2v2`, optional `3v3`; `1v0` remains unchanged):

| Mode | `cars_per_env` (`C`) | `obs_dim = 51 + 19*C` | Policy / pool |
| :--- | ---: | ---: | :--- |
| `1v0` | 1 | 70 | unchanged |
| `1v1` | 2 | 89 | own policy + own `pool.json` + own `POOL_STATE.json` |
| `2v2` | 4 | 127 | own policy + own `pool.json` + own `POOL_STATE.json` |
| `3v3` (optional) | 6 | 165 | own policy + own `pool.json` + own `POOL_STATE.json` |

A single padded multi-mode policy (`DefaultObsPadded` + active-car masks through
PPO/GAE/self-play/guard/bridge — optional W4) is **not** part of Phase 5C and is deferred to
Phase 5D (decision-gated; see ADR-011 and the plan). Each mode uses its own run directory,
config template, checkpoint folder, pool manifest and `POOL_STATE.json`. Per-mode operation
requires no `RLBot-CUDA` bridge changes.

### 1.2 Invariants

- **Zero-copy VRAM hot path / CUDA Graph:** new detector events, reward terms and telemetry are
  device-side only, fixed-address buffers, no host syncs/allocations/copies inside rollout or
  training steps. New weights and `self_play.pool_fraction` / `pool_sampling` hot-reload between
  updates without recapturing the CUDA Graph.
- **Single detection source of truth:** `mechanic_detector` detects; the reward kernel only
  consumes `MechanicStepEvents`. No duplicated detection logic in rewards.
- **Defaults preserve legacy behavior:** all new reward/penalty weights default to `0.0`,
  `self_play.pool_fraction` defaults to `0.0`, `pool_sampling` defaults to `"uniform"`. A run with
  no new weights and no pool behaves like Phase 5A/5B.
- **Read-only oracles:** the five sibling repositories (`RocketSim`, `RocketSim-Original`,
  `RLGym-CUDA`, `RLGym-Original`, `GigaLearn-Original`) are never modified.

---

## 2. Hot-Path Architecture

### 2.1 `GpuEnvSet::step_core()` order (D3)

The detector runs **before** rewards in `step_core()` so the reward kernel can consume the current
step's events without a second detection pass:

```text
1. launch_snapshot_pre_step(...)                 // pre-step ball vel, boost, demo flags, event counters
2. SimContext::Step(batch, actions, stream)      // advance tick_skip physics ticks
3. launch_compute_deltas_and_terminals[_device]  // delta_touches/shots/saves/goals/assists/demos,
                                                 //   episode timers, terminated/truncated/reset_mask
4. launch_update_mechanic_detectors[_raw](..., d_step_events)
                                                 // writes MechanicStepEvents[car_idx] for every active car
                                                 //   on every call (overwrites; no stale values)
5. launch_compute_rewards_fused[_device](..., d_step_events, d_telemetry)
                                                 // adds mechanical/penalty terms via accumulate_reward_term
                                                 //   and accumulates RewardTermTelemetry device-side
6. obs / action masks; resets (reset_masked / reset_mechanic_counters at boundaries)
```

All kernels are launched on the caller-owned non-default stream. `MechanicDetectorBuffers` gains
`DeviceBuffer<MechanicStepEvents> step_events` allocated for `num_envs * cars_per_env` and zeroed
by `zero_async(stream)`. `launch_update_mechanic_detectors_raw(...)` and
`launch_update_mechanic_detectors(...)` gain a **trailing optional** parameter
`MechanicStepEvents* d_step_events = nullptr` (after `cudaStream_t stream`). When non-null the
kernel writes `d_step_events[car_idx]` for every active car on every call; when null the 5A
behavior is unchanged. `MechanicDetectorEnvState`/`CarState` keep per-env/per-car timer and streak
state (POD, fixed addresses).

`GpuEnvSet` owns `DeviceBuffer<RewardTermTelemetry> reward_term_telemetry_` (fixed address), passes
`detector_buffers_.step_events.data()` and the telemetry buffer to the reward kernel, and exposes:

- `reset_reward_term_telemetry()`
- `read_reward_term_telemetry(RewardTermTelemetry&) const`
- `d_reward_term_telemetry()`

`reset_mechanic_counters()` also zeroes the reward-term telemetry. `reset_masked()` zeroes
per-env/per-car detector state only for masked envs and never clears aggregate counters/telemetry
(same split as Phase 5A). Host reads happen only at update/eval boundaries — never inside a
rollout step.

**Host-launch validation:** `launch_compute_rewards_fused(...)` and
`launch_compute_rewards_fused_device(...)` gain trailing optional parameters
`const MechanicStepEvents* d_step_events = nullptr, RewardTermTelemetry* d_telemetry = nullptr`.
In the host launch, if any new reward term weight or the penalty is non-zero and
`d_step_events == nullptr`, `std::invalid_argument` is thrown. The device path treats null
`d_step_events` as all-zero flags and null `d_telemetry` as no telemetry accumulation.

### 2.2 `MechanicStepEvents` — per-car, per-step flags

`MechanicStepEvents` is an 8-byte POD struct with one entry per car in `[total_cars]` (overwritten
every call, no stale values):

| Field (`uint8_t`) | Kind | Emission / condition |
| :--- | :--- | :--- |
| `air_dribble_event` | one-shot | Existing 5A detector event: emitted on the single touch where the airborne touch streak reaches 3 (qualifying touch: `delta_touches > 0`, airborne, ball `z >= 250`; touch gap `<= 1.25 s`; reset on ground/low ball/gap). |
| `flip_reset_event` | one-shot | Flag-transition detector: emitted on the contact step where the RocketSim flip/jump flags transition from used-in-air back to restored (`has_jumped`/`has_double_jumped`/`has_flipped`), with airborne car, `delta_touches > 0`, ball `z >= 250`; `0.5 s` cooldown. Heuristic limitation documented in §7. |
| `double_tap_event` | one-shot | Emitted on the second aerial touch of the same car in the double-tap state machine (stage 2 → event): aerial touch → backboard contact (`\|ball.y\| >= 4300`, `ball.z > 650`, approach/reversal or `\|y\| >= 4900`) → second aerial touch within the `3.0 s` window; `0.5 s` cooldown. |
| `double_tap_goal_event` | one-shot | Emitted on the car whose follow-up goal timer matched and was cleared by a goal (deduplicated per goal; follow-up window `2.0 s`). |
| `musty_event` | one-shot | Emitted when the musty-flick heuristic fires: touch within `220` UU, flipping/`has_flipped`, inverted/tilted geometry (`up.z <= 0.35` or `dot(up, ball-car) <= 0.25`), `\|Δv_ball\| >= 550` UU/s with `Δv.z >= 150` or `dot(Δv, forward) <= -150`, `0.75 s` cooldown. Heuristic limitation documented in §7. |
| `mechanical_goal_event` | one-shot | Emitted for **every car of the scoring team** on a goal when `team_mech_window[scoring_team] > 0` (any mechanical event by that team within the trailing `5.0 s` window; same-step events included). |
| `air_time_step` | per-step | `1` when `airborne && ball.z >= 250 && dist(car, ball) <= 450` (`kAirTimeMinBallHeight = 250.0f`, `kAirTimeMaxBallDist = 450.0f`). This gate is baked into the step event so the reward does not pay for hovering far from the ball. |
| `spin_without_touch_step` | per-step | `1` when `airborne && \|ang_vel\| >= 2.5 rad/s && no recent touch` (no touch in the last `1.0 s`; identical condition used for `spin_without_touch_pct`; a car that never touched counts immediately, a touch resets a `1.0 s` grace period). |

Detector constants live in `include/gigalearn_cuda/mechanic_detector.cuh` and are unchanged from
Phase 5A except the new `air_time` gate constants in the `mechanic_detector` namespace. All timers
advance by `tick_skip` physics ticks per agent step (`120` ticks = `1 s`); detection granularity is
one agent step. Aggregate counters (`MechanicEventCounters`) remain deterministic (order-independent
`atomicAdd` on `uint64_t`) and are read only at update/eval boundaries.

The 5A aggregate metrics remain available in `metrics.jsonl`: `air_dribble_events`,
`flip_reset_events`, `double_tap_events`, `double_tap_goals`, `musty_flick_events`,
`mechanical_goals`, `mechanical_goal_pct`, `air_time_pct`, `spin_without_touch_pct`.

### 2.3 Reward terms & formulas (D2)

New `RewardConfig` structs (`include/gigalearn_cuda/terminal_reward.cuh`):

```cpp
struct MechanicEventRewardConfig { float weight = 0.0f; ZeroSumTermConfig zero_sum{}; };
struct AirTimeRewardConfig {
    float weight = 0.0f;
    float min_ball_height = 250.0f;  // informational; gate is in MechanicStepEvents::air_time_step
    float max_ball_dist = 450.0f;
    ZeroSumTermConfig zero_sum{};
};
struct SpinWithoutTouchPenaltyConfig { float weight = 0.0f; ZeroSumTermConfig zero_sum{}; };
```

`RewardConfig` adds `flip_reset`, `double_tap`, `double_tap_goal`, `musty_flick`,
`mechanical_goal` (`MechanicEventRewardConfig`), `air_time` (`AirTimeRewardConfig`) and
`penalty_spin_without_touch` (`SpinWithoutTouchPenaltyConfig`). `apply_global_zero_sum()` also
updates all new terms, and `apply_dynamic_config()` maps the global
`{zero_sum, team_spirit, opponent_scale}` into every new term.

| Config key | Source `MechanicStepEvents` flag | Semantics | Per-car raw term |
| :--- | :--- | :--- | :--- |
| `reward_weights.flip_reset` | `flip_reset_event` | one-shot event | `1.0` on event step, else `0.0` |
| `reward_weights.double_tap` | `double_tap_event` | one-shot event | `1.0` on event step |
| `reward_weights.double_tap_goal` | `double_tap_goal_event` | one-shot event | `1.0` on event step |
| `reward_weights.musty_flick` | `musty_event` | one-shot event | `1.0` on event step |
| `reward_weights.mechanical_goal` | `mechanical_goal_event` | one-shot event | `1.0` on goal step for scoring-team cars |
| `reward_weights.air_time` | `air_time_step` | per-step, gated | `1.0` on each eligible agent-step |
| `penalty_weights.spin_without_touch` | `spin_without_touch_step` | per-step penalty | `1.0` on each eligible agent-step |

`air_dribble_event` is emitted for completeness; the existing `reward_weights.air_dribble` term
keeps its own streak-based `AirDribbleRewardConfig` behavior.

Every term is applied with the shared helper `accumulate_reward_term(total_reward, term_vals,
car_team, count_team, cars_per_env, weight, zero_sum)`:

- **Zero-sum disabled (`zero_sum = false`):**
  - positive term: `total_reward[c] += weight * term[c]`
  - penalty: `total_reward[c] -= weight * term[c]`
- **Zero-sum enabled (`zero_sum = true`):** with `sum_team[t] = Σ_{c: team(c)=t} term[c]`,
  `avg_team[t] = sum_team[t] / max(count_team[t], 1)`,
  `zs_val[c] = term[c] * (1 - team_spirit) + avg_team[team(c)] * team_spirit
  - avg_team[1 - team(c)] * opponent_scale`:
  - positive term: `total_reward[c] += weight * zs_val[c]`
  - penalty: `total_reward[c] -= weight * zs_val[c]`

Because every term goes through `accumulate_reward_term`, the new terms are fully compatible with
`zero_sum`, `team_spirit` and `opponent_scale` in `1v1`, `2v2` and `3v3`. The penalty is stored as
a non-negative weight in the separate top-level `penalty_weights` section and **subtracted** from
the reward. All weights are clamped to `[0, 100]`; non-finite values reject the config file.

### 2.4 Per-term telemetry (`RewardTermTelemetry`)

`include/gigalearn_cuda/terminal_reward.cuh` defines:

```cpp
struct RewardTermTelemetry {
    float sum_reward_flip_reset;
    float sum_reward_double_tap;
    float sum_reward_double_tap_goal;
    float sum_reward_musty_flick;
    float sum_reward_mechanical_goal;
    float sum_reward_air_time;
    float sum_penalty_spin_without_touch;
};
```

- **Device level (kernel sums):** the reward kernel accumulates per-agent-step **rollout sums** of
  raw weighted term magnitudes (`weight * raw_term[c]`, before zero-sum/team-spirit redistribution)
  into the `sum_*` fields of the single fixed-address `RewardTermTelemetry` buffer using
  warp/block-reduced `atomicAdd` — no host sync, CUDA-Graph safe. The penalty term is accumulated
  as a positive magnitude (`weight * spin_without_touch_step`) although it is **subtracted** from
  the reward. The buffer is zeroed by `reset_mechanic_counters()` (with the counters) and
  independently by `reset_reward_term_telemetry()`.
- **Learner / metrics level (means):** at the update/eval boundary the learner reads
  `RewardTermTelemetry` and `MechanicEventCounters` once, then emits each `metrics.jsonl` value as
  the **mean raw weighted term magnitude per agent-step before zero-sum redistribution**:
  `sum(weight * raw_term[c]) / total_agent_steps`, dividing each device sum by
  `MechanicEventCounters.total_agent_steps` (the detector's agent-step denominator over the rollout
  window; guarded by `max(total_agent_steps, 1)`). Penalty telemetry is reported as a positive
  magnitude. Zero-sum/team-spirit redistribution changes which car receives reward but never
  changes the recorded raw telemetry.
- `metrics.jsonl` keys (always emitted, finite, `0.0` when the term is inactive):
  `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`, `reward_musty_flick`,
  `reward_mechanical_goal`, `reward_air_time`, `penalty_spin_without_touch`.
- These per-term keys let the supervisor and the optional anti-reward-hacking guard see the actual
  reward mix (e.g. `reward_air_time` dominating while no mechanic events fire) without changing
  the reward definition.

### 2.5 Hot-reload & `PackedDynamicConfig`

The new weights are dynamic config fields (`DynamicRewardWeightsConfig`,
`DynamicPenaltyWeightsConfig`, `DynamicSelfPlayConfig.pool_fraction/pool_sampling`). They are
packed into `PackedDynamicConfig` for NCCL broadcast:

- `reserved[4]` (was `reserved[5]`) + `uint8_t pool_sampling` (enum ordinal `Uniform=0`, `Elo=1`,
  `Latest=2`, `Weighted=3`).
- New floats: `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`,
  `reward_musty_flick`, `reward_mechanical_goal`, `reward_air_time`,
  `penalty_spin_without_touch`, `self_play_pool_fraction`.
- `mutator_weights[13]` is unchanged; `static_assert`s for trivially copyable + standard layout
  remain in force. `pack_dynamic_config` / `unpack_dynamic_config` round-trip every new field.
- Reloading `config.json` between updates applies new weights on the next update without
  recapturing the CUDA Graph. Pool path / skip / max entries are structural CLI (see §3.2).

---

## 3. External Checkpoint Pool & Self-Play (D5)

### 3.1 Manifest `pool.json` (version 1) & directory layout

```json
{
  "version": 1,
  "mode": "1v1",
  "entries": [
    {
      "id": "bc_stage1_v1",
      "path": "bc/policy.npz",
      "weight": 1.0,
      "elo": 1000.0,
      "tag": "bc",
      "source": "stage1_bc",
      "topology": {"optional": "informational"}
    },
    {
      "id": "stage2_1v1_100k",
      "path": "ckpt_stage2_100k",
      "weight": 1.0,
      "elo": 1042.5,
      "tag": "stage2",
      "source": "runs/stage2_1v1"
    }
  ]
}
```

| Field | Required | Rule |
| :--- | :---: | :--- |
| `version` | yes | must be `1` |
| `mode` | yes | must equal the active trainer mode (`1v1`, `2v2`, `3v3`, ...) |
| `entries[]` | yes | array of entries; each `id` non-empty and unique within the manifest |
| `entries[].path` | yes | relative to the manifest's directory, or absolute; either a checkpoint directory or an uncompressed BC `.npz` bundle |
| `entries[].weight` | no | default `1.0`; finite, `>= 0` |
| `entries[].elo` | no | default `1000.0`; finite |
| `entries[].global_steps` | no | optional non-negative integer used by `latest` sampling; absent/invalid = `-1` |
| `entries[].tag`, `source` | no | optional informational strings |
| `entries[].topology` | no | optional informational metadata; validation always reads the actual files |

Entry layouts:

```text
pool_dir/                          # --opponent-pool pool_dir (directory containing pool.json)
  pool.json
  bc/policy.npz                    # .npz entry: uncompressed policy bundle from Phase 5B
  ckpt_stage2_100k/
    POLICY.pt                      # required for checkpoint-directory entries
    SHARED_HEAD.pt                 # required iff the topology has a shared head
    TRAIN_STATE.json               # optional; validated when present
```

### 3.2 CLI flags & config

| CLI flag | Default | Meaning |
| :--- | :--- | :--- |
| `--opponent-pool <path>` | none | `pool.json` file or a directory containing `pool.json` |
| `--pool-sampling <mode>` | `uniform` | `uniform\|elo\|latest\|weighted` (invalid value rejected) |
| `--pool-skip-incompatible` | off | skip incompatible entries with a warning on stderr instead of failing |
| `--pool-max-entries <N>` | `0` | maximum pool entries loaded (`0` = unlimited) |

`--pool-sampling` overrides the config's initial `self_play.pool_sampling`; without either the
initial mode is `uniform`. `PolicyVersionConfig` additions: `opponent_pool`, `pool_sampling`,
`pool_skip_incompatible`, `max_pool_entries`, `pool_fraction`. Dynamic config exposes `self_play.pool_sampling`
(`uniform|elo|latest|weighted`, default `uniform`, hot-reloadable) and
`self_play.pool_fraction` (`[0, 1]`, default `0.0`, hot-reloadable). `--opponent-pool`,
`--pool-skip-incompatible` and `--pool-max-entries` are **structural CLI**: the pool is loaded once
by the `Learner` after the active model topology exists
(`load_opponent_pool(template_models, active_mode)`) and is not hot-reloadable. Changing
`pool_fraction` / `pool_sampling` via `config.json` calls `set_pool_params(pool_fraction,
sampling)` and applies on the next update without graph recapture.

Other `PolicyVersionManager` pool API: `pool_entries()`, `pool_size()`, `has_opponents()`,
`last_selected_opponent_id()`, `clear_last_selection()`, `pool_elo()`,
`last_pool_win_rate()` (`-1` before first pool match), `pool_fraction()`, `pool_sampling()`.

### 3.3 Validation rules (mandatory)

Pool entries are loaded **frozen**: only policy weights (+ optional shared head) are loaded; no
critic, no optimizer state.

1. **Manifest:** `version == 1`; manifest-level `mode` must match the active mode; each `id`
   non-empty and unique; `weight` finite `>= 0`; `elo` finite; `entries` must be an array.
2. **Checkpoint directory (`.pt`):**
   - `POLICY.pt` is required.
   - `SHARED_HEAD.pt` must exist iff the topology has a shared head (presence must match).
   - If `TRAIN_STATE.json` is present, validate `obs_dim`, `num_actions`, `mode` (when non-empty),
     `policy_layer_sizes`, `shared_head_layers` / `has_shared_head`, `activation`, `add_layer_norm`
     (LayerNorm), and `residual` against the active topology.
   - If `TRAIN_STATE.json` is absent, validate weights strictly by loading into a cloned
     policy(+shared_head) template `ModelSet`: any missing/extra key or shape mismatch is
     incompatible.
3. **BC `.npz` bundle:** reuse the Phase 5B `load_policy_weights_npz` validation/load path into a
   cloned policy(+shared_head) template. Metadata (`obs_dim`, `num_actions`, `policy_layer_sizes`,
   `activation`, `layer_norm`, `residual`, `shared_head`, `shared_head_layers`, `mode`,
   `normalize_obs=false`) must match the active topology and mode; shared-head weight presence
   must match.
4. **Incompatible entry behavior:** by default throw a clear `std::runtime_error` naming the entry
   `id` and the mismatch reason. With `--pool-skip-incompatible` (`pool_skip_incompatible = true`),
   log a warning to stderr and skip the entry; valid entries still load.
5. `--pool-max-entries N` (when `> 0`) bounds the number of pool entries loaded, limiting VRAM use.

### 3.4 Sampling modes & conditional `pool_fraction`

Sampling formulas over the `N` loaded pool entries (`i = 0..N-1`):

| Mode | Probability |
| :--- | :--- |
| `uniform` (default) | `p_i = 1 / N` |
| `weighted` | `p_i ∝ entry.weight` (non-negative); fallback to `uniform` if total `<= 0` |
| `elo` | `p_i ∝ 10^(entry.elo / 400)` (stabilized as `10^((elo - max_elo) / 400)` before exponentiating) |
| `latest` | deterministic: entry with highest `global_steps` (manifest field) when present, else the last manifest entry |

Conditional selection in `select_opponent_and_copy` (applies only on self-play updates selected by
`self_play.chance`):

- When `pool_fraction > 0` and the pool is non-empty, choose the external pool with conditional
  probability `pool_fraction`; otherwise use the run's snapshot `versions_` (when available).
- If `versions_` is empty and `pool_fraction > 0`, choose the pool directly (with pool non-empty).
- `pool_fraction == 0` with non-empty `versions_` must behave **exactly** like legacy snapshot
  selection (no extra RNG draws).
- When the pool is selected, its frozen weights are copied **in-place** into the pre-allocated
  `frozen_opponent_models_` buffer via `copy_policy_weights` (no reallocation; CUDA-Graph safe —
  selection happens on the CPU before the rollout graph replays).
- `last_selected_opponent_id()` returns the selected pool entry id when the last self-play
  selection came from the pool, otherwise `""`. `clear_last_selection()` resets it each update.
  `has_opponents()` reports `versions_` non-empty or a usable pool (`pool_` non-empty and
  `pool_fraction > 0`).

Typical Stage 3 setting: `self_play.chance = 0.25`, `self_play.pool_fraction = 0.5` → 25% of
updates are self-play, and about half of those face the external pool (≈12.5% of all updates)
once snapshot `versions_` exist. With an empty pool or `pool_fraction = 0`, behavior is identical
to the legacy snapshot self-play; when `versions_` is empty and `pool_fraction > 0`, every
self-play update uses the pool directly.

### 3.5 ELO, persistence & metrics

- **Skill/ELO:** when skill evaluation is enabled (`--elo`) and the pool is non-empty,
  `run_skill_matches` also runs one evaluation burst against a sampled pool entry — even if
  `versions_` is empty. It updates the current `"pool"` rating in `cur_ratings_` (saved with the
  other ratings in `SKILL_RATINGS.json`) and the selected entry's ELO using standard ELO
  `K = skill.rating_inc`; entry ELOs are persisted by `save_checkpoint` in `POOL_STATE.json`, and
  the new `SkillMatchResult` fields are filled: `pool_ran`, `pool_win_rate` (`-1` when not run or
  no goals), `pool_elo` (default initial rating), `pool_elo_delta`, `pool_opponent_id`.
  Existing snapshot ELO behavior is unchanged when the pool is empty.
- **Persistence:** `save_checkpoint` writes `<folder>/POOL_STATE.json` when the pool is non-empty:

  ```json
  {"version": 1, "entries": {"bc_stage1_v1": {"elo": 1012.5}, "stage2_1v1_100k": {"elo": 987.5}}}
  ```

  `load_checkpoint` / `rollback_to_checkpoint` restore ELOs for matching entry ids (unknown ids in
  the state file are ignored). Pool models themselves are re-loaded from the manifest, not from
  the checkpoint.
- **`metrics.jsonl` pool keys** (emitted only when pool entries > 0):
  - `pool_entries` (int): number of loaded pool entries.
  - `pool_elo` (float): current `"pool"` rating (initial default rating when not yet measured).
  - `pool_win_rate` (float): last pool match win rate (`-1` when not yet run / no goals).
  - `pool_selected_id` (JSON string): selected pool entry id if the pool was used in self-play
    this update, otherwise `""`.

### 3.6 `tools/checkpoint_pool.py` & promotion workflow

`tools/checkpoint_pool.py` is a standalone Python utility (stdlib only; numpy is not required) with
these subcommands:

```text
validate --pool <pool.json> [--active-mode <mode>] [--json]
build    --pool <pool.json> [--mode <mode>] [--entry ID=PATH[:WEIGHT[:ELO[:TAG]]]]...
         [--entries <JSON|FILE|SPECS>] [--entries-json <JSON|FILE>]
         [--from-runs <dir> ...] [--force] [--json]
add      --pool <pool.json> --id <id> --path <path> [--weight W] [--elo E] [--tag T] [--source S]
         [--force] [--json]
list     --pool <pool.json> [--json]
promote  --pool <pool.json> --runs-dir <dir> [--top N] [--min-freestyle F] [--min-elo E]
         [--dry-run] [--force] [--json]
```

`build` creates a new manifest from explicit entries (`--entry` / `--entries` / `--entries-json`)
and/or `--from-runs` auto-discovery (`--force` overwrites an existing manifest). `add` validates and
appends one entry (`--force` replaces a duplicate id); `promote` ranks run checkpoints by
`guard_freestyle_score` then ELO and appends the selected entries (`--dry-run` only reports).
Validation reads the `.npz` stored `metadata` entry (uncompressed ZIP only) and `.pt`
`TRAIN_STATE.json` when present; it exits non-zero on an invalid manifest or incompatible entry.
Exact flags are documented by `--help` and covered by Python tests.

**Promotion workflow (manual/scripted, not an automatic C++ curriculum state machine):**

1. Train Stage 2/Stage 3 with checkpoints enabled (`--save <run>/ckpt`). Each checkpoint contains
   `POLICY.pt`, optional `SHARED_HEAD.pt`, `TRAIN_STATE.json`, guard anchor and `POOL_STATE.json`
   (when a pool is in use).
2. Review the run's `metrics.jsonl`: finite values and `nan_count = 0`; `guard_winrate` /
   `guard_freestyle_score` stable (no >15% guard regression); improving `mechanical_goal_pct` /
   freestyle events; controlled `spin_without_touch_pct`; acceptable `pool_win_rate` / `pool_elo`
   when available.
3. Promote the best checkpoints into the per-mode pool with `promote` (optionally `--dry-run`
   first, thresholded by `--min-freestyle` / `--min-elo`, capped with `--top N`), or add a
   specific checkpoint with `add`. Keep the BC `.npz` and early Stage 2 checkpoints for pool
   diversity.
4. Validate the manifest (`validate --pool ... --active-mode <mode> --json`) and fix any path,
   duplicate id, weight/ELO, mode or topology issue before launching Stage 3.
5. Launch Stage 3 with `--opponent-pool <pool_dir>` (or path to `pool.json`) and
   `--pool-sampling uniform|elo|latest|weighted`; the config template also supplies
   `self_play.pool_fraction` and `pool_sampling`. For `elo` sampling to be meaningful, run with
   `--elo` so pool matches update entry ELO; with identical initial ELOs `elo` sampling is
   equivalent to uniform until matches are evaluated.
6. Maintain one pool directory/manifest/`POOL_STATE.json` **per mode**; repeat promotion
   periodically during long runs.

---

## 4. Curriculum: Stage 2 Explore → Stage 2 Balanced → Stage 3

### 4.1 Shipped config templates

The following frozen file names exist under `configs/` (the shipped JSON files are authoritative):

| File | Mode | Purpose |
| :--- | :---: | :--- |
| `configs/stage2_1v1_explore.json` | `1v1` | Stage 2 exploration: 75/25 setup-heavy curriculum, light mechanical reward weights |
| `configs/stage2_2v2_explore.json` | `2v2` | Stage 2 exploration (2v2, `num_envs = 64`) |
| `configs/stage2_1v1.json` | `1v1` | Stage 2 balanced 60/40 curriculum with moderate mechanical reward weights |
| `configs/stage2_2v2.json` | `2v2` | Stage 2 balanced 60/40 curriculum (2v2, `num_envs = 64`) |
| `configs/stage3_1v1.json` | `1v1` | Stage 3 style residual + self-play/pool (`pool_fraction = 0.5`, `pool_sampling = "elo"`) |
| `configs/stage3_2v2.json` | `2v2` | Stage 3 style residual + self-play/pool (2v2, `num_envs = 64`) |
| `configs/stage3_3v3.json` | `3v3` (optional) | Stage 3 style residual + self-play/pool (3v3, `num_envs = 32`) |

All templates use the 13 Phase 5A mutators, `structural.mode`/`num_envs` matching the mode
(`128` 1v1, `64` 2v2, `32` 3v3), `rollout_steps = 16`,
`hidden_dim = 1024`, `num_layers = 4`, `layer_norm = true` (the actual model topology comes from
CLI flags / checkpoint and must match the BC `.npz` or Stage 2 checkpoint), and PPO settings
`lr = 3e-4`, `policy_lr = 1e-5`, `critic_lr = 3e-4`, `shared_head_lr = 1e-5`, `ent_coef = 0.01`,
`gamma = 0.99`, `gae_lambda = 0.95`, `clip_range = 0.2`, `epochs = 3`, `minibatch_size = 16384`,
`vf_coef = 0.5`, `max_grad_norm = 0.5`.

### 4.2 Curriculum mixes (shipped weights)

**Stage 2 explore (`stage2_*_explore.json`): setups 0.75 / normal 0.25**

| Group | Mutator | Weight |
| :--- | :--- | ---: |
| Setups (0.75) | `aerial`, `air_dribble`, `double_tap`, `wall_play`, `wall_air_dribble`, `backboard_double_tap`, `hood_flick_musty` | `0.15`, `0.12`, `0.08`, `0.05`, `0.12`, `0.13`, `0.10` |
| Normal (0.25) | `kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`, `save_defense`, `replay` | `0.06`, `0.03`, `0.03`, `0.05`, `0.03`, `0.05` |

Replay bucket weights: `ground 0.10`, `aerial 0.40`, `wall 0.25`, `save 0.10`, `pre_goal 0.15`.

**Stage 2 balanced (`stage2_{1v1,2v2}.json`) and Stage 3 (`stage3_{1v1,2v2,3v3}.json`):
setups 0.60 / normal 0.40**

| Group | Mutator | Weight |
| :--- | :--- | ---: |
| Setups (0.60) | `aerial`, `air_dribble`, `double_tap`, `wall_play`, `wall_air_dribble`, `backboard_double_tap`, `hood_flick_musty` | `0.10`, `0.10`, `0.05`, `0.05`, `0.10`, `0.10`, `0.10` |
| Normal (0.40) | `kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`, `save_defense`, `replay` | `0.10`, `0.05`, `0.05`, `0.08`, `0.04`, `0.08` |

Replay bucket weights: `ground 0.15`, `aerial 0.35`, `wall 0.20`, `save 0.15`, `pre_goal 0.15`.

### 4.3 Recommended reward / penalty profile (shipped values)

Competitive base shared by all templates: `goal 10.0`, `concede_scale -1.0`, `touch 1.0`,
`velocity_ball_to_goal 0.5`, `velocity_player_to_ball 0.1`, `ball_speed 0.05`,
`boost_pickup 0.05`, `shot/save/assist/align_ball_goal/save_boost/demo = 0.0`,
`zero_sum true`, `team_spirit 0.2`, `opponent_scale 1.0`. `air_touch` and `air_dribble` are `0.3`
and `0.2` in Stage 2, raised to `0.5` and `0.5` in Stage 3.

| Key | Stage 2 explore | Stage 2 balanced | Stage 3 style residual |
| :--- | ---: | ---: | ---: |
| `reward_weights.flip_reset` | `0.2` | `0.5` | `3.0` |
| `reward_weights.double_tap` | `0.2` | `0.5` | `2.0` |
| `reward_weights.double_tap_goal` | `0.5` | `1.0` | `5.0` |
| `reward_weights.musty_flick` | `0.2` | `0.5` | `3.0` |
| `reward_weights.mechanical_goal` | `0.5` | `1.0` | `4.0` |
| `reward_weights.air_time` | `0.02` | `0.05` | `0.2` |
| `penalty_weights.spin_without_touch` | `0.02` | `0.05` | `0.1` |

- **Stage 2 explore** keeps mechanical rewards light to limit reward hacking/noisy gradients while
  the BC-warm-started policy adapts; the high setup/aerial curriculum gives frequent opportunities
  to practice mechanics.
- **Stage 2 balanced** raises rewards moderately and moves to the 60/40 setup/normal mix while
  keeping the competitive base (`goal 10`, `touch 1`) dominant.
- **Stage 3 style residual** raises the mechanical/esthetic terms and raises `air_touch`/`air_dribble`
  while the competitive base (`goal`/`touch`) and self-play against the pool preserve match
  competitiveness. The style is purely this explicit set of residual weights; there is no global
  style multiplier. `self_play` is `chance 0.25`, `pool_fraction 0.5`, `pool_sampling "elo"` in
  the shipped Stage 3 templates (`chance 0.25`, `pool_fraction 0.0`, `pool_sampling "uniform"` in
  Stage 2 templates).

Supervisor tuning should stay within bounds (§5) and preserve the competitive base; if
`guard_winrate` or `pool_win_rate` degrades, revert/reduce style weights rather than removing the
competitive terms.

### 4.4 Example commands

Stage 2 handoff from the Phase 5B BC bundle (1v1 shown; add `--config
configs/stage2_1v1_explore.json` first and switch to `configs/stage2_1v1.json` when mechanics and
guard metrics are stable):

```bash
gigalearn_cuda_train --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 524288 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --config configs/stage2_1v1_explore.json \
  --init-policy-weights build/phase5b_smoke/bc/policy.npz \
  --freeze-policy-updates 2 --policy-lr 1e-5 --critic-lr 3e-4 \
  --guard-eval --guard-interval 4 --guard-episodes 8 --guard-envs 16 \
  --cuda-graph --amp bf16 --metrics-file runs/stage2_1v1/metrics.jsonl \
  --save runs/stage2_1v1/ckpt
```

Stage 3 with an external pool (warm-start from a Stage 2 checkpoint via `--resume`; pool dir
contains `pool.json` for the active mode):

```bash
gigalearn_cuda_train --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 524288 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --config configs/stage3_1v1.json --resume runs/stage2_1v1/ckpt \
  --self-play --self-play-chance 0.25 --opponent-pool runs/pools/1v1 \
  --pool-sampling elo --pool-max-entries 16 \
  --elo --elo-interval 4 --guard-eval --guard-interval 4 --guard-episodes 8 --guard-envs 16 \
  --cuda-graph --amp bf16 --metrics-file runs/stage3_1v1/metrics.jsonl \
  --save runs/stage3_1v1/ckpt
```

(Windows/Linux executable paths, long Ada 4000/L40S schedules, VRAM/storage estimates and gate
checklists live in [`PHASE5C_RUNBOOK.md`](PHASE5C_RUNBOOK.md).)

---

## 5. Supervisor & Anti-Reward-Hacking Guard (D6/D7)

`tools/supervisor.py` remains the dynamic-config supervisor (rule/LLM/dry-run modes). It reads
`metrics.jsonl` and hot-reloads `config.json` within `PARAM_BOUNDS`.

### 5.1 New bounds & defaults

| Parameter | Bounds | Notes |
| :--- | :--- | :--- |
| `reward_weights.flip_reset`, `.double_tap`, `.double_tap_goal`, `.musty_flick`, `.mechanical_goal`, `.air_time` | `[0.0, 100.0]` | finite; relative per-window step `±25%`; max 2 deltas/window |
| `penalty_weights.spin_without_touch` | `[0.0, 100.0]` | stored as positive magnitude, subtracted from reward |
| `self_play.pool_fraction` | `[0.0, 1.0]` | conditional probability of external pool on self-play updates |

`default_dynamic_config()` includes all new keys, `penalty_weights.spin_without_touch` and
`self_play.pool_fraction` / `self_play.pool_sampling: "uniform"`. `self_play.pool_sampling` is a
string enum validated by C++; the supervisor passes it through rather than treating it as numeric.
Unknown or structural keys remain rejected.

### 5.2 Prompt / metrics table

The supervisor metrics table and the LLM prompt (`docs/SUPERVISOR_PROMPT.md`) include:

- `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`, `reward_musty_flick`,
  `reward_mechanical_goal`, `reward_air_time`, `penalty_spin_without_touch`;
- `pool_entries`, `pool_elo`, `pool_win_rate`, `pool_selected_id` when present;
- existing freestyle detectors (`air_dribble_events`, `flip_reset_events`, `double_tap_events`,
  `double_tap_goals`, `musty_flick_events`, `mechanical_goals`, `mechanical_goal_pct`,
  `air_time_pct`, `spin_without_touch_pct`) and `guard_*` metrics.

Existing guardrails stay active: max 2 deltas per window, `±25%` relative change limit, cooldown,
unknown/structural rejection, no-op fallback, `nan_count > 0` rollback, ELO-drop rollback, and
guard rollback when `guard_winrate` or `guard_freestyle_score` drops by strictly more than
`--rollback-guard-drop` (default `0.15` = 15%) while a post-edit evaluation is pending.

### 5.3 Optional anti-reward-hacking guard

Off by default (`--reward-hack-guard`); when disabled, `check_rollback` is identical to the
standard rollback behavior. CLI thresholds:

| Flag | Default | Meaning |
| :--- | ---: | :--- |
| `--reward-hack-guard` | off | enable the anti-reward-hacking rollback rules |
| `--reward-hack-spin-pct` | `25.0` | absolute `spin_without_touch_pct` threshold (%) |
| `--reward-hack-spin-rise` | `5.0` | required rise in percentage points vs baseline |
| `--reward-hack-airtime-dominance` | `0.8` | required `reward_air_time` share of `reward_*` magnitudes |

When enabled (and after the last rollback update), `check_rollback` appends a rollback reason
starting with:

1. **`reward_hacking_spin_without_touch`** — latest row has finite
   `spin_without_touch_pct >= reward_hack_spin_pct` **and** it rose by at least
   `reward_hack_spin_rise` percentage points compared with the earliest finite baseline row,
   while **neither** `air_dribble_events` nor `touches_per_min` increased (latest `<=` baseline;
   missing/non-finite values treated as `0`).
2. **`reward_hacking_air_time_dominance`** — latest row's `reward_air_time` magnitude share of
   the total `reward_*` term magnitudes (`reward_flip_reset + reward_double_tap +
   reward_double_tap_goal + reward_musty_flick + reward_mechanical_goal + reward_air_time`, using
   absolute values; missing/non-finite treated as `0`) is `>= reward_hack_airtime_dominance`
   (with `reward_air_time > 0` and total `> 0`) while
   `flip_reset_events + double_tap_events + musty_flick_events + air_dribble_events == 0`.

If a rule fires, the supervisor performs the standard rollback (restore `prev_config`, write
`rollback_request.json`, log the reason in `decision_log.md`). Reasons are combined with any
standard rollback reason when both fire. The rule and thresholds are also described in
`docs/SUPERVISOR_PROMPT.md` so the LLM can avoid spin/air-time farming strategies.

### 5.4 Promotion supervision

Promotion to the external pool is manual/scripted (see §3.6): periodically run
`checkpoint_pool.py promote --pool <mode-pool>/pool.json --runs-dir <run>` after checking guard and
competitiveness metrics, then validate. The supervisor does not edit pool manifests; its job is
only dynamic config tuning/rollback within `PARAM_BOUNDS`.

---

## 6. Evaluation & Guard Integration

- **Guard evaluation (`--guard-eval`)** is unchanged from Phase 5A: deterministic fixed-seed
  isolated env vs a frozen anchor, default `guard_episodes = 100`, producing `guard_winrate`,
  `guard_air_dribble_per_min`, `guard_flip_reset_per_min`, `guard_double_tap_per_min`,
  `guard_musty_per_min`, `guard_mechanical_goal_pct`, `guard_freestyle_score`, `guard_episodes`
  on evaluation updates. Guard anchor persistence (`<ckpt>/guard_anchor/POLICY.pt` +
  `SHARED_HEAD.pt`) and `TRAIN_STATE.json` fields are unchanged.
- **`--eval-only --eval-report <path>`** (Phase 5B) evaluates a BC `.npz` or checkpoint policy
  deterministically with no PPO updates; report fields (including freestyle detectors and
  `nan_count`) are unchanged and can be used to compare BC, Stage 2 and Stage 3 policies.
- **Combined metrics per update** in `metrics.jsonl`: core metrics + 5A detector metrics + new
  `reward_*`/`penalty_*` keys always emitted + `pool_*` keys when the pool is non-empty +
  `guard_*` keys on guard-eval updates. All keys are finite (`nan_count = 0` expected).
- **Competitiveness vs style:** `guard_winrate` (vs frozen anchor) and `guard_freestyle_score`
  protect against regression during tuning; `pool_win_rate` / `pool_elo` (when `--elo` and a pool
  are active) measure skill against external historical policies. Style progress is tracked by
  `guard_freestyle_score`, `guard_mechanical_goal_pct`, `mechanical_goal_pct`, mechanic event
  counters and `reward_*`/`penalty_*` telemetry; `spin_without_touch_pct` and the optional
  anti-hack guard detect aerial spin farming.
- **Stage 2/3 success criteria (qualitative):** topology-matched BC/checkpoint warm start; finite
  rows with `nan_count = 0`; valid checkpoints and working `--resume`; guard/freestyle metrics
  healthy with no >15% guard regression; mechanics improving while ELO/win-rate stays stable and
  `spin_without_touch_pct` controlled. Local smoke/benchmark measurements live in
  `docs/BENCHMARKS.md`; Gate 5C-2 (Ada 4000) and Gate 5C-3 (L40S) remain pending until executed.
- **Test coverage:** `gigalearn_cuda_phase5c` (`tests/test_phase5c.cu`, `TORCH=OFF`) covers
  `MechanicStepEvents`/detector contracts, reward/penalty/zero-sum/telemetry and config
  JSON/clamp/`PackedDynamicConfig` hot-reload contracts; `gigalearn_cuda_phase5c_torch`
  (`tests/test_phase5c_torch.cpp`, `TORCH=ON`) covers pool loading/validation, conditional
  selection/RNG equivalence, sampling modes, pool ELO and `POOL_STATE.json` persistence;
  `tests/python/test_phase5c_configs.py`, `test_phase5c_pool_tool.py` and
  `test_phase5c_supervisor.py` cover the shipped config templates, `tools/checkpoint_pool.py` CLI
  and supervisor bounds/prompt/anti-hack rules.

---

## 7. Limitations & Non-Goals

- **Heuristic detectors:** `flip_reset` is a flag-transition detector (RocketSim exposes no
  dedicated wheel-ball contact event; `is_on_ground` can read `1` on the contact tick so car
  center `z > 120` also qualifies as airborne, and ground/wall landings below `120` are not
  counted). `musty_flick` is a heuristic (distance, flip state, inverted/tilted geometry, ball
  velocity delta with upward/backward direction, `0.75 s` cooldown). `air_time` and
  `spin_without_touch` are gated per-step proxies (`airborne && ball.z >= 250 && dist <= 450`;
  `airborne && |ang_vel| >= 2.5 && no touch in 1.0 s`), not possession-exact. Detection granularity
  is one agent step. W0 validated these events/rewards with scripted scenarios in
  `tests/test_phase5c.cu` and preserved the 5A thresholds; rewards based on heuristics can be noisy
  or partially exploitable, so start with moderate weights, use per-term telemetry, guard
  evaluation and supervisor rollback.
- **Per-mode only:** policies, pools, `POOL_STATE.json` and configs are per mode; there is no
  cross-mode pool or single padded multi-mode policy until the W4/Phase 5D work is approved and
  implemented. `3v3` Stage 3 is optional.
- **Pool behavior:** pool entries load frozen policy (+ optional shared head) only — no critic or
  optimizer state; VRAM scales with the number of loaded entries (roughly ~10 MB fp32 per
  `[1024,1024,512,512]` policy — measure on target hardware; bound with `--pool-max-entries`).
  Incompatible entries fail hard unless `--pool-skip-incompatible` is passed. Pool ELO updates
  only when `--elo`/skill evaluation is enabled; with `elo` sampling and a fresh pool, equal
  initial ELOs behave like uniform sampling until matches update ratings. `latest` uses the
  manifest entry's `global_steps` when present, otherwise picks the last manifest entry.
- **Supervisor / curriculum:** the supervisor only tunes config fields within bounds; it does not
  change model topology, code, or pool manifests; the promotion workflow and Stage 2→3 transition
  are manual/scripted (no automatic C++ curriculum state machine). The anti-reward-hacking guard
  is opt-in (off by default).
- **Execution status:** local Windows/RTX 5060 work covers code, tests, configs and smoke/bench
  runs; real Stage 2 training requires the Phase 5B BC checkpoint (gates 5B-1/5B-2 pending on the
  L40S server) and Gate 5C-2 (Ada 4000), and Stage 3 requires Gate 5C-3 (L40S). No metrics are
  fabricated here; actual local measurements are recorded in `docs/BENCHMARKS.md` and server gate
  results in the runbook/report when available.
