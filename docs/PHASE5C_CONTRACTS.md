# Phase 5C — Frozen Contracts (W0)

This document freezes the names, keys, CLI flags, struct fields and semantics used by
the parallel Phase 5C workstreams. **Do not rename anything here**; all code, tests,
configs and docs must match. See `C:/Users/Choosen/.opencode/plan/fase-5c-implementacao.md`
for the full plan and `AGENTS.md` for repository invariants.

## 1. Decisions confirmed (D1–D6)

- **D1:** per-mode policies/pools (`1v1`, `2v2`, optional `3v3`). No padded multi-mode
  policy in Phase 5C (W4 deferred to Phase 5D and recorded in ADR-011).
- **D2:** positive reward terms in `reward_weights` (`[0, 100]`); penalty in a new
  `penalty_weights` section (`[0, 100]`), subtracted from the reward. All new terms are
  `zero_sum` / `team_spirit` / `opponent_scale` compatible and hot-reloadable.
- **D3:** `mechanic_detector` is the **single source of truth**. It emits per-car,
  per-step `MechanicStepEvents`; `step_core()` runs the detector **before** the reward
  kernel, and the reward kernel adds the mechanical/penalty terms using the same
  `accumulate_reward_term()` helper. No duplicated detection logic.
- **D4:** style = explicit weights in Stage 2/3 configs (residual over competitive
  `goal`/`touch`); no new global style multiplier.
- **D5:** external pool manifest `pool.json`; entries may point to a checkpoint
  directory (`POLICY.pt` + optional `SHARED_HEAD.pt` + optional `TRAIN_STATE.json`) or
  a BC `.npz` bundle. Mandatory validation of `obs_dim`, `num_actions`, topology
  (`layer_sizes`, activation, LayerNorm, residual, shared head) and `mode` (manifest
  level + `TRAIN_STATE.json` when present). Sampling `uniform` default, plus `elo`,
  `latest`, `weighted`. `self_play.pool_fraction` in `[0, 1]`.
- **D6/D7:** supervisor keeps cooldown/clamp/rollback (>15% winrate/freestyle + NaN),
  gains bounds for the new fields and an **optional** anti-reward-hacking rule
  (`--reward-hack-guard`).

## 2. Config JSON / `config.hpp` / `config.cpp`

New `reward_weights` keys (default `0.0`, clamped `[0, 100]`):

```
flip_reset, double_tap, double_tap_goal, musty_flick, mechanical_goal, air_time
```

New top-level config section (default `0.0`, clamped `[0, 100]`):

```json
"penalty_weights": { "spin_without_touch": 0.0 }
```

New `self_play` keys:

```json
"self_play": { "...": "...", "pool_fraction": 0.0, "pool_sampling": "uniform" }
```

`pool_sampling` accepts `uniform|elo|latest|weighted` (invalid values throw
`std::invalid_argument`). `pool_fraction` is clamped to `[0, 1]` and is hot-reloadable.

C++ `include/gigalearn_cuda/config.hpp`:

```cpp
struct DynamicRewardWeightsConfig {
    // ... existing fields ...
    float flip_reset = 0.0f;
    float double_tap = 0.0f;
    float double_tap_goal = 0.0f;
    float musty_flick = 0.0f;
    float mechanical_goal = 0.0f;
    float air_time = 0.0f;
};
struct DynamicPenaltyWeightsConfig { float spin_without_touch = 0.0f; };
enum class PoolSampling : uint8_t { Uniform = 0, Elo = 1, Latest = 2, Weighted = 3 };
[[nodiscard]] PoolSampling parse_pool_sampling(const std::string& name);
[[nodiscard]] const char* pool_sampling_name(PoolSampling sampling) noexcept;
struct DynamicSelfPlayConfig {
    // ... existing fields ...
    float pool_fraction = 0.0f;
    PoolSampling pool_sampling = PoolSampling::Uniform;
};
struct DynamicConfig {
    // ... existing fields ...
    DynamicPenaltyWeightsConfig penalty_weights{};
};
```

`PackedDynamicConfig` (keeps `static_assert` trivially copyable + standard layout;
`mutator_weights[13]` unchanged):

- `uint8_t reserved[4] = {};` (was `[5]`) and `uint8_t pool_sampling = 0;`
- `float reward_flip_reset = 0.0f;`
- `float reward_double_tap = 0.0f;`
- `float reward_double_tap_goal = 0.0f;`
- `float reward_musty_flick = 0.0f;`
- `float reward_mechanical_goal = 0.0f;`
- `float reward_air_time = 0.0f;`
- `float penalty_spin_without_touch = 0.0f;`
- `float self_play_pool_fraction = 0.0f;`

`pack_dynamic_config` / `unpack_dynamic_config` round-trip all new fields;
`serialize_dynamic_config_json` emits all new keys (including `penalty_weights`);
`parse_dynamic_config_json` reads them (missing = defaults); `clamp_dynamic_config`
clamps them; `apply_dynamic_config` maps them to `RewardConfig` and updates
`reward_cfg.*.zero_sum` with the global `{zero_sum, team_spirit, opponent_scale}`.

## 3. GPU detectors + events (`mechanic_detector.cuh/.cu`)

```cpp
struct MechanicStepEvents {          // 8 bytes, one per car, fixed buffer [total_cars]
    uint8_t air_dribble_event;       // existing detector event (0/1)
    uint8_t flip_reset_event;        // 0/1
    uint8_t double_tap_event;        // 0/1
    uint8_t double_tap_goal_event;   // 0/1
    uint8_t musty_event;             // 0/1
    uint8_t mechanical_goal_event;   // 0/1 (scoring-team cars on a mechanical goal)
    uint8_t air_time_step;           // 0/1 gated: airborne && ball_z >= 250 && dist(car,ball) <= 450
    uint8_t spin_without_touch_step; // 0/1 (same condition as spin_without_touch_pct)
};
```

- Constants in `mechanic_detector` namespace: `kAirTimeMinBallHeight = 250.0f`,
  `kAirTimeMaxBallDist = 450.0f`. Existing thresholds unchanged.
- `MechanicDetectorBuffers` gains `DeviceBuffer<MechanicStepEvents> step_events;`
  allocated for `num_envs * cars_per_env`, zeroed by `zero_async`.
- `launch_update_mechanic_detectors_raw(...)` and
  `launch_update_mechanic_detectors(...)` gain a **trailing optional**
  `MechanicStepEvents* d_step_events = nullptr` parameter (after `cudaStream_t stream`).
  When non-null the kernel writes `d_step_events[car_idx]` for every active car on
  every call (overwrites, no stale values). All existing call sites remain valid.
- Event semantics:
  - `air_dribble_event`: emitted on the single touch where the streak reaches 3.
  - `flip_reset_event`: emitted on the contact step where the flag transition fires.
  - `double_tap_event`: emitted on the second aerial touch (stage 2 -> event).
  - `double_tap_goal_event`: emitted on the car whose follow-up goal timer matched and
    was cleared by a goal (deduplicated per goal).
  - `musty_event`: emitted when the musty heuristic fires.
  - `mechanical_goal_event`: emitted for every car of the scoring team on a goal when
    `team_mech_window[scoring_team] > 0` (same-step included).
  - `air_time_step`: per-step gate `airborne && ball_z >= 250 && dist <= 450`.
  - `spin_without_touch_step`: per-step `airborne && |ang_vel| >= 2.5 && no recent touch`
    (identical condition used for `spin_without_touch_pct`).

## 4. Reward config, kernel + telemetry (`terminal_reward.cuh/.cu`, `env_set.*`)

```cpp
struct MechanicEventRewardConfig { float weight = 0.0f; ZeroSumTermConfig zero_sum{}; };
struct AirTimeRewardConfig {
    float weight = 0.0f;
    float min_ball_height = 250.0f;
    float max_ball_dist = 450.0f;
    ZeroSumTermConfig zero_sum{};
};
struct SpinWithoutTouchPenaltyConfig { float weight = 0.0f; ZeroSumTermConfig zero_sum{}; };

struct RewardConfig {
    // ... existing members ...
    MechanicEventRewardConfig flip_reset{};
    MechanicEventRewardConfig double_tap{};
    MechanicEventRewardConfig double_tap_goal{};
    MechanicEventRewardConfig musty_flick{};
    MechanicEventRewardConfig mechanical_goal{};
    AirTimeRewardConfig air_time{};
    SpinWithoutTouchPenaltyConfig penalty_spin_without_touch{};
    // apply_global_zero_sum() must also update all new terms.
};
```

Per-step formula: `term[c] = 1.0f` when the corresponding `MechanicStepEvents` flag is
set (one-shot events) or `air_time_step`/`spin_without_touch_step` (per-step); applied
via `accumulate_reward_term(...)` with the term weight and its `ZeroSumTermConfig`.
The penalty term is **subtracted** (`total_reward -= weight * zs_val`). `air_time`
gate is already baked into `step_events.air_time_step`; constants in
`AirTimeRewardConfig` are informational/default 250/450.

```cpp
struct RewardTermTelemetry { // sums over rollout; zeroed with reset_mechanic_counters()
    float sum_reward_flip_reset;
    float sum_reward_double_tap;
    float sum_reward_double_tap_goal;
    float sum_reward_musty_flick;
    float sum_reward_mechanical_goal;
    float sum_reward_air_time;
    float sum_penalty_spin_without_touch;
};
```

- `launch_compute_rewards_fused(...)` and `launch_compute_rewards_fused_device(...)`
  gain trailing optional parameters:
  `const MechanicStepEvents* d_step_events = nullptr, RewardTermTelemetry* d_telemetry = nullptr`.
  If a new term weight/penalty is non-zero and `d_step_events == nullptr` in the host
  launch, throw `std::invalid_argument` (device path treats null as zeros).
- Telemetry = mean **raw** weighted term magnitude per agent-step before zero-sum
  redistribution: `sum(weight * raw_term[c]) / total_agent_steps` (penalty reported as
  positive magnitude). Accumulated device-side (warp/block reduced `atomicAdd`, no host
  sync, CUDA-Graph safe).
- `GpuEnvSet` allocates `DeviceBuffer<RewardTermTelemetry> reward_term_telemetry_`
  (fixed address), passes `detector_buffers_.step_events.data()` and the telemetry
  buffer to the reward kernel, and runs the detector **before** rewards in `step_core`.
  New methods: `reset_reward_term_telemetry()`, `read_reward_term_telemetry(RewardTermTelemetry&) const`,
  `d_reward_term_telemetry()`. `reset_mechanic_counters()` also zeroes the telemetry.
- `metrics.jsonl` new keys (always emitted, finite, `0.0` when inactive):
  `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`,
  `reward_musty_flick`, `reward_mechanical_goal`, `reward_air_time`,
  `penalty_spin_without_touch`.

## 5. External pool + self-play (`policy_version_manager.*`, `learner.*`, `train_main.cpp`)

### 5.1 Manifest `pool.json` (version 1)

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
      "topology": { "optional": "informational" }
    }
  ]
}
```

- `id` non-empty, unique; `path` relative to the manifest directory (or absolute);
  `weight` default `1.0` (`>= 0`); `elo` default `1000.0` (finite).
- Path directory: `POLICY.pt` required, `SHARED_HEAD.pt` optional (must exist iff
  topology has shared head), `TRAIN_STATE.json` optional. If present, validate:
  `obs_dim`, `num_actions`, `mode` (when non-empty), `policy_layer_sizes`,
  `shared_head_layers`/`has_shared_head`, `activation`, `add_layer_norm`, `residual`.
  If absent, validate weights strictly by loading into a cloned policy(+shared_head)
  template `ModelSet` (shape/key mismatch -> incompatible).
- Path `.npz`: reuse `load_policy_weights_npz` validation/load into cloned
  policy(+shared_head) template (requires shared-head presence to match).
- Manifest-level `mode` must match the active mode; manifest `version` must be `1`.
- Incompatible entry: throw clear `std::runtime_error` naming id+reason by default;
  with `pool_skip_incompatible` log a warning to stderr and skip it.

### 5.2 C++ types/flags/API

CLI (`train_main.cpp`):

```
--opponent-pool <path>          pool.json file or directory containing pool.json
--pool-sampling <mode>          uniform|elo|latest|weighted (default uniform)
--pool-skip-incompatible        skip incompatible entries with a warning
--pool-max-entries <N>          maximum pool entries loaded (0 = unlimited, default 0)
```

`PolicyVersionConfig` additions:

```cpp
std::filesystem::path opponent_pool{};
PoolSampling pool_sampling = PoolSampling::Uniform;
bool pool_skip_incompatible = false;
int max_pool_entries = 0;
float pool_fraction = 0.0f;
```

`PolicyVersionManager` additions:

```cpp
struct PoolEntry {
    std::string id;
    std::filesystem::path path;
    std::string tag;
    std::string source;
    float weight = 1.0f;
    float elo = 1000.0f;
    int64_t global_steps = -1;
    std::unique_ptr<ModelSet> models; // frozen policy + optional shared_head
};
// Called by Learner after the active model topology exists.
std::size_t load_opponent_pool(const ModelSet& template_models, const std::string& active_mode);
void set_pool_params(float pool_fraction, PoolSampling sampling); // hot-reload safe
[[nodiscard]] const std::vector<PoolEntry>& pool_entries() const noexcept;
[[nodiscard]] std::size_t pool_size() const noexcept;
[[nodiscard]] bool has_opponents() const noexcept; // versions_ or usable pool
[[nodiscard]] std::string last_selected_opponent_id() const;
void clear_last_selection();
[[nodiscard]] float pool_elo() const;
[[nodiscard]] float last_pool_win_rate() const noexcept; // -1 before first pool match
[[nodiscard]] float pool_fraction() const noexcept;
[[nodiscard]] PoolSampling pool_sampling() const noexcept;

// SkillMatchResult additions:
bool pool_ran = false;
float pool_win_rate = -1.0f; // -1 when no goals / not run
float pool_elo = 1000.0f;
float pool_elo_delta = 0.0f;
std::string pool_opponent_id;
```

- Selection (`select_opponent_and_copy`): when `pool_fraction` > 0 and pool non-empty,
  choose pool with conditional probability `pool_fraction` (if `versions_` is empty,
  choose pool directly when fraction > 0). `pool_fraction == 0` with non-empty
  `versions_` must behave exactly like the legacy snapshot selection (no extra RNG
  draws). Sampling: `uniform` equal probability; `weighted` ∝ entry.weight (fallback
  uniform if total <= 0); `elo` ∝ 10^(elo/400) (stabilized); `latest` deterministic
  highest `global_steps` if present else last manifest entry. Weights copied in-place
  into `dst` via `copy_policy_weights` (CUDA-Graph safe, no reallocation).
- `last_selected_opponent_id()`: pool entry id when the last self-play selection came
  from the pool, otherwise `""`. `clear_last_selection()` resets it each update.
- Pool ELO/skill: when `skill.enabled` and pool non-empty, `run_skill_matches` also
  runs one burst against a sampled pool entry (even if `versions_` is empty), updates
  current "pool" rating (`cur_ratings_` mode `"pool"`) and entry ELO using standard
  ELO `K = skill.rating_inc`, persists entry ELO in `POOL_STATE.json`, and exposes
  `pool_win_rate`/`pool_elo`/`pool_opponent_id`. Existing snapshot ELO behavior is
  unchanged when pool is empty.
- Persistence: `save_checkpoint` writes `<folder>/POOL_STATE.json`
  (`{"version":1,"entries":{"<id>":{"elo":1000.0}}}`) when pool is non-empty;
  `load_checkpoint`/`rollback_to_checkpoint` restore matching entry ELOs (unknown ids
  ignored). Pool models themselves are re-loaded from the manifest.
- `metrics.jsonl` pool keys, emitted only when pool entries > 0:
  `pool_entries` (int), `pool_elo` (float, current "pool" rating, default initial
  rating), `pool_win_rate` (float, `-1` when not yet run / no goals),
  `pool_selected_id` (JSON string, `""` unless pool used in self-play this update).

## 6. Supervisor (`tools/supervisor.py`)

- `PARAM_BOUNDS` adds: `reward_weights.flip_reset`, `.double_tap`,
  `.double_tap_goal`, `.musty_flick`, `.mechanical_goal`, `.air_time` -> `(0.0, 100.0, False)`;
  `penalty_weights.spin_without_touch` -> `(0.0, 100.0, False)`;
  `self_play.pool_fraction` -> `(0.0, 1.0, False)`.
- `default_dynamic_config()` includes all new keys, `penalty_weights`, and
  `self_play.pool_fraction` / `self_play.pool_sampling: "uniform"`.
- Metrics/prompt tables include `reward_*`/`penalty_*`/`pool_*` keys when present.
- Optional anti-hack rule, CLI: `--reward-hack-guard` (default off),
  `--reward-hack-spin-pct` (default 25.0), `--reward-hack-spin-rise` (default 5.0),
  `--reward-hack-airtime-dominance` (default 0.8). When enabled, `check_rollback`
  returns rollback with reason starting `reward_hacking_spin_without_touch` when the
  latest `spin_without_touch_pct >= threshold` AND rose by `>= rise` pp vs the earliest
  finite baseline row while neither `air_dribble_events` nor `touches_per_min`
  increased; and `reward_hacking_air_time_dominance` when the latest row's
  `reward_air_time` share of total `reward_*` term magnitudes `>= dominance` while
  `flip_reset_events + double_tap_events + musty_flick_events + air_dribble_events == 0`
  (and total `reward_*` > 0).
- Config templates (frozen file names):
  `configs/stage2_1v1_explore.json`, `configs/stage2_2v2_explore.json`,
  `configs/stage2_1v1.json`, `configs/stage2_2v2.json`,
  `configs/stage3_1v1.json`, `configs/stage3_2v2.json`,
  `configs/stage3_3v3.json`.

## 7. Python `tools/checkpoint_pool.py` (new)

Subcommands: `validate --pool <pool.json> [--active-mode] [--json]`,
`build --pool <pool.json> --entries <...> / --from-runs <dir>`, `add --pool <pool.json> --id <id> --path <path> [--weight] [--elo] [--tag] [--source]`,
`list --pool <pool.json>`, `promote --pool <pool.json> --runs-dir <dir> [--top N] [--min-freestyle] [--min-elo] [--dry-run]`.
Manifest schema is exactly §5.1. Validation uses `.npz` metadata JSON (ZIP stored
entry `metadata`) and `.pt` `TRAIN_STATE.json` when present; exit code non-zero on
invalid manifest/entries; no third-party dependency beyond stdlib/numpy (optional
for npz fixture generation).

## 8. Files owned per workstream (avoid cross-edit conflicts)

| Owner | Files |
| :--- | :--- |
| W1-kernel | `include/gigalearn_cuda/mechanic_detector.cuh`, `src/mechanic_detector.cu`, `include/gigalearn_cuda/terminal_reward.cuh`, `src/terminal_reward.cu`, `include/gigalearn_cuda/env_set.cuh`, `src/env_set.cu` |
| W1-config | `include/gigalearn_cuda/config.hpp`, `src/config.cpp` |
| W2-pool-core | `include/gigalearn_cuda/policy_version_manager.hpp`, `src/policy_version_manager.cpp`, `include/gigalearn_cuda/models.hpp`, `src/models.cpp` (only if needed) |
| W2-integration | `include/gigalearn_cuda/learner.hpp`, `src/learner.cpp`, `src/train_main.cpp` |
| W3-supervisor | `tools/supervisor.py`, `docs/SUPERVISOR_PROMPT.md`, `tests/python/test_phase5c_supervisor.py` |
| W3-configs | `configs/*.json`, `tests/python/test_phase5c_configs.py` |
| W3-pool-tool | `tools/checkpoint_pool.py`, `tests/python/test_phase5c_pool_tool.py` |
| W5-cpp-tests | `tests/test_phase5c.cu`, `tests/test_phase5c_torch.cpp` |
| W5-build-ci | `CMakeLists.txt`, `.github/workflows/ci.yml` |
| W5-docs | `docs/PHASE5C_STAGE2_3.md`, `docs/PHASE5C_RUNBOOK.md`, `docs/DECISIONS.md` (ADR-011), `docs/CONFIG_SCHEMA.md`, `docs/BENCHMARKS.md`, `README.md` |
