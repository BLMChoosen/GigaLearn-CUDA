# GigaLearn-CUDA `config.json` Schema (v1.1.0)

`--config <path>` enables a dynamic JSON configuration that is **validated and clamped in C++**
(`src/config.cpp`) and **hot-reloaded between PPO updates** (file content change; `version` is
reported as `active_config_version`). Runtime-tunable values are applied without invalidating the
CUDA Graph (weights are device-side; `self_play.pool_fraction` / `pool_sampling` update the
`PolicyVersionManager` selection state via `set_pool_params`). Structural fields (shapes) are never
hot-applied; a mismatch is logged and ignored.

Every section and key is optional; omitted sections/keys take their schema defaults (a hot reload
replaces the whole dynamic config).

```json
{
  "version": 3,
  "mutator_weights": {"kickoff": 0.2, "random": 0.1, "shot_striker": 0.15, "save_defense": 0.1,
                      "aerial": 0.15, "air_dribble": 0.1, "double_tap": 0.05,
                      "wall_play": 0.05, "replay": 0.1},
  "replay_bucket_weights": {"ground": 0.2, "aerial": 0.25, "wall": 0.2, "save": 0.2, "pre_goal": 0.15},
  "reward_weights": {"goal": 10, "touch": 1, "air_touch": 0.5, "air_dribble": 0.3,
                     "ball_speed": 0.05, "boost_pickup": 0.05, "demo": 0.2,
                     "flip_reset": 3.0, "double_tap": 2.0, "double_tap_goal": 5.0,
                     "musty_flick": 3.0, "mechanical_goal": 4.0, "air_time": 0.2,
                     "zero_sum": true, "team_spirit": 0.3, "opponent_scale": 1.0},
  "penalty_weights": {"spin_without_touch": 0.1},
  "ppo": {"lr": 3e-4, "ent_coef": 0.01, "gamma": 0.99, "gae_lambda": 0.95,
          "clip_range": 0.2, "epochs": 3, "minibatch_size": 16384},
  "self_play": {"chance": 0.25, "pool_fraction": 0.5, "pool_sampling": "elo",
                "snapshot_interval": 500000, "timeout_seconds": 300, "no_touch_timeout": 0},
  "structural": {"hidden_dim": 512, "num_layers": 2, "layer_norm": true}
}
```

## Fields and safe ranges

| Section | Key | Default | Clamp range |
| :--- | :--- | :--- | :--- |
| root | `version` | `1` | integer; any file content change triggers a reload; value is reported as `active_config_version` |
| `mutator_weights` | `kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`, `save_defense`, `aerial`, `air_dribble`, `double_tap`, `wall_play`, `replay`, `wall_air_dribble`, `backboard_double_tap`, `hood_flick_musty` | `kickoff=1`, rest `0` | `[0, 100]`; all-zero falls back to `kickoff=1` |
| `replay_bucket_weights` | `ground`, `aerial`, `wall`, `save`, `pre_goal` | `0.2/0.25/0.2/0.2/0.15` | `[0, 100]` |
| `reward_weights` | `goal`, `touch`, `shot`, `save`, `assist`, `velocity_ball_to_goal`, `velocity_player_to_ball`, `align_ball_goal`, `air_touch`, `air_dribble`, `ball_speed`, `boost_pickup`, `save_boost`, `demo` | see header | `[0, 100]` (velocity terms see `config.cpp`) |
| | `flip_reset`, `double_tap`, `double_tap_goal`, `musty_flick`, `mechanical_goal`, `air_time` | `0` | `[0, 100]`; Phase 5C mechanical event / gated air-time terms (see Phase 5C section) |
| | `concede_scale`, `demoed_scale` | `-1`, `0` | `[-10, 10]` |
| | `zero_sum` | `false` | bool; enables per-term `own - opponent_scale * opp_avg` |
| | `team_spirit` | `0` | `[0, 1]`; blends own reward with team average |
| | `opponent_scale` | `1` | `[0, 2]` |
| `penalty_weights` | `spin_without_touch` | `0` | `[0, 100]`; positive magnitude subtracted from reward (see Phase 5C section) |
| `ppo` | `lr` | `3e-4` | `[1e-6, 1e-2]` |
| | `policy_lr`, `critic_lr`, `shared_head_lr` | inherit `lr` (`-1` sentinel) | optional; when `>= 0` clamped to `[1e-6, 1e-2]` |
| | `ent_coef` | `0.01` | `[0, 0.2]` |
| | `gamma` | `0.99` | `[0.80, 0.9999]` |
| | `gae_lambda` | `0.95` | `[0.50, 1.0]` |
| | `clip_range` | `0.2` | `[0.05, 0.5]` |
| | `vf_coef`, `max_grad_norm` | `0.5`, `0.5` | `[0, 10]`, `[0.05, 20]` |
| | `epochs`, `minibatch_size` | `3`, `16384` | integers `[1, 16]`, `[64, 262144]` |
| `self_play` | `chance` | `0.25` | `[0, 1]` |
| | `snapshot_interval` | `500000` | integer `[1000, 100000000]` (steps) |
| | `timeout_seconds` | `300` | `[2, 600]` |
| | `no_touch_timeout` | `0` | `[0, 120]` (`0` = disabled) |
| | `pool_fraction` | `0` | `[0, 1]`; conditional probability of external pool on self-play updates (hot-reloadable) |
| | `pool_sampling` | `"uniform"` | `uniform` \| `elo` \| `latest` \| `weighted`; invalid value throws `std::invalid_argument` (hot-reloadable) |
| `structural` | `mode`, `num_envs`, `rollout_steps`, `hidden_dim`, `num_layers`, `layer_norm` | - | informational; compared against the running trainer, mismatches are ignored with a warning |

## Validation rules

- **Malformed JSON, wrong types or non-finite numbers (`NaN`/`Inf`) reject the whole file.** The
  previously active configuration stays in force; nothing is half-applied.
- Finite out-of-range values are **clamped** to the ranges above. New Phase 5C reward weights,
  `penalty_weights.spin_without_touch` and `self_play.pool_fraction` obey the same rule.
- `self_play.pool_sampling` must be one of `uniform`, `elo`, `latest`, `weighted`; any other
  string throws `std::invalid_argument` and rejects the file.
- `penalty_weights` is a top-level section; unknown keys are ignored and missing sections/keys
  take defaults. All new Phase 5C keys default to `0`/`"uniform"` so existing configs are unaffected.
- Mutator names map to GPU state setters: `kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`
  (`ShotStrikerState`), `save_defense`, `aerial`, `air_dribble` (`AirDribbleSetupState`),
  `double_tap`, `wall_play`, `replay` (`ReplayStateSetter`).
- Weighted sampling is done on the GPU with Philox RNG (`--state-setter weighted`), so hot-reloaded
  weights take effect in the next `reset_masked()` without recapturing the CUDA Graph.

## Network architecture & PPO options (CLI / checkpoint)

Structural network options are configured on the command line and persisted in
`TRAIN_STATE.json`; hot-reloading a `config.json` never changes them.

| CLI flag | Default | Description |
| :--- | :--- | :--- |
| `--hidden-dims d1,d2,...` | - | Explicit policy hidden widths (e.g. `1024,1024,512,512`); overrides `--hidden-dim`/`--layers` |
| `--critic-dims d1,d2,...` | policy dims | Explicit critic hidden widths |
| `--hidden-dim H` / `--layers L` | `256` / `2` | Uniform legacy hidden width (`L` layers of width `H`) |
| `--activation relu\|leaky_relu\|tanh\|sigmoid\|silu\|gelu` | `tanh` | Hidden activation (default preserves old checkpoints) |
| `--residual` | off | Width-preserving hidden layers (index > 0) become `y = x + Act(LayerNorm?(Linear(x)))` |
| `--layer-norm` | off | LayerNorm inside each hidden layer/residual block |
| `--lr-schedule constant\|linear\|cosine` | `constant` | Per-update LR schedule using `progress = clamp(global_steps_before_update / total_steps, 0, 1)` |
| `--lr-final LR` | base lr | Final LR reached at `progress = 1` (`linear`: `base + (final-base)*p`; `cosine`: `final + (base-final)*0.5*(1+cos(pi*p))`) |
| `--policy-lr LR`, `--critic-lr LR`, `--shared-head-lr LR` | base lr / config `ppo.*` | Separate base LRs (`shared_head_lr < 0` falls back to `min(policy_lr, critic_lr)`) |
| `--freeze-policy-updates N` | `0` | For the first `N` updates only the critic optimizer steps (policy/shared head weights unchanged) |

- Base LR resolution: `--lr` or config `ppo.lr` or `3e-4`. Per-model LR resolution:
  CLI flag, else config `ppo.policy_lr` / `ppo.critic_lr` / `ppo.shared_head_lr` when `>= 0`,
  else base LR. All LRs must be finite and `>= 0`.
- Dynamic `config.json` per-model LR fields (`ppo.policy_lr`, `ppo.critic_lr`,
  `ppo.shared_head_lr`) hot-reload as base values; `-1`/absent inherits `ppo.lr`. The LR
  schedule, `lr_final` and freeze policy are structural and are not hot-reloaded (unknown keys
  in `config.json` are ignored).
- `TRAIN_STATE.json` persists `policy_layer_sizes`, `critic_layer_sizes`, `activation`,
  `optim`, `add_layer_norm`, `residual`, `has_shared_head`, `shared_head_layers`,
  `lr_schedule`, `lr_final`, `policy_lr`, `critic_lr`, `shared_head_lr`,
  `freeze_policy_updates` and `policy_frozen_remaining`. Resume/rollback validates topology
  (activation, residual, dims, shared head, layer norm) and `lr_schedule` when present; old
  checkpoints missing the new fields default to `residual=false`, `lr_schedule=constant`,
  `policy_frozen_remaining=freeze_policy_updates`.

## Multi-GPU

With NCCL enabled the reloaded config is packed (`PackedDynamicConfig`) and broadcast from rank 0 so
all ranks apply identical values at the same update.

## Metrics JSONL & freestyle detectors (Phase 5A W3)

One JSON object per update (rank 0 only) with reward-invariant fields: `goals_per_min`,
`conceded_per_min`, `touches_per_min`, `aerial_touch_pct`, `avg_shot_speed`, `demos`,
`supersonic_pct`, `avg_boost`, `elo`, `win_rate_vs_snapshots` (`-1` = not yet measured),
`approx_kl`, `clip_fraction`, `entropy`, `value_loss`, `explained_variance`, `sps_env`,
`sps_train`, `vram_mb`, `amp_scale`, `nan_count`, `active_config_version`, `lr_policy`, `lr_critic`,
plus `update`, `total_steps`, `env_steps`, `timestamp`.

Deterministic GPU mechanic detectors append 9 freestyle keys after `lr_critic`:

| Key | Meaning |
| :--- | :--- |
| `air_dribble_events` | ≥3 consecutive airborne touches by the same car (ball z ≥ 250, gaps ≤ 1.25 s) |
| `flip_reset_events` | airborne ball touch restoring flip/dodge flags (flag-transition detector) |
| `double_tap_events` / `double_tap_goals` | aerial touch → backboard contact above crossbar → second aerial touch; goal within 2 s |
| `musty_flick_events` | heuristic inverted/hood flick with large ball velocity delta |
| `mechanical_goals` / `mechanical_goal_pct` | goals preceded by any mechanical event within 5 s; percent of total goals |
| `air_time_pct` | % of agent-steps with the car airborne |
| `spin_without_touch_pct` | % of agent-steps airborne + spinning without a recent ball touch (anti reward-hacking) |

Detector thresholds/definitions live in `include/gigalearn_cuda/mechanic_detector.cuh`;
aggregate counters are device-side and read to host only at update/eval boundaries
(`GpuEnvSet::reset_mechanic_counters()` / `read_mechanic_counters()`).

Phase 5C adds per-term reward telemetry keys (`reward_*` / `penalty_*`) and pool metrics
(`pool_*`) to `metrics.jsonl`; see the **Phase 5C** section at the end of this document.

## Guard evaluation (Phase 5A W4)

Opt-in deterministic evaluation of the current policy against a frozen anchor policy on an
isolated env (never the training env). Disabled by default: with `--guard-eval` absent, no
isolated env/anchor is constructed and no `guard_*` keys are written.

| CLI flag | Default | Description |
| :--- | :--- | :--- |
| `--guard-eval` | off | Enable guard evaluation (rank 0 only; disabled on other ranks) |
| `--guard-interval U` | `50` | Run a guard evaluation every `U` update(s) (`>= 1`) |
| `--guard-episodes N` | `100` | Completed episodes per guard evaluation (`>= 1`) |
| `--guard-envs N` | `64` | Isolated env count; effective envs = `min(guard_envs, guard_episodes)` |
| `--guard-step-timeout SEC` | `20.0` | Guard episode timeout in sim seconds (finite `> 0`) |
| `--guard-anchor MODE` | `initial` | `initial` (initial/resumed snapshot), `best` (refresh on new best checkpoint), or `checkpoint` (snapshot from loaded/rolled-back checkpoint policy) |

Validation when enabled: even `cars_per_env >= 2` (1v1/2v2/3v3), `interval_updates >= 1`,
`episodes >= 1`, `num_envs >= 1`, finite `step_timeout_seconds > 0`, finite non-negative
freestyle weights. Invalid configs throw at `Learner`/`PolicyVersionManager` construction.

**Determinism:** the isolated env uses `FuzzedKickoffState`, goal-score terminals, timeout
`step_timeout_seconds`, no OOB/no-touch terminals, default `RewardConfig`, and seed
`base_env_config.seed ^ 0x5D5D5D5D9E3779B9`. Before every evaluation the RNG is re-seeded with
`base_env_config.seed ^ 0xABCDEF0123456789` and `reset()` is called, giving identical initial
states and reset sequences. Both policies use deterministic (argmax) inference; observation
normalization uses the same Welford stats as ELO when `--normalize-obs` is enabled (without
mutating stats).

**Teams & episodes:** env `e` assigns the current policy to team `e & 1` and the anchor to the
other team (balanced across envs; car slots alternate teams by index parity). Episode quotas per
env are `episodes / effective_envs` plus 1 for the first `episodes % effective_envs` envs, summing
exactly to `episodes`. Episodes end on `reset_mask` (goal or timeout); goal outcome uses
`scoring_team` vs the env's current team. A safety cap of
`max_quota * ceil(timeout_seconds * 120 / tick_skip) + 100` steps throws if exceeded.
Envs that finish their quota early continue stepping until all quotas complete (extra ends are
ignored for win/loss/draw, while detector counters accumulate over all executed env steps; the
`sim_minutes` denominator covers the same executed window).

**Formulas:**
- `guard_winrate = (wins + 0.5 * draws) / episodes` (0 if no episodes).
- `sim_minutes = steps_executed * effective_envs * tick_skip * DELTA_TIME / 60` (`>= 1e-9`).
- `guard_*_per_min = events / sim_minutes` for air dribble, flip reset, double tap, musty flick.
- `guard_mechanical_goal_pct = 100 * mechanical_goals / total_goals` (0 if no goals).
- `guard_freestyle_score = weighted_mean(rates) + bonus * (guard_mechanical_goal_pct / 100)`,
  where `weighted_mean = (w_ad*air_dribble + w_fr*flip_reset + w_dt*double_tap + w_mf*musty) /
  (w_ad+w_fr+w_dt+w_mf)` (0 if sum ≤ 0); defaults: all weights `1.0`, bonus `1.0`.

On updates where an evaluation ran, these keys are appended to `metrics.jsonl` (and a console
summary printed): `guard_winrate`, `guard_air_dribble_per_min`, `guard_flip_reset_per_min`,
`guard_double_tap_per_min`, `guard_musty_per_min`, `guard_mechanical_goal_pct`,
`guard_freestyle_score`, `guard_episodes`. Non-finite guard outputs increment `nan_count`
(defensive; normal outputs are finite).

**Anchor persistence:** the frozen anchor (`shared_head` if present + `policy`, no grads,
`train(false)`) is saved with checkpoints to `<ckpt>/guard_anchor/POLICY.pt` (+ optional
`SHARED_HEAD.pt`) via `ModelSet::save(dir, save_optims=false)`. `TRAIN_STATE.json` also persists
`guard_updates_since_eval` and `guard_last_eval_update` (optional; old checkpoints default to 0).
Fresh runs initialize the anchor from the initial policy (all anchor modes). On
`load_checkpoint`/`rollback_to_checkpoint`, the persisted anchor is restored when present
(otherwise initialized from the loaded policy); `checkpoint` mode always refreshes the anchor
from the just-loaded policy. `best` mode refreshes the anchor from the current policy immediately
before saving a new `best` checkpoint.

## Supervisor LLM mode & guard rollback

`tools/supervisor.py` reads all freestyle and `guard_*` metrics, clamps the new config fields
(`mutator_weights.wall_air_dribble/backboard_double_tap/hood_flick_musty` `[0,100]`,
`ppo.policy_lr/critic_lr/shared_head_lr` `[1e-6, 1e-2]`), and rejects unknown/structural keys.
When a config edit is applied, the supervisor snapshots the latest valid guard values
(`pre_edit_guard_winrate`, `pre_edit_guard_freestyle_score`, `pre_edit_guard_metrics`) and sets
`pending_evaluation = true`. While pending, a valid guard row after the edit with a relative drop
strictly greater than `--rollback-guard-drop` (default `0.15` = 15%) in either metric triggers
rollback (files restored, `rollback_request.json` written, `decision_log.md` updated, state
cleared). Guard rows with `guard_episodes <= 0` or non-finite/missing values are ignored.
`--dry-run` logs `[DRY-RUN]` decisions without mutating config/state/rollback request files.
The full LLM prompt, response schema, allowed parameters and prohibited actions are documented in
`docs/SUPERVISOR_PROMPT.md`.

## Replay file format (GLR1)

64-byte little-endian header (`"GLR1"`, `version=1`, `cars_per_env`, `total_states`,
`floats_per_state`, 5 bucket offsets + counts in states, reserved) followed by `float32` states:
`ball(pos3, vel3, ang_vel3)` + per car `(pos3, vel3, quat wxyz, ang_vel3, boost)`. Buckets: `ground`,
`aerial`, `wall`, `save`, `pre_goal`. Cars are ordered by team (blue/team 0 first, then orange/team 1).
Create with `tools/prepare_replays.py` (`--generate-synthetic N` for tests, `.npy`/`.npz`, or raw
`.replay` through `rrrocket` when `RRROCKET=/path/to/rrrocket` or `rrrocket` is on `PATH`, or
`carball` if installed).

---

## Phase 5B — Imitation CLI (`--init-policy-weights`, `--eval-only`, `--eval-report`) & Stage 2 Templates

These options connect the Stage 1 BC checkpoint (`.npz` policy bundle) to the native trainer and
support deterministic evaluation before PPO updates begin. Format details live in
[`PHASE5B_IMITATION.md`](PHASE5B_IMITATION.md) and [`tools/imit/contracts.py`](../tools/imit/contracts.py).

### CLI flags

| CLI flag | Default | Description |
| :--- | :--- | :--- |
| `--init-policy-weights <path.npz>` | off | Load policy weights (and optional `shared_head.*`) from an uncompressed `.npz` policy bundle before training. **Mutually exclusive with `--resume`**: passing both is rejected with an error. Validated against the active model topology; a mismatch fails with a clear message before any weight is loaded. |
| `--eval-only` | off | Run deterministic guard evaluation only: **no PPO updates**, no optimizer steps, no checkpoint mutation. Requires `--guard-eval` (rejected otherwise); uses the same fixed-seed isolated guard environment, anchor policy, deterministic argmax inference, and team balancing as normal guard eval. Intended to evaluate a BC policy via `--init-policy-weights` or a loaded checkpoint. |
| `--eval-report <path>` | off | Write the `--eval-only` evaluation summary as JSON to `<path>` (in addition to the console summary). |

`--init-policy-weights` **metadata validation** (`read_policy_npz`, see
[`PHASE5B_IMITATION.md`](PHASE5B_IMITATION.md#35-policy-npz-bundle-bc-export--c-init-policy-weights--rlbot-bridge)):

- `format == "gigalearn-cuda-policy-npz"` and `version == 1`.
- `obs_dim` equals `51 + 19*C` for the active `--mode` (`89` 1v1, `127` 2v2, `165` 3v3, `70` 1v0).
- `num_actions == 90`.
- `policy_layer_sizes` matches the active policy topology's **hidden layer widths** (the same list
  as `--hidden-dims` or `--hidden-dim`/`--layers`, e.g. `[1024, 1024, 512, 512]`); input
  (`obs_dim`) and output (`num_actions`) widths are validated via their own metadata fields, not
  included in `policy_layer_sizes`.
- `activation` matches `--activation` (`relu|leaky_relu|tanh|sigmoid|silu|gelu`).
- `layer_norm` (or alias `add_layer_norm`) matches `--layer-norm` / `--no-layer-norm`, `residual`
  matches `--residual`, and `shared_head` matches `--shared-head` (plus optional
  `shared_head_layers` if enabled, and presence/absence of `shared_head.*` arrays). Optional
  `add_output_layer` defaults to `true` and must be `true` (a policy output layer is required).
- `normalize_obs` defaults to `false`; `normalize_obs=true` is rejected by
  `--init-policy-weights` (observation-normalization statistics are not injected; export BC
  policies with `normalize_obs=false`). Optional `mode` must match the active trainer `--mode`.
- Weight keys and shapes (`policy.*`, optional `shared_head.*`) must match the C++ `Sequential` /
  `ResidualBlock` layout (residual blocks use `N.linear.*` / `N.layer_norm.*` keys). No partial or
  silent remapping is performed.

Example (BC warm-start with Stage 2 curriculum and policy freeze):

```bash
gigalearn_cuda_train --mode 1v1 --num-envs 1024 --rollout-steps 64 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --config runs/stage2_1v1/config.json \
  --init-policy-weights bc_ckpt/policy.npz \
  --freeze-policy-updates 50 --policy-lr 1e-5 --critic-lr 3e-4 \
  --guard-eval --guard-interval 25 --guard-episodes 100 \
  --save runs/stage2_1v1/ckpt --metrics-file runs/stage2_1v1/metrics.jsonl
```

Example (simulator evaluation of the BC policy, no updates):

```bash
gigalearn_cuda_train --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 4096 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --eval-only --guard-eval --guard-episodes 16 \
  --init-policy-weights bc_ckpt/policy.npz --eval-report runs/eval_bc.json
```

After the first Stage 2 checkpoint is written, `--resume runs/stage2_1v1/ckpt` continues normally
and must not be combined with `--init-policy-weights`.

### `--eval-only --eval-report` JSON fields

`--eval-report` requires `--eval-only` (rejected otherwise). The report is written atomically with
the exact fields below; non-finite numeric metrics are written as `null` and increment `nan_count`
(and `run_eval_only` throws if `nan_count > 0` after writing the report):

| Field | Meaning |
| :--- | :--- |
| `mode`, `obs_dim`, `num_actions` | Trainer mode/observation/action dimensions |
| `eval_episodes`, `guard_episodes`, `guard_evaluated` | Completed guard episodes (`guard_evaluated: true`) |
| `guard_winrate` | `(wins + 0.5*draws) / guard_episodes` |
| `guard_wins`, `guard_losses`, `guard_draws` | Episode outcome counts |
| `guard_freestyle_score` | Weighted mean of the four guard rates + `1.0 * (guard_mechanical_goal_pct/100)` (defaults) |
| `guard_air_dribble_per_min`, `guard_flip_reset_per_min`, `guard_double_tap_per_min`, `guard_musty_per_min` | Guard event rates per simulated minute (`events / sim_minutes`) |
| `guard_mechanical_goal_pct` | `100 * mechanical_goals / total_goals` (0 if no goals) |
| `air_time_pct`, `spin_without_touch_pct` | Airborne / airborne-spinning-without-touch agent-step percentages over the evaluation window |
| `touches`, `aerial_touches`, `touches_per_min`, `aerial_touch_pct` | Sum of `delta_touches` over the evaluation window; touches while ball `z >= 250`; `touches / sim_minutes`; `100 * aerial_touches / touches` (0 if no touches) |
| `air_dribble_events`, `flip_reset_events`, `double_tap_events`, `double_tap_goals`, `musty_flick_events`, `mechanical_goals` | Raw detector event counters over the evaluation window |
| `air_steps`, `spin_without_touch_steps`, `total_agent_steps`, `total_goals`, `steps_executed` | Raw detector/step denominators |
| `nan_count`, `nan_free` | Non-finite metric count (`0`/`true` required for a clean gate) |
| `vram_allocated_mb`, `vram_driver_used_mb` | Torch-allocated and driver-used VRAM (MiB) |
| `policy_layers`, `critic_layers`, `shared_head_layers` | Active hidden layer widths (`[]` for no shared head) |
| `activation`, `layer_norm`, `residual`, `shared_head`, `normalize_obs` | Active topology/eval flags |

`--eval-only --guard-eval` runs deterministic argmax inference on the isolated guard env; it never
modifies policy weights, optimizer state, or checkpoints. Guard formulas/determinism are identical
to the guard-eval section above. The console prints a one-line summary (`eval-only | guard_winrate=...
| guard_freestyle=... | ... | nan_count=... | vram_mb=...`).

### Stage 2 config templates (`configs/stage2_1v1.json`, `configs/stage2_2v2.json`)

Stage 2 handoff templates use the 13 Phase 5A mutators with a **setup-heavy 60/40-design
curriculum** (the shipped JSON files are authoritative; copy them into the run directory and tune
dynamic keys via the supervisor within the clamp ranges above). Shipped weights:

```json
{
  "version": 2,
  "mutator_weights": {
    "kickoff": 0.10, "fuzzed_kickoff": 0.05, "random": 0.05, "shot_striker": 0.08,
    "save_defense": 0.04, "aerial": 0.10, "air_dribble": 0.10, "double_tap": 0.05,
    "wall_play": 0.05, "replay": 0.08,
    "wall_air_dribble": 0.10, "backboard_double_tap": 0.10, "hood_flick_musty": 0.10
  },
  "replay_bucket_weights": {"ground": 0.15, "aerial": 0.35, "wall": 0.20, "save": 0.15, "pre_goal": 0.15},
  "ppo": {"lr": 3e-4, "policy_lr": 1e-5, "critic_lr": 3e-4, "shared_head_lr": 1e-5}
}
```

- **Setups (sum 0.60):** `aerial 0.10`, `air_dribble 0.10`, `double_tap 0.05`,
  `wall_play 0.05`, `wall_air_dribble 0.10`, `backboard_double_tap 0.10`, `hood_flick_musty 0.10`.
- **Normal (sum 0.40):** `kickoff 0.10`, `fuzzed_kickoff 0.05`, `random 0.05`, `shot_striker 0.08`,
  `save_defense 0.04`, `replay 0.08`.
- The templates also carry the Phase 5A reward weights (`goal 10`, `touch 1`,
  `velocity_ball_to_goal 0.5`, `velocity_player_to_ball 0.1`, `air_touch 0.3`, `air_dribble 0.2`,
  `ball_speed 0.05`, `boost_pickup 0.05`, `zero_sum true`, `team_spirit 0.2`), PPO settings, and
  self-play defaults; `structural` blocks document 1v1 (`num_envs 128`, `rollout_steps 16`) vs 2v2
  (`num_envs 64`, `rollout_steps 16`).
- Pair with `--state-setter weighted --replay-file <curated GLR1>`, `--config`, the topology flags
  matching the BC `.npz`, `--init-policy-weights`, `--freeze-policy-updates`, separate LRs
  (`--policy-lr 1e-5 --critic-lr 3e-4`), `--guard-eval`, and the existing `tools/supervisor.py`.
  Full runbook: [PHASE5B_RUNBOOK.md](PHASE5B_RUNBOOK.md).

---

## Phase 5C — Stage 2/3 Freestyle Rewards, External Pool & Hot-Reload

Phase 5C adds mechanical/esthetic reward terms, an anti-reward-hacking penalty, per-term reward
telemetry, external opponent-pool CLI/config and pool ELO persistence. Architecture, detector
emission semantics, curriculum presets and the full promotion workflow are documented in
[`PHASE5C_STAGE2_3.md`](PHASE5C_STAGE2_3.md); frozen names/keys match
[`PHASE5C_CONTRACTS.md`](PHASE5C_CONTRACTS.md).

### Config additions & example snippet

```json
{
  "version": 4,
  "reward_weights": {
    "goal": 10.0, "touch": 1.0, "air_touch": 0.5, "air_dribble": 0.5,
    "zero_sum": true, "team_spirit": 0.2, "opponent_scale": 1.0,
    "flip_reset": 3.0, "double_tap": 2.0, "double_tap_goal": 5.0,
    "musty_flick": 3.0, "mechanical_goal": 4.0, "air_time": 0.2
  },
  "penalty_weights": {"spin_without_touch": 0.1},
  "self_play": {
    "chance": 0.25, "snapshot_interval": 500000,
    "timeout_seconds": 300.0, "no_touch_timeout": 0.0,
    "pool_fraction": 0.5, "pool_sampling": "elo"
  }
}
```

These values match the shipped Stage 3 profile (`configs/stage3_{1v1,2v2,3v3}.json`); Stage 2
templates use lower weights and `pool_fraction: 0.0` / `pool_sampling: "uniform"`. Shipped JSON
files are authoritative.

| Section | Key | Default | Clamp / valid values | Semantics |
| :--- | :--- | ---: | :--- | :--- |
| `reward_weights` | `flip_reset`, `double_tap`, `double_tap_goal`, `musty_flick`, `mechanical_goal` | `0.0` | `[0, 100]` | One-shot event reward: raw per-car term `1.0` on the agent-step whose `MechanicStepEvents` flag is set (`flip_reset_event`, `double_tap_event`, `double_tap_goal_event`, `musty_event`, `mechanical_goal_event`); applied as `+weight * term` (or `+weight * zs_val` with `zero_sum`). |
| `reward_weights` | `air_time` | `0.0` | `[0, 100]` | Per-step reward: raw per-car term `1.0` on each agent-step with `air_time_step == 1` (`airborne && ball.z >= 250 && dist(car, ball) <= 450`); applied via `accumulate_reward_term` (`+weight` before zero-sum/team-spirit redistribution). |
| `penalty_weights` | `spin_without_touch` | `0.0` | `[0, 100]` | Per-step penalty: raw per-car term `1.0` on each agent-step with `spin_without_touch_step == 1` (`airborne && \|ang_vel\| >= 2.5 rad/s && no touch in the last 1.0 s`), **subtracted** from reward (`total_reward -= weight * zs_val`). Positive magnitude weight; telemetry reports a positive magnitude. |
| `self_play` | `pool_fraction` | `0.0` | `[0, 1]` | Conditional probability of selecting the external pool on self-play updates when the pool is non-empty. |
| `self_play` | `pool_sampling` | `"uniform"` | `uniform` \| `elo` \| `latest` \| `weighted` | Entry sampling mode over the external pool; invalid values throw `std::invalid_argument`. |

- All new weights are `zero_sum` / `team_spirit` / `opponent_scale` compatible and applied via the
  shared `accumulate_reward_term(...)` helper from the detector-emitted `MechanicStepEvents`
  (`mechanic_detector` is the single source of truth; `step_core()` runs the detector before the
  reward kernel). Defaults `0.0` preserve legacy behavior.
- Non-finite values in any new field reject the whole file; finite out-of-range values are clamped.
- `pool_fraction` and `pool_sampling` are **hot-reloadable** (`set_pool_params`); with
  `pool_fraction == 0` the external pool is never selected and legacy snapshot self-play behavior
  is unchanged.

### `PackedDynamicConfig` additions (NCCL broadcast)

`PackedDynamicConfig` stays trivially copyable and standard layout (`static_assert`-checked):

- `uint8_t reserved[4] = {};` (was `reserved[5]`) **plus** `uint8_t pool_sampling = 0;`
  (`0 = Uniform`, `1 = Elo`, `2 = Latest`, `3 = Weighted`).
- New floats: `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`,
  `reward_musty_flick`, `reward_mechanical_goal`, `reward_air_time`,
  `penalty_spin_without_touch`, `self_play_pool_fraction`.
- `mutator_weights[13]` is unchanged. `pack_dynamic_config` / `unpack_dynamic_config` round-trip
  every new field; `serialize_dynamic_config_json` / `parse_dynamic_config_json` include all new
  keys (including `penalty_weights`); `clamp_dynamic_config` clamps them.

### Hot-reload vs structural CLI

- **Hot-reloadable between updates** (validated in `config.cpp`, packed/broadcast for NCCL,
  applied on the next update without recapturing the CUDA Graph): all new `reward_weights.*` keys,
  `penalty_weights.spin_without_touch`, `self_play.pool_fraction`, `self_play.pool_sampling`.
  `apply_dynamic_config()` maps the new weights into `RewardConfig` and updates
  `reward_cfg.*.zero_sum` with the global `{zero_sum, team_spirit, opponent_scale}`.
- **Structural CLI (loaded once, not hot-reloadable):** `--opponent-pool`,
  `--pool-skip-incompatible`, `--pool-max-entries`. The pool is loaded by the `Learner` after the
  active model topology exists (`load_opponent_pool(template_models, active_mode)`). CLI
  `--pool-sampling` sets the initial sampling mode; subsequent config reloads may update
  `self_play.pool_sampling` via `set_pool_params`.

### CLI flags (external pool)

| CLI flag | Default | Description |
| :--- | :--- | :--- |
| `--opponent-pool <path>` | none | Path to `pool.json` or to a directory containing `pool.json`. Loaded frozen (policy + optional shared head only). |
| `--pool-sampling <mode>` | `uniform` | Initial pool sampling mode: `uniform\|elo\|latest\|weighted`. |
| `--pool-skip-incompatible` | off | Skip incompatible pool entries with a stderr warning instead of throwing `std::runtime_error`. |
| `--pool-max-entries <N>` | `0` | Maximum number of pool entries loaded (`0` = unlimited). |

`--pool-sampling` overrides the config's `self_play.pool_sampling` as the initial mode; without
either the initial mode is `uniform`. Sampling rules: `uniform` = equal probability; `weighted` ∝
`entry.weight` (falls back to uniform if total `<= 0`); `elo` ∝ `10^(entry.elo/400)` (stabilized);
`latest` = deterministic highest `global_steps` (manifest field) if present, else last manifest
entry. `PolicyVersionConfig` carries `opponent_pool`, `pool_sampling`, `pool_skip_incompatible`,
`max_pool_entries`, `pool_fraction`.

### `metrics.jsonl` additions

Always emitted (finite; `0.0` when the term is inactive). The device reward kernel accumulates
rollout **sums** of raw weighted term magnitudes in `RewardTermTelemetry.sum_*` (no host sync); at
the update boundary the learner divides each sum by `MechanicEventCounters.total_agent_steps` and
emits the **mean raw weighted term magnitude per agent-step before zero-sum redistribution**
(`sum(weight * raw_term) / total_agent_steps`). Penalty telemetry is reported as a positive
magnitude although the penalty is subtracted from reward; zero-sum/team-spirit redistribution does
not change these raw telemetry values:

| Key | Meaning |
| :--- | :--- |
| `reward_flip_reset` | Mean weighted `flip_reset` term per agent-step |
| `reward_double_tap` | Mean weighted `double_tap` term per agent-step |
| `reward_double_tap_goal` | Mean weighted `double_tap_goal` term per agent-step |
| `reward_musty_flick` | Mean weighted `musty_flick` term per agent-step |
| `reward_mechanical_goal` | Mean weighted `mechanical_goal` term per agent-step |
| `reward_air_time` | Mean weighted `air_time` term per agent-step |
| `penalty_spin_without_touch` | Mean weighted spin-without-touch penalty magnitude per agent-step |

Emitted only when the loaded pool has entries (`pool_entries > 0`):

| Key | Meaning |
| :--- | :--- |
| `pool_entries` | Number of loaded pool entries (int) |
| `pool_elo` | Current `"pool"` rating (float; initial/default rating before matches) |
| `pool_win_rate` | Win rate vs pool (`-1` when not yet run / no goals) |
| `pool_selected_id` | JSON string: selected pool entry id if pool was used in self-play this update, else `""` |

Existing detector keys (`air_dribble_events`, `flip_reset_events`, `double_tap_events`,
`double_tap_goals`, `musty_flick_events`, `mechanical_goals`, `mechanical_goal_pct`,
`air_time_pct`, `spin_without_touch_pct`) and conditional `guard_*` keys are unchanged. Pool ELO
matches run only when skill evaluation (`--elo`) is enabled; existing snapshot ELO behavior is
unchanged when the pool is empty.

### `pool.json` manifest (version 1)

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
    },
    {
      "id": "stage2_1v1_100k",
      "path": "ckpt_stage2_100k",
      "weight": 1.0,
      "elo": 1042.5
    }
  ]
}
```

| Field | Required | Rule |
| :--- | :---: | :--- |
| `version` | yes | must be `1` |
| `mode` | yes | must match the active trainer mode (`1v1`, `2v2`, `3v3`, ...) |
| `entries` | yes | array; each `id` non-empty and unique in the manifest |
| `entries[].path` | yes | relative to the manifest directory or absolute; checkpoint directory or `.npz` bundle |
| `entries[].weight` | no | default `1.0`; `>= 0`, finite |
| `entries[].elo` | no | default `1000.0`; finite |
| `entries[].global_steps` | no | optional non-negative integer used by `latest` sampling; absent/invalid = `-1` |
| `entries[].tag`, `source`, `topology` | no | optional informational metadata |

**Directory layout & validation:**

- Checkpoint-directory entry: `POLICY.pt` required; `SHARED_HEAD.pt` optional, must exist iff the
  topology has a shared head; `TRAIN_STATE.json` optional. When present, `TRAIN_STATE.json`
  validates `obs_dim`, `num_actions`, `mode` (if non-empty), `policy_layer_sizes`,
  `shared_head_layers`/`has_shared_head`, `activation`, `add_layer_norm`, `residual`. When absent,
  weights are validated strictly by loading into a cloned policy(+shared_head) template
  `ModelSet` (key/shape mismatch → incompatible).
- `.npz` entry: uncompressed BC policy bundle from Phase 5B; reused validation/load via
  `load_policy_weights_npz` into the cloned template (shared-head presence must match).
- Validation of `obs_dim`, `num_actions`, topology and `mode` is mandatory; only policy (+shared
  head) weights are loaded (no critic/optimizer). By default an incompatible entry throws
  `std::runtime_error` naming id + reason; `--pool-skip-incompatible` logs a warning to stderr and
  skips it.

### `POOL_STATE.json` schema

Written to `<checkpoint_folder>/POOL_STATE.json` by `save_checkpoint` when the pool is non-empty;
restored on `load_checkpoint` / `rollback_to_checkpoint` for matching entry ids (unknown ids are
ignored; pool models are re-loaded from the manifest):

```json
{
  "version": 1,
  "entries": {
    "bc_stage1_v1": { "elo": 1012.5 },
    "stage2_1v1_100k": { "elo": 987.5 }
  }
}
```

### Supervisor additions

`tools/supervisor.py` `PARAM_BOUNDS` adds `reward_weights.flip_reset`, `.double_tap`,
`.double_tap_goal`, `.musty_flick`, `.mechanical_goal`, `.air_time` `[0, 100]`,
`penalty_weights.spin_without_touch` `[0, 100]`, and `self_play.pool_fraction` `[0, 1]`.
`default_dynamic_config()` includes all new keys, `penalty_weights`, and
`self_play.pool_fraction` / `self_play.pool_sampling: "uniform"`. Optional anti-reward-hacking
rollback guard (default off): `--reward-hack-guard` (rollback reasons start
`reward_hacking_spin_without_touch` when spin is high/rising without mechanic/touch gains, or
`reward_hacking_air_time_dominance` when air-time dominates `reward_*` with zero mechanic events),
`--reward-hack-spin-pct` (default `25.0`), `--reward-hack-spin-rise` (default `5.0`),
`--reward-hack-airtime-dominance` (default `0.8`).
Existing cooldown/clamp/±25% step, >15% guard rollback, NaN and ELO triggers remain active. See
[`PHASE5C_STAGE2_3.md`](PHASE5C_STAGE2_3.md) §5 and [`SUPERVISOR_PROMPT.md`](SUPERVISOR_PROMPT.md).
Config templates: `configs/stage2_1v1_explore.json`, `configs/stage2_2v2_explore.json`,
`configs/stage2_1v1.json`, `configs/stage2_2v2.json`, `configs/stage3_1v1.json`,
`configs/stage3_2v2.json`, `configs/stage3_3v3.json`.
