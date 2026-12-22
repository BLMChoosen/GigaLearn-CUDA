# GigaLearn-CUDA Supervisor LLM Prompt & JSON Response Schema

This document is the canonical prompt/policy reference for `tools/supervisor.py` in `--mode llm`
(OpenAI-compatible HTTP endpoint via `--api-base`/`--api-key`/`--model`, or `--opencode-cmd`).
`_build_llm_prompt()` in `tools/supervisor.py` emits a compact version of these instructions along
with the current config, recent metrics JSON, and a numeric Markdown table of the recent metrics
window (including freestyle and guard metrics when present).

## Prompt template

```text
You are an autonomous RL training supervisor for GigaLearn-CUDA (Rocket League PPO).
Respond ONLY with a valid JSON object matching this schema:
{"deltas": {"<section.param>": <number>, ...}, "reason": "<short explanation>"}
Full policy/template: docs/SUPERVISOR_PROMPT.md.

Rules for the JSON patch:
- Only keys listed below in PARAM_BOUNDS may be edited; they are JSON dynamic-config values.
- Propose at most 2 parameter deltas per window; each relative change must be within +-25% of
  the current value; respect the cooldown between edits.
- Prohibited: never edit CUDA/C++ source, observation builder, action space, network
  structure/topology, structural fields (mode/num_envs/rollout_steps/hidden_dim/num_layers/
  layer_norm/activation/residual), or reward code. Only a JSON config patch inside PARAM_BOUNDS
  is allowed; unknown or structural keys are rejected as unknown_parameter.
- Fallback/no-op: if metrics look healthy, uncertain, or no safe bounded change applies, return
  empty deltas {"deltas": {}, "reason": "..."} (no-op).

Allowed parameters (PARAM_BOUNDS, inclusive min/max):
  mutator_weights.kickoff .. mutator_weights.hood_flick_musty: [0, 100]
  replay_bucket_weights.ground .. replay_bucket_weights.pre_goal: [0, 100]
  reward_weights.goal/touch/shot/save/assist/velocity_*/align_*/air_*/ball_speed/boost_pickup/
    save_boost/demo: [0, 100]; concede_scale/demoed_scale: [-10, 10];
    zero_sum: bool; team_spirit: [0, 1]; opponent_scale: [0, 2]
  ppo.lr, ppo.policy_lr, ppo.critic_lr, ppo.shared_head_lr: [1e-6, 1e-2]
  ppo.ent_coef: [0, 0.2]; ppo.gamma: [0.80, 0.9999]; ppo.gae_lambda: [0.50, 1.0]
  ppo.clip_range: [0.05, 0.5]; ppo.epochs: integer [1, 16]; ppo.minibatch_size: integer [64, 262144]
  ppo.vf_coef: [0, 10]; ppo.max_grad_norm: [0.05, 20]
  self_play.chance: [0, 1]; self_play.snapshot_interval: integer [1000, 100000000]
  self_play.timeout_seconds: [2, 600]; self_play.no_touch_timeout: [0, 120]

Tracked freestyle metrics:
  air_dribble_events, flip_reset_events, double_tap_events, double_tap_goals,
  musty_flick_events, mechanical_goals, mechanical_goal_pct, air_time_pct,
  spin_without_touch_pct
Tracked guard-eval metrics (fixed-seed eval vs frozen anchor):
  guard_winrate, guard_air_dribble_per_min, guard_flip_reset_per_min,
  guard_double_tap_per_min, guard_musty_per_min, guard_mechanical_goal_pct,
  guard_freestyle_score, guard_episodes
Guard rollback rule: while pending evaluation after an edit, a relative drop > 15%
(configurable) in guard_winrate or guard_freestyle_score triggers auto-rollback;
missing/invalid/zero-episode guard rows are ignored.

Current config:
{current_config_json}

Recent metrics table:
| update | elo | approx_kl | entropy | explained_variance | nan_count | <available freestyle/guard columns> |
| ... |

Recent metrics JSON:
[last up to 10 rows]
```

## Response schema

```json
{
  "deltas": {
    "ppo.policy_lr": 3.2e-4,
    "mutator_weights.wall_air_dribble": 1.0
  },
  "reason": "Short human-readable justification grounded in the metrics table."
}
```

- `deltas` MUST be a JSON object mapping dotted parameter paths to finite numeric values (or a
  boolean only for `reward_weights.zero_sum`). An empty object `{}` is the required fallback/no-op.
- `reason` is a short string; it is copied to `decision_log.md`.
- Responses wrapped in a Markdown code fence or with surrounding prose are parsed by extracting
  the first JSON object, but plain JSON is preferred.
- Unknown keys, structural keys, non-finite numbers, and invalid booleans are rejected by
  `apply_guardrails()` and recorded in `rejected_deltas`; they are never applied.

## Allowed parameters — `PARAM_BOUNDS`

The table in `tools/supervisor.py` (`PARAM_BOUNDS`) is the single source of truth. Only these
paths are accepted (all values are clamped to the range and the per-window relative step):

| Path | Bounds |
| :--- | :--- |
| `mutator_weights.kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`, `save_defense`, `aerial`, `air_dribble`, `double_tap`, `wall_play`, `replay`, `wall_air_dribble`, `backboard_double_tap`, `hood_flick_musty` | `[0, 100]` |
| `replay_bucket_weights.ground`, `aerial`, `wall`, `save`, `pre_goal` | `[0, 100]` |
| `reward_weights.goal`, `touch`, `shot`, `save`, `assist`, `velocity_ball_to_goal`, `velocity_player_to_ball`, `align_ball_goal`, `air_touch`, `air_dribble`, `ball_speed`, `boost_pickup`, `save_boost`, `demo` | `[0, 100]` |
| `reward_weights.concede_scale`, `demoed_scale` | `[-10, 10]` |
| `reward_weights.zero_sum` | boolean |
| `reward_weights.team_spirit` | `[0, 1]` |
| `reward_weights.opponent_scale` | `[0, 2]` |
| `ppo.lr`, `ppo.policy_lr`, `ppo.critic_lr`, `ppo.shared_head_lr` | `[1e-6, 1e-2]` |
| `ppo.ent_coef` | `[0, 0.2]` |
| `ppo.gamma` | `[0.80, 0.9999]` |
| `ppo.gae_lambda` | `[0.50, 1.0]` |
| `ppo.clip_range` | `[0.05, 0.5]` |
| `ppo.epochs` | integer `[1, 16]` |
| `ppo.minibatch_size` | integer `[64, 262144]` |
| `ppo.vf_coef` | `[0, 10]` |
| `ppo.max_grad_norm` | `[0.05, 20]` |
| `self_play.chance` | `[0, 1]` |
| `self_play.snapshot_interval` | integer `[1000, 100000000]` |
| `self_play.timeout_seconds` | `[2, 600]` |
| `self_play.no_touch_timeout` | `[0, 120]` |

## Metrics table field reference

### Core metrics (existing schema)

`update`, `total_steps`, `env_steps`, `timestamp`, `goals_per_min`, `conceded_per_min`,
`touches_per_min`, `aerial_touch_pct`, `avg_shot_speed`, `demos`, `supersonic_pct`, `avg_boost`,
`elo`, `win_rate_vs_snapshots`, `approx_kl`, `clip_fraction`, `entropy`, `value_loss`,
`explained_variance`, `sps_env`, `sps_train`, `vram_mb`, `amp_scale`, `nan_count`,
`active_config_version`, `lr_policy`, `lr_critic`.

### Freestyle detector telemetry (Phase 5A W3, every update)

`air_dribble_events` (≥3 consecutive airborne touches), `flip_reset_events` (airborne touch
restoring flip), `double_tap_events` (aerial touch → backboard → second aerial touch),
`double_tap_goals`, `musty_flick_events`, `mechanical_goals` (goals preceded by a mechanic event
in the trailing window), `mechanical_goal_pct` (`100 * mechanical_goals / total_goals`),
`air_time_pct`, `spin_without_touch_pct` (anti-reward-hacking detector).

### Guard evaluation telemetry (Phase 5A W4, only on guard-eval updates)

Emitted only when `--guard-eval` is enabled and an evaluation ran on that update; absent otherwise.

- `guard_winrate`: `(wins + 0.5 * draws) / guard_episodes` in `[0, 1]`.
- `guard_air_dribble_per_min`, `guard_flip_reset_per_min`, `guard_double_tap_per_min`,
  `guard_musty_per_min`: isolated-env detector events per simulated minute.
- `guard_mechanical_goal_pct`: `100 * mechanical_goals / total_goals` in the guard rollout.
- `guard_freestyle_score`: weighted mean of the four per-minute mechanic rates (default equal
  weights 1.0) plus `freestyle_mechanical_goal_bonus` (default 1.0) ×
  `guard_mechanical_goal_pct / 100`.
- `guard_episodes`: number of completed episodes in the evaluation (`> 0` required for validity).

### Guard rollback interaction

`tools/supervisor.py` captures `pre_edit_guard_winrate` / `pre_edit_guard_freestyle_score` (and a
`pre_edit_guard_metrics` snapshot) from the latest valid guard row whenever a config edit is
applied (`pending_evaluation = true`). On subsequent supervisor passes, while an evaluation is
pending, a valid guard row after the last edit/rollback with a **relative drop strictly greater
than** `--rollback-guard-drop` (default `0.15` = 15%) in either metric triggers auto-rollback
(restoring `prev_config`, writing `rollback_request.json`, and logging the reason). Guard rows
with `guard_episodes <= 0`, non-finite values, or missing baselines (`<= 0` / absent) are ignored.
`nan_count > 0` and ELO drop (`--rollback-elo-drop`) remain active triggers in every mode.

If a guard metric drops, prefer reverting/avoiding the risky config family (e.g. reduce a
mutator/reward weight or PPO LR) over unrelated edits. Never propose changes outside
`PARAM_BOUNDS` to "fix" a metric.

## Prohibited actions

- **Never edit CUDA/C++ source files** (`src/`, `include/`, `tests/`, `CMakeLists.txt`) or shell
  scripts; proposals are JSON dynamic-config patches only.
- **Never change the observation builder, action space, network structure/topology, activation,
  residual blocks, hidden widths/layers, layer norm, mode, num_envs, rollout length, checkpoint
  format, or other structural fields.** Such keys are rejected as `unknown_parameter` and cannot
  be hot-reloaded anyway.
- **Never change reward code or add new reward terms**; only existing `reward_weights.*` values
  inside their bounds are eligible.
- **Never edit the 5 read-only oracle repositories** (`RocketSim`, `RocketSim-Original`,
  `RLGym-CUDA`, `RLGym-Original`, `GigaLearn-Original`) or the replay/GLR1 datasets.
- **Never emit non-finite numbers, strings for numeric parameters, booleans for numeric
  parameters, or more than `max_deltas_per_window` (default 2) deltas per window.**
- **Never ignore cooldown**: if blocked, return an empty delta list and explain that the window is
  in cooldown.
- **Never propose a change larger than ±25% relative to the current value** (guardrails clamp it
  anyway; staying inside the bound avoids silent truncation).

## Fallback / no-op rules

- If `nan_count > 0`, `approx_kl` is healthy, entropy/explained variance look reasonable, and no
  guard regression is present, return `{"deltas": {}, "reason": "metrics healthy"}`.
- If metrics are missing/empty, return empty deltas with a reason (supervisor also no-ops on empty
  metrics without calling the LLM).
- If the only sensible change would be structural or would exceed the ±25% step / bounds, return
  empty deltas (no-op) rather than an out-of-schema key.
- If a previous edit is still pending evaluation (`pending_evaluation`), avoid stacking changes
  until cooldown/rollback logic resolves; smaller or empty deltas are preferred.
- Malformed/non-JSON LLM responses or transport errors fall back to empty deltas with the error
  reason; no file is mutated.

## Output examples

Healthy training (no-op):

```json
{"deltas": {}, "reason": "approx_kl=0.012, ev=0.45, guard metrics stable; no change needed."}
```

Bounded tuning after a guard winrate dip without rollback:

```json
{
  "deltas": {
    "ppo.policy_lr": 2.7e-4,
    "mutator_weights.wall_air_dribble": 0.5
  },
  "reason": "Slight policy LR reduction and wall air dribble curriculum increase within +-25%."
}
```
