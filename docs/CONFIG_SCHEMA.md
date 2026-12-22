# GigaLearn-CUDA `config.json` Schema (v1.1.0)

`--config <path>` enables a dynamic JSON configuration that is **validated and clamped in C++**
(`src/config.cpp`) and **hot-reloaded between PPO updates** (file mtime / `version` change). All
runtime-tunable values are device-side weights, so reloads never invalidate the CUDA Graph.
Structural fields (shapes) are never hot-applied; a mismatch is logged and ignored.

Every section and key is optional. Missing keys keep the previous/default value.

```json
{
  "version": 3,
  "mutator_weights": {"kickoff": 0.2, "random": 0.1, "shot_striker": 0.15, "save_defense": 0.1,
                      "aerial": 0.15, "air_dribble": 0.1, "double_tap": 0.05,
                      "wall_play": 0.05, "replay": 0.1},
  "replay_bucket_weights": {"ground": 0.2, "aerial": 0.25, "wall": 0.2, "save": 0.2, "pre_goal": 0.15},
  "reward_weights": {"goal": 10, "touch": 1, "air_touch": 0.5, "air_dribble": 0.3,
                     "ball_speed": 0.05, "boost_pickup": 0.05, "demo": 0.2,
                     "zero_sum": true, "team_spirit": 0.3, "opponent_scale": 1.0},
  "ppo": {"lr": 3e-4, "ent_coef": 0.01, "gamma": 0.99, "gae_lambda": 0.95,
          "clip_range": 0.2, "epochs": 3, "minibatch_size": 16384},
  "self_play": {"chance": 0.25, "snapshot_interval": 500000,
                "timeout_seconds": 300, "no_touch_timeout": 0},
  "structural": {"hidden_dim": 512, "num_layers": 2, "layer_norm": true}
}
```

## Fields and safe ranges

| Section | Key | Default | Clamp range |
| :--- | :--- | :--- | :--- |
| root | `version` | `1` | integer; increment to force a reload (reported as `active_config_version`) |
| `mutator_weights` | `kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`, `save_defense`, `aerial`, `air_dribble`, `double_tap`, `wall_play`, `replay` | `kickoff=1`, rest `0` | `[0, 100]`; all-zero falls back to `kickoff=1` |
| `replay_bucket_weights` | `ground`, `aerial`, `wall`, `save`, `pre_goal` | `0.2/0.25/0.2/0.2/0.15` | `[0, 100]` |
| `reward_weights` | `goal`, `touch`, `shot`, `save`, `assist`, `velocity_ball_to_goal`, `velocity_player_to_ball`, `align_ball_goal`, `air_touch`, `air_dribble`, `ball_speed`, `boost_pickup`, `save_boost`, `demo` | see header | `[0, 100]` (velocity terms see `config.cpp`) |
| | `concede_scale`, `demoed_scale` | `-1`, `0` | `[-10, 10]` |
| | `zero_sum` | `false` | bool; enables per-term `own - opponent_scale * opp_avg` |
| | `team_spirit` | `0` | `[0, 1]`; blends own reward with team average |
| | `opponent_scale` | `1` | `[0, 2]` |
| `ppo` | `lr` | `3e-4` | `[1e-6, 1e-2]` |
| | `ent_coef` | `0.01` | `[0, 0.2]` |
| | `gamma` | `0.99` | `[0.80, 0.9999]` |
| | `gae_lambda` | `0.95` | `[0.50, 1.0]` |
| | `clip_range` | `0.2` | `[0.05, 0.5]` |
| | `vf_coef`, `max_grad_norm` | `0.5`, `0.5` | `[0, 10]`, `[0.05, 20]` |
| | `epochs`, `minibatch_size` | `3`, `16384` | positive integers, bounded in `config.cpp` |
| `self_play` | `chance` | `0.25` | `[0, 1]` |
| | `snapshot_interval` | `500000` | positive integer (steps) |
| | `timeout_seconds` | `300` | `[2, 600]` |
| | `no_touch_timeout` | `0` | `[0, 120]` (`0` = disabled) |
| `structural` | `mode`, `num_envs`, `rollout_steps`, `hidden_dim`, `num_layers`, `layer_norm` | - | informational; compared against the running trainer, mismatches are rejected with a warning |

## Validation rules

- **Malformed JSON, wrong types or non-finite numbers (`NaN`/`Inf`) reject the whole file.** The
  previously active configuration stays in force; nothing is half-applied.
- Finite out-of-range values are **clamped** to the ranges above.
- Mutator names map to GPU state setters: `kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`
  (`ShotStrikerState`), `save_defense`, `aerial`, `air_dribble` (`AirDribbleSetupState`),
  `double_tap`, `wall_play`, `replay` (`ReplayStateSetter`).
- Weighted sampling is done on the GPU with Philox RNG (`--state-setter weighted`), so hot-reloaded
  weights take effect in the next `reset_masked()` without recapturing the CUDA Graph.

## Multi-GPU

With NCCL enabled the reloaded config is packed (`PackedDynamicConfig`) and broadcast from rank 0 so
all ranks apply identical values at the same update.

## `metrics.jsonl`

One JSON object per update (rank 0 only) with reward-invariant fields: `goals_per_min`,
`conceded_per_min`, `touches_per_min`, `aerial_touch_pct`, `avg_shot_speed`, `demos`,
`supersonic_pct`, `avg_boost`, `elo`, `win_rate_vs_snapshots` (`-1` = not yet measured),
`approx_kl`, `clip_fraction`, `entropy`, `value_loss`, `explained_variance`, `sps_env`,
`sps_train`, `vram_mb`, `amp_scale`, `nan_count`, `active_config_version`, plus `update`,
`total_steps`, `env_steps`, `timestamp`.

## Replay file format (GLR1)

64-byte little-endian header (`"GLR1"`, `version=1`, `cars_per_env`, `total_states`,
`floats_per_state`, 5 bucket offsets + counts in states, reserved) followed by `float32` states:
`ball(pos3, vel3, ang_vel3)` + per car `(pos3, vel3, quat wxyz, ang_vel3, boost)`. Buckets: `ground`,
`aerial`, `wall`, `save`, `pre_goal`. Cars are ordered by team (blue/team 0 first, then orange/team 1).
Create with `tools/prepare_replays.py` (`--generate-synthetic N` for tests, `.npy`/`.npz`, or raw
`.replay` through `rrrocket` when `RRROCKET=/path/to/rrrocket` or `rrrocket` is on `PATH`, or
`carball` if installed).
