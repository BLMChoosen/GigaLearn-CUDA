"""Static validation of Phase 5C Stage 2/3 dynamic config templates.

Stdlib only (no third-party imports). Run with:
    python -m pytest tests/python/test_phase5c_configs.py -q

Notes for Stage 2 explore templates (`stage2_*_explore.json`):
- They share the Stage 2 topology metadata (hidden_dim 1024, num_layers 4,
  layer_norm true), setup-heavy mutator curriculum (0.75 setups / 0.25 normal),
  low/moderate initial mechanical rewards and modest style residual weights.
- Policy freezing is a structural CLI concern, not a dynamic config key:
  pair these configs with `--init-policy-weights <bc.npz>` and
  `--freeze-policy-updates N` (plus `--policy-lr 1e-5 --critic-lr 3e-4
  --shared-head-lr 1e-5`, matching the config `ppo.*_lr` values).
- Stage 3 templates use residual style weights (flip_reset, double_tap,
  double_tap_goal, musty_flick, mechanical_goal, air_time, penalty
  spin_without_touch) and self-play against an external opponent pool:
  `pool_fraction = 0.5`, `pool_sampling = "elo"` (or `weighted`).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"

CONFIG_FILES = (
    "stage2_1v1_explore.json",
    "stage2_2v2_explore.json",
    "stage2_1v1.json",
    "stage2_2v2.json",
    "stage3_1v1.json",
    "stage3_2v2.json",
    "stage3_3v3.json",
)

REQUIRED_MUTATORS = (
    "kickoff",
    "fuzzed_kickoff",
    "random",
    "shot_striker",
    "save_defense",
    "aerial",
    "air_dribble",
    "double_tap",
    "wall_play",
    "replay",
    "wall_air_dribble",
    "backboard_double_tap",
    "hood_flick_musty",
)
SETUP_MUTATORS = (
    "aerial",
    "air_dribble",
    "double_tap",
    "wall_play",
    "wall_air_dribble",
    "backboard_double_tap",
    "hood_flick_musty",
)
NORMAL_MUTATORS = (
    "kickoff",
    "fuzzed_kickoff",
    "random",
    "shot_striker",
    "save_defense",
    "replay",
)
REQUIRED_REPLAY_BUCKETS = ("ground", "aerial", "wall", "save", "pre_goal")
NEW_MECHANICAL_KEYS = (
    "flip_reset",
    "double_tap",
    "double_tap_goal",
    "musty_flick",
    "mechanical_goal",
    "air_time",
)
POSITIVE_REWARD_KEYS = (
    "goal",
    "touch",
    "shot",
    "save",
    "assist",
    "velocity_ball_to_goal",
    "velocity_player_to_ball",
    "align_ball_goal",
    "air_touch",
    "air_dribble",
    "ball_speed",
    "boost_pickup",
    "save_boost",
    "demo",
    *NEW_MECHANICAL_KEYS,
)
VALID_POOL_SAMPLING = ("uniform", "elo", "latest", "weighted")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _load_config(name: str) -> dict:
    path = CONFIGS_DIR / name
    assert path.is_file(), f"missing config: {path}"
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    assert isinstance(data, dict), f"{name}: root must be a JSON object"
    return data


def _mode_from_filename(name: str) -> str:
    match = re.match(r"stage[0-9]+_(\d+v\d+)(?:_explore)?\.json$", name)
    assert match is not None, f"cannot derive mode from filename: {name}"
    return match.group(1)


def _assert_int(value: object, label: str, minimum: int = 0) -> None:
    assert isinstance(value, int) and not isinstance(value, bool), f"{label}: expected int"
    assert value >= minimum, f"{label}: expected >= {minimum}, got {value}"


def _assert_clamped_number(value: object, label: str, low: float, high: float) -> None:
    assert _is_number(value), f"{label}: expected finite number"
    assert low <= float(value) <= high, f"{label}: {value} outside [{low}, {high}]"


def _setup_sum(config: dict) -> float:
    return sum(float(config["mutator_weights"][key]) for key in SETUP_MUTATORS)


def _normal_sum(config: dict) -> float:
    return sum(float(config["mutator_weights"][key]) for key in NORMAL_MUTATORS)


def test_all_configs_load_and_match_schema() -> None:
    assert len(CONFIG_FILES) == 7
    for name in CONFIG_FILES:
        config = _load_config(name)

        assert config["version"] == 2 and isinstance(config["version"], int), name

        structural = config["structural"]
        assert isinstance(structural, dict), f"{name}: structural must be object"
        mode = _mode_from_filename(name)
        assert structural["mode"] == mode, f"{name}: mode mismatch"
        _assert_int(structural["num_envs"], f"{name}.structural.num_envs", 1)
        _assert_int(structural["rollout_steps"], f"{name}.structural.rollout_steps", 1)
        assert structural["rollout_steps"] == 16, f"{name}: expected rollout_steps 16"
        assert structural["hidden_dim"] == 1024, f"{name}: expected hidden_dim 1024"
        assert structural["num_layers"] == 4, f"{name}: expected num_layers 4"
        assert structural["layer_norm"] is True, f"{name}: expected layer_norm true"
        assert "activation" not in structural, f"{name}: activation is a CLI flag"
        if mode == "1v1":
            assert structural["num_envs"] == 128, f"{name}: 1v1 expects num_envs 128"
        elif mode == "2v2":
            assert structural["num_envs"] == 64, f"{name}: 2v2 expects num_envs 64"
        else:
            assert mode == "3v3", f"{name}: unexpected mode {mode}"
            assert structural["num_envs"] in (32, 64), f"{name}: 3v3 num_envs 32/64"

        mutators = config["mutator_weights"]
        assert isinstance(mutators, dict) and set(mutators) == set(REQUIRED_MUTATORS), name
        assert len(mutators) == 13
        for key, value in mutators.items():
            _assert_clamped_number(value, f"{name}.mutator_weights.{key}", 1e-9, 100.0)
        assert abs(sum(float(v) for v in mutators.values()) - 1.0) < 1e-6, f"{name}: mutator sum"
        assert abs(_setup_sum(config) + _normal_sum(config) - 1.0) < 1e-6, name

        buckets = config["replay_bucket_weights"]
        assert isinstance(buckets, dict) and set(buckets) == set(REQUIRED_REPLAY_BUCKETS), name
        for key, value in buckets.items():
            _assert_clamped_number(value, f"{name}.replay_bucket_weights.{key}", 0.0, 100.0)
        assert abs(sum(float(v) for v in buckets.values()) - 1.0) < 1e-6, f"{name}: bucket sum"

        rewards = config["reward_weights"]
        assert isinstance(rewards, dict), f"{name}: reward_weights must be object"
        for key in POSITIVE_REWARD_KEYS:
            assert key in rewards, f"{name}: missing reward_weights.{key}"
            _assert_clamped_number(rewards[key], f"{name}.reward_weights.{key}", 0.0, 100.0)
        assert float(rewards["goal"]) == 10.0, f"{name}: goal weight must stay 10"
        assert float(rewards["touch"]) == 1.0, f"{name}: touch weight must stay 1"
        _assert_clamped_number(rewards["concede_scale"], f"{name}.reward_weights.concede_scale", -10.0, 10.0)
        _assert_clamped_number(rewards["demoed_scale"], f"{name}.reward_weights.demoed_scale", -10.0, 10.0)
        assert rewards["zero_sum"] is True, f"{name}: expected zero_sum true"
        _assert_clamped_number(rewards["team_spirit"], f"{name}.reward_weights.team_spirit", 0.0, 1.0)
        _assert_clamped_number(rewards["opponent_scale"], f"{name}.reward_weights.opponent_scale", 0.0, 2.0)

        penalties = config["penalty_weights"]
        assert isinstance(penalties, dict) and set(penalties) == {"spin_without_touch"}, name
        _assert_clamped_number(penalties["spin_without_touch"], f"{name}.penalty_weights.spin_without_touch", 0.0, 100.0)
        assert float(penalties["spin_without_touch"]) > 0.0, f"{name}: penalty should be active"

        ppo = config["ppo"]
        assert isinstance(ppo, dict), f"{name}: ppo must be object"
        _assert_clamped_number(ppo["lr"], f"{name}.ppo.lr", 1e-6, 1e-2)
        _assert_clamped_number(ppo["policy_lr"], f"{name}.ppo.policy_lr", 1e-6, 1e-2)
        _assert_clamped_number(ppo["critic_lr"], f"{name}.ppo.critic_lr", 1e-6, 1e-2)
        _assert_clamped_number(ppo["shared_head_lr"], f"{name}.ppo.shared_head_lr", 1e-6, 1e-2)
        assert float(ppo["policy_lr"]) == 1e-5, f"{name}: policy_lr must be 1e-5"
        assert float(ppo["critic_lr"]) == 3e-4, f"{name}: critic_lr must be 3e-4"
        assert float(ppo["shared_head_lr"]) == 1e-5, f"{name}: shared_head_lr must be 1e-5"
        _assert_clamped_number(ppo["ent_coef"], f"{name}.ppo.ent_coef", 0.0, 0.2)
        _assert_clamped_number(ppo["gamma"], f"{name}.ppo.gamma", 0.80, 0.9999)
        _assert_clamped_number(ppo["gae_lambda"], f"{name}.ppo.gae_lambda", 0.50, 1.0)
        _assert_clamped_number(ppo["clip_range"], f"{name}.ppo.clip_range", 0.05, 0.5)
        _assert_clamped_number(ppo["vf_coef"], f"{name}.ppo.vf_coef", 0.0, 10.0)
        _assert_clamped_number(ppo["max_grad_norm"], f"{name}.ppo.max_grad_norm", 0.05, 20.0)
        assert ppo["epochs"] == 3, f"{name}: epochs must be 3"
        assert ppo["minibatch_size"] == 16384, f"{name}: minibatch_size must be 16384"

        self_play = config["self_play"]
        assert isinstance(self_play, dict), f"{name}: self_play must be object"
        _assert_clamped_number(self_play["chance"], f"{name}.self_play.chance", 0.0, 1.0)
        _assert_int(self_play["snapshot_interval"], f"{name}.self_play.snapshot_interval", 1)
        _assert_clamped_number(self_play["timeout_seconds"], f"{name}.self_play.timeout_seconds", 2.0, 600.0)
        _assert_clamped_number(self_play["no_touch_timeout"], f"{name}.self_play.no_touch_timeout", 0.0, 120.0)
        _assert_clamped_number(self_play["pool_fraction"], f"{name}.self_play.pool_fraction", 0.0, 1.0)
        assert self_play["pool_sampling"] in VALID_POOL_SAMPLING, f"{name}: invalid pool_sampling"
        assert float(self_play["chance"]) == 0.25, f"{name}: self-play chance must be 0.25"


def test_stage2_explore_is_setup_heavy_with_modest_mechanics() -> None:
    for name in ("stage2_1v1_explore.json", "stage2_2v2_explore.json"):
        explore = _load_config(name)
        balanced_name = name.replace("_explore", "")
        balanced = _load_config(balanced_name)

        setup = _setup_sum(explore)
        normal = _normal_sum(explore)
        assert setup > normal, f"{name}: explore curriculum must favor setups"
        assert setup >= 0.65, f"{name}: expected setup-heavy (>=0.65), got {setup}"
        assert abs(setup - 0.75) < 1e-6 and abs(normal - 0.25) < 1e-6, f"{name}: expected 0.75/0.25"
        assert explore["mutator_weights"]["aerial"] >= 0.15, f"{name}: aerial setup weight low"
        assert explore["replay_bucket_weights"]["aerial"] >= 0.35, f"{name}: aerial replay weight low"

        for key in NEW_MECHANICAL_KEYS:
            explore_weight = float(explore["reward_weights"][key])
            balanced_weight = float(balanced["reward_weights"][key])
            assert explore_weight <= balanced_weight, f"{name}: {key} explore weight not modest"
        assert float(explore["reward_weights"]["air_time"]) <= 0.05, f"{name}: air_time too high"
        assert float(explore["penalty_weights"]["spin_without_touch"]) <= 0.05, f"{name}: spin penalty too high"

        self_play = explore["self_play"]
        assert float(self_play["pool_fraction"]) == 0.0, f"{name}: Stage 2 explore has no external pool"
        assert self_play["pool_sampling"] == "uniform", f"{name}: explore sampling should be uniform"


def test_stage2_balanced_keeps_60_40_curriculum() -> None:
    for name in ("stage2_1v1.json", "stage2_2v2.json"):
        config = _load_config(name)
        setup = _setup_sum(config)
        normal = _normal_sum(config)
        assert abs(setup - 0.60) < 1e-6, f"{name}: expected setups 0.60, got {setup}"
        assert abs(normal - 0.40) < 1e-6, f"{name}: expected normal 0.40, got {normal}"
        assert abs(setup + normal - 1.0) < 1e-6, name

        rewards = config["reward_weights"]
        assert float(rewards["flip_reset"]) == 0.5
        assert float(rewards["double_tap"]) == 0.5
        assert float(rewards["double_tap_goal"]) == 1.0
        assert float(rewards["musty_flick"]) == 0.5
        assert float(rewards["mechanical_goal"]) == 1.0
        assert float(rewards["air_time"]) == 0.05
        assert float(config["penalty_weights"]["spin_without_touch"]) == 0.05

        self_play = config["self_play"]
        assert float(self_play["pool_fraction"]) == 0.0, f"{name}: Stage 2 should not use external pool"
        assert self_play["pool_sampling"] == "uniform"


def test_stage3_uses_pool_and_residual_style_weights() -> None:
    expected_modes = {
        "stage3_1v1.json": "1v1",
        "stage3_2v2.json": "2v2",
        "stage3_3v3.json": "3v3",
    }
    for name, mode in expected_modes.items():
        config = _load_config(name)
        assert config["structural"]["mode"] == mode, name

        self_play = config["self_play"]
        assert float(self_play["pool_fraction"]) > 0.0, f"{name}: Stage 3 needs pool_fraction > 0"
        assert float(self_play["pool_fraction"]) == 0.5, f"{name}: expected pool_fraction 0.5"
        assert self_play["pool_sampling"] in VALID_POOL_SAMPLING, f"{name}: invalid pool_sampling"
        assert self_play["pool_sampling"] in ("elo", "weighted"), f"{name}: expected elo/weighted sampling"

        rewards = config["reward_weights"]
        assert float(rewards["goal"]) == 10.0, name
        assert float(rewards["touch"]) == 1.0, name
        assert rewards["zero_sum"] is True, name
        assert float(rewards["team_spirit"]) == 0.2, name
        assert float(rewards["opponent_scale"]) == 1.0, name
        assert float(rewards["flip_reset"]) == 3.0, name
        assert float(rewards["double_tap"]) == 2.0, name
        assert float(rewards["double_tap_goal"]) == 5.0, name
        assert float(rewards["musty_flick"]) == 3.0, name
        assert float(rewards["mechanical_goal"]) == 4.0, name
        assert float(rewards["air_time"]) == 0.2, name
        assert float(rewards["air_touch"]) == 0.5, name
        assert float(rewards["air_dribble"]) == 0.5, name
        assert float(config["penalty_weights"]["spin_without_touch"]) == 0.1, name

        balanced_name = "stage2_2v2.json" if mode == "3v3" else name.replace("stage3_", "stage2_")
        balanced = _load_config(balanced_name)
        for key in (
            "flip_reset",
            "double_tap",
            "double_tap_goal",
            "musty_flick",
            "mechanical_goal",
            "air_time",
            "air_touch",
            "air_dribble",
        ):
            assert float(rewards[key]) > float(balanced["reward_weights"][key]), f"{name}: {key} not residual-higher"
        assert float(config["penalty_weights"]["spin_without_touch"]) > float(
            balanced["penalty_weights"]["spin_without_touch"]
        ), f"{name}: spin penalty not higher than Stage 2"
        assert float(self_play["chance"]) == 0.25, f"{name}: expected self_play chance 0.25"


def test_stage3_3v3_is_valid_optional_mode() -> None:
    config = _load_config("stage3_3v3.json")
    assert config["structural"]["mode"] == "3v3"
    assert config["structural"]["num_envs"] == 32
    assert config["structural"]["rollout_steps"] == 16
    assert float(config["self_play"]["pool_fraction"]) > 0.0


def test_configs_have_no_unknown_top_level_keys() -> None:
    allowed_top_level = {
        "version",
        "structural",
        "mutator_weights",
        "replay_bucket_weights",
        "reward_weights",
        "penalty_weights",
        "ppo",
        "self_play",
    }
    for name in CONFIG_FILES:
        config = _load_config(name)
        assert set(config) == allowed_top_level, f"{name}: unexpected top-level keys {set(config) ^ allowed_top_level}"
