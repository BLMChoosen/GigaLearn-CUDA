"""Phase 5C supervisor tests: new reward/penalty/pool bounds, prompt metrics, anti-hack rules."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
SUPERVISOR_SCRIPT = TOOLS_DIR / "supervisor.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import supervisor  # noqa: E402

NEW_REWARD_KEYS = (
    "flip_reset",
    "double_tap",
    "double_tap_goal",
    "musty_flick",
    "mechanical_goal",
    "air_time",
)

NEW_REWARD_METRIC_KEYS = (
    "reward_flip_reset",
    "reward_double_tap",
    "reward_double_tap_goal",
    "reward_musty_flick",
    "reward_mechanical_goal",
    "reward_air_time",
)

NEW_PENALTY_METRIC_KEYS = ("penalty_spin_without_touch",)

NEW_POOL_METRIC_KEYS = (
    "pool_entries",
    "pool_elo",
    "pool_win_rate",
    "pool_selected_id",
)


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _run_tool(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SUPERVISOR_SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# PARAM_BOUNDS / default config / clamping / guardrails
# ---------------------------------------------------------------------------


def test_phase5c_param_bounds_and_default_config_roundtrip() -> None:
    for key in NEW_REWARD_KEYS:
        assert supervisor.PARAM_BOUNDS[f"reward_weights.{key}"] == (0.0, 100.0, False)
    assert supervisor.PARAM_BOUNDS["penalty_weights.spin_without_touch"] == (0.0, 100.0, False)
    assert supervisor.PARAM_BOUNDS["self_play.pool_fraction"] == (0.0, 1.0, False)

    default_cfg = supervisor.default_dynamic_config()
    for key in NEW_REWARD_KEYS:
        assert key in default_cfg["reward_weights"]
        assert default_cfg["reward_weights"][key] == 0.0
    assert default_cfg["penalty_weights"] == {"spin_without_touch": 0.0}
    assert default_cfg["self_play"]["pool_fraction"] == 0.0
    assert default_cfg["self_play"]["pool_sampling"] == "uniform"

    # Default config round-trips through clamp_config unchanged.
    assert supervisor.clamp_config(default_cfg) == default_cfg
    assert supervisor.clamp_config(supervisor.clamp_config(default_cfg)) == default_cfg

    # Sensible zero-activation steps exist for all new numeric terms.
    for key in (
        *(f"reward_weights.{k}" for k in NEW_REWARD_KEYS),
        "penalty_weights.spin_without_touch",
        "self_play.pool_fraction",
    ):
        step = supervisor.ZERO_ACTIVATION_STEP[key]
        assert 0.0 < step <= 0.5


def test_phase5c_clamp_config_new_fields_and_preserves_pool_sampling() -> None:
    dirty = {
        "version": 3,
        "reward_weights": {
            "flip_reset": -5.0,
            "double_tap": 250.0,
            "double_tap_goal": 12.5,
            "musty_flick": "not-a-number",
            "mechanical_goal": float("nan"),
            "air_time": 100.0,
        },
        "penalty_weights": {"spin_without_touch": -3.0},
        "self_play": {"pool_fraction": 2.5, "pool_sampling": "elo"},
    }
    clamped = supervisor.clamp_config(dirty)
    assert clamped["version"] == 3
    assert clamped["reward_weights"]["flip_reset"] == 0.0
    assert clamped["reward_weights"]["double_tap"] == 100.0
    assert clamped["reward_weights"]["double_tap_goal"] == 12.5
    assert clamped["reward_weights"]["musty_flick"] == 0.0  # invalid -> default
    assert clamped["reward_weights"]["mechanical_goal"] == 0.0  # NaN -> default
    assert clamped["reward_weights"]["air_time"] == 100.0
    assert clamped["penalty_weights"]["spin_without_touch"] == 0.0
    assert clamped["self_play"]["pool_fraction"] == 1.0
    assert clamped["self_play"]["pool_sampling"] == "elo"

    # Missing nested penalty_weights and self_play keys are filled from defaults.
    partial = supervisor.clamp_config({"self_play": {"pool_sampling": "latest"}})
    assert partial["penalty_weights"] == {"spin_without_touch": 0.0}
    assert partial["self_play"]["pool_fraction"] == 0.0
    assert partial["self_play"]["pool_sampling"] == "latest"

    # Unknown string pool_sampling is preserved untouched; non-string falls back.
    for sampling in ("uniform", "elo", "latest", "weighted", "custom_sampling"):
        out = supervisor.clamp_config({"self_play": {"pool_sampling": sampling}})
        assert out["self_play"]["pool_sampling"] == sampling
    bad_sampling = supervisor.clamp_config({"self_play": {"pool_sampling": 123}})
    assert bad_sampling["self_play"]["pool_sampling"] == "uniform"

    # High/low penalty and pool_fraction bounds.
    high = supervisor.clamp_config(
        {
            "penalty_weights": {"spin_without_touch": 500.0},
            "self_play": {"pool_fraction": -2.0},
        }
    )
    assert high["penalty_weights"]["spin_without_touch"] == 100.0
    assert high["self_play"]["pool_fraction"] == 0.0


def test_phase5c_clamp_param_value_and_guardrails_new_params() -> None:
    assert supervisor.clamp_param_value("reward_weights.flip_reset", 5.0) == 5.0
    assert supervisor.clamp_param_value("reward_weights.air_time", 250.0) == 100.0
    assert supervisor.clamp_param_value("reward_weights.mechanical_goal", -1.0) == 0.0
    assert supervisor.clamp_param_value("penalty_weights.spin_without_touch", 150.0) == 100.0
    assert supervisor.clamp_param_value("penalty_weights.spin_without_touch", -5.0) == 0.0
    assert supervisor.clamp_param_value("self_play.pool_fraction", 2.0) == 1.0
    assert supervisor.clamp_param_value("self_play.pool_fraction", -0.5) == 0.0
    with pytest.raises(KeyError):
        supervisor.clamp_param_value("self_play.pool_sampling", "elo")
    with pytest.raises(KeyError):
        supervisor.clamp_param_value("penalty_weights.unknown", 1.0)

    cfg = supervisor.default_dynamic_config()
    cfg["self_play"]["pool_sampling"] = "weighted"
    new_cfg, applied, rejected, blocked = supervisor.apply_guardrails(
        cfg,
        {
            "reward_weights.flip_reset": 50.0,  # zero activation -> 0.05
            "penalty_weights.spin_without_touch": 50.0,  # zero activation -> 0.05
            "self_play.pool_fraction": 1.0,  # zero activation -> 0.05
        },
        latest_update=20,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=3,
        max_rel_step=0.25,
    )
    assert blocked is False
    assert applied == {
        "reward_weights.flip_reset": pytest.approx(0.05),
        "penalty_weights.spin_without_touch": pytest.approx(0.05),
        "self_play.pool_fraction": pytest.approx(0.05),
    }
    assert rejected == {}
    assert new_cfg["version"] == cfg["version"] + 1
    assert new_cfg["self_play"]["pool_sampling"] == "weighted"
    assert supervisor.clamp_config(new_cfg) == new_cfg

    # Relative +-25% step on non-zero new values.
    cfg2 = supervisor.default_dynamic_config()
    cfg2["reward_weights"]["flip_reset"] = 10.0
    cfg2["reward_weights"]["air_time"] = 20.0
    cfg2["penalty_weights"]["spin_without_touch"] = 4.0
    cfg2["self_play"]["pool_fraction"] = 0.40
    new_cfg2, applied2, rejected2, _ = supervisor.apply_guardrails(
        cfg2,
        {
            "reward_weights.flip_reset": 100.0,  # +25% -> 12.5
            "reward_weights.air_time": 0.0,  # -25% -> 15.0
            "penalty_weights.spin_without_touch": 100.0,  # +25% -> 5.0
            "self_play.pool_fraction": 1.0,  # +25% -> 0.5
        },
        latest_update=30,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=4,
        max_rel_step=0.25,
    )
    assert rejected2 == {}
    assert applied2["reward_weights.flip_reset"] == pytest.approx(12.5)
    assert applied2["reward_weights.air_time"] == pytest.approx(15.0)
    assert applied2["penalty_weights.spin_without_touch"] == pytest.approx(5.0)
    assert applied2["self_play.pool_fraction"] == pytest.approx(0.5)
    assert new_cfg2["self_play"]["pool_sampling"] == "uniform"

    # Missing nested penalty_weights in current config is handled by clamp/defaults.
    cfg_missing = {k: v for k, v in cfg.items() if k != "penalty_weights"}
    new_cfg3, applied3, rejected3, _ = supervisor.apply_guardrails(
        cfg_missing,
        {"penalty_weights.spin_without_touch": 50.0},
        latest_update=40,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=2,
    )
    assert rejected3 == {}
    assert applied3["penalty_weights.spin_without_touch"] == pytest.approx(0.05)
    assert new_cfg3["penalty_weights"]["spin_without_touch"] == pytest.approx(0.05)

    # Rejections: unknown, non-finite, boolean, max_deltas_exceeded.
    _, applied4, rejected4, _ = supervisor.apply_guardrails(
        cfg2,
        {
            "reward_weights.air_time": float("nan"),
            "penalty_weights.spin_without_touch": float("inf"),
            "reward_weights.double_tap": True,
            "penalty_weights.other": 1.0,
            "self_play.pool_sampling": "elo",
        },
        latest_update=50,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=2,
    )
    assert applied4 == {}
    assert rejected4["reward_weights.air_time"] == "non_finite_or_invalid"
    assert rejected4["penalty_weights.spin_without_touch"] == "non_finite_or_invalid"
    assert rejected4["reward_weights.double_tap"] == "invalid_boolean"
    assert rejected4["penalty_weights.other"] == "unknown_parameter"
    assert rejected4["self_play.pool_sampling"] == "unknown_parameter"

    _, applied5, rejected5, _ = supervisor.apply_guardrails(
        cfg2,
        {
            "reward_weights.flip_reset": 12.0,
            "reward_weights.air_time": 24.0,
            "penalty_weights.spin_without_touch": 4.8,
        },
        latest_update=60,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=2,
    )
    assert set(applied5.keys()) == {
        "reward_weights.flip_reset",
        "reward_weights.air_time",
    }
    assert "max_deltas_exceeded" in rejected5["penalty_weights.spin_without_touch"]


def test_phase5c_hot_reload_validation_roundtrip(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    cfg = supervisor.default_dynamic_config()
    cfg["version"] = 7
    cfg["reward_weights"].update(
        {
            "flip_reset": 2.0,
            "double_tap": 1.5,
            "double_tap_goal": 4.0,
            "musty_flick": 1.0,
            "mechanical_goal": 5.0,
            "air_time": 0.5,
        }
    )
    cfg["penalty_weights"]["spin_without_touch"] = 1.25
    cfg["self_play"]["pool_fraction"] = 0.5
    cfg["self_play"]["pool_sampling"] = "elo"
    _write_json(config_path, cfg)

    sup = supervisor.Supervisor(supervisor.SupervisorConfig(config_path=config_path))
    loaded = sup.load_config()
    assert loaded == cfg
    assert supervisor.clamp_config(loaded) == loaded

    # Out-of-bounds values in a hot-reloaded config are clamped while preserving sampling.
    dirty = json.loads(json.dumps(cfg))
    dirty["reward_weights"]["air_time"] = 999.0
    dirty["reward_weights"]["musty_flick"] = -2.0
    dirty["penalty_weights"]["spin_without_touch"] = 250.0
    dirty["self_play"]["pool_fraction"] = 5.0
    _write_json(config_path, dirty)
    reloaded = sup.load_config()
    assert reloaded["reward_weights"]["air_time"] == 100.0
    assert reloaded["reward_weights"]["musty_flick"] == 0.0
    assert reloaded["penalty_weights"]["spin_without_touch"] == 100.0
    assert reloaded["self_play"]["pool_fraction"] == 1.0
    assert reloaded["self_play"]["pool_sampling"] == "elo"
    assert supervisor.clamp_config(reloaded) == reloaded

    # Guardrail edit on new fields produces a config that round-trips via clamp_config.
    new_cfg, applied, rejected, _ = supervisor.apply_guardrails(
        cfg,
        {
            "reward_weights.air_time": 0.6,  # +20% within +-25%
            "self_play.pool_fraction": 0.6,  # +20% within +-25%
        },
        latest_update=100,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=2,
        max_rel_step=0.25,
    )
    assert rejected == {}
    assert applied["reward_weights.air_time"] == pytest.approx(0.6)
    assert applied["self_play.pool_fraction"] == pytest.approx(0.6)
    assert new_cfg["version"] == 8
    assert new_cfg["self_play"]["pool_sampling"] == "elo"
    assert supervisor.clamp_config(new_cfg) == new_cfg


# ---------------------------------------------------------------------------
# LLM prompt metrics / instructions
# ---------------------------------------------------------------------------


def test_phase5c_llm_prompt_includes_new_metrics_and_rules() -> None:
    cfg = supervisor.default_dynamic_config()
    rows = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "air_dribble_events": 3,
            "flip_reset_events": 1,
            "double_tap_events": 2,
            "double_tap_goals": 1,
            "musty_flick_events": 4,
            "mechanical_goals": 2,
            "mechanical_goal_pct": 12.5,
            "air_time_pct": 8.0,
            "spin_without_touch_pct": 1.5,
            "reward_flip_reset": 0.25,
            "reward_double_tap": 0.1,
            "reward_double_tap_goal": 0.4,
            "reward_musty_flick": 0.05,
            "reward_mechanical_goal": 0.5,
            "reward_air_time": 0.75,
            "penalty_spin_without_touch": 0.02,
            "pool_entries": 4,
            "pool_elo": 1040.5,
            "pool_win_rate": 0.625,
            "pool_selected_id": "bc_stage1_v1",
            "guard_winrate": 0.75,
            "guard_air_dribble_per_min": 0.4,
            "guard_flip_reset_per_min": 0.2,
            "guard_double_tap_per_min": 0.3,
            "guard_musty_per_min": 0.1,
            "guard_mechanical_goal_pct": 20.0,
            "guard_freestyle_score": 1.4,
            "guard_episodes": 100,
        }
    ]
    prompt = supervisor._build_llm_prompt(rows, cfg)

    for name in (
        *supervisor.FREESTYLE_METRIC_KEYS,
        *supervisor.GUARD_METRIC_KEYS,
        "guard_episodes",
        *NEW_REWARD_METRIC_KEYS,
        *NEW_PENALTY_METRIC_KEYS,
        *NEW_POOL_METRIC_KEYS,
    ):
        assert name in prompt, f"missing metric {name} in LLM prompt"

    for param in (
        "reward_weights.flip_reset",
        "reward_weights.double_tap",
        "reward_weights.double_tap_goal",
        "reward_weights.musty_flick",
        "reward_weights.mechanical_goal",
        "reward_weights.air_time",
        "penalty_weights.spin_without_touch",
        "self_play.pool_fraction",
    ):
        assert param in prompt, f"missing parameter {param} in LLM prompt"

    lowered = prompt.lower()
    assert "anti-reward-hacking" in lowered
    assert "reward_hacking_spin_without_touch" in prompt
    assert "reward_hacking_air_time_dominance" in prompt
    assert "reward-hack-guard" in prompt
    assert "spin_without_touch_pct" in prompt
    assert "bc_stage1_v1" in prompt
    # Existing guardrails/policy text remains intact.
    assert "param_bounds" in lowered
    assert "never edit cuda" in lowered
    assert "observation builder" in lowered or "obs builder" in lowered
    assert "action space" in lowered
    assert "network structure" in lowered or "topology" in lowered
    assert "structural fields" in lowered
    assert "reward code" in lowered
    assert "+-25%" in prompt
    assert "at most 2" in lowered
    assert "cooldown" in lowered
    assert "docs/supervisor_prompt.md" in lowered
    assert "no-op" in lowered or "empty deltas" in lowered
    assert "> 15%" in prompt

    # New columns are included only when present in the recent tail.
    bare_rows = [
        {
            "update": 1,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
        }
    ]
    bare_prompt = supervisor._build_llm_prompt(bare_rows, cfg)
    header = next(line for line in bare_prompt.splitlines() if line.startswith("| update |"))
    for name in (
        *NEW_REWARD_METRIC_KEYS,
        *NEW_PENALTY_METRIC_KEYS,
        *NEW_POOL_METRIC_KEYS,
    ):
        assert name not in header


# ---------------------------------------------------------------------------
# Anti-reward-hacking rules
# ---------------------------------------------------------------------------


def test_phase5c_reward_hack_spin_without_touch_rule() -> None:
    def rows(base_spin: float, latest_spin: float, **latest_extra: object) -> list[dict]:
        base = {
            "update": 10,
            "elo": 1000.0,
            "nan_count": 0,
            "spin_without_touch_pct": base_spin,
            "air_dribble_events": 5,
            "touches_per_min": 20.0,
        }
        latest = {
            "update": 11,
            "elo": 1000.0,
            "nan_count": 0,
            "spin_without_touch_pct": latest_spin,
            "air_dribble_events": 5,
            "touches_per_min": 20.0,
        }
        latest.update(latest_extra)
        return [base, latest]

    fired = supervisor.evaluate_reward_hacking(rows(10.0, 26.0))
    assert len(fired) == 1
    assert fired[0].startswith("reward_hacking_spin_without_touch")

    # Exact threshold boundaries (>=) fire.
    assert supervisor.evaluate_reward_hacking(rows(20.0, 25.0))
    assert supervisor.evaluate_reward_hacking(rows(10.0, 25.0))

    # Below spin % threshold or below rise threshold does not fire.
    assert supervisor.evaluate_reward_hacking(rows(10.0, 24.9)) == []
    assert supervisor.evaluate_reward_hacking(rows(21.0, 25.9)) == []  # rise 4.9 < 5

    # Mechanic or touch improvement suppresses the spin rule.
    assert supervisor.evaluate_reward_hacking(rows(10.0, 40.0, air_dribble_events=6)) == []
    assert supervisor.evaluate_reward_hacking(rows(10.0, 40.0, touches_per_min=20.5)) == []

    # Baseline missing air_dribble_events/touches_per_min counts as 0.
    baseline_missing = [
        {"update": 10, "elo": 1000.0, "nan_count": 0, "spin_without_touch_pct": 10.0},
        {"update": 11, "elo": 1000.0, "nan_count": 0, "spin_without_touch_pct": 30.0},
    ]
    assert supervisor.evaluate_reward_hacking(baseline_missing)
    # Non-finite baseline spin rows are skipped when finding earliest finite baseline.
    skipped_nonfinite = [
        {"update": 9, "spin_without_touch_pct": None},
        {"update": 10, "spin_without_touch_pct": 10.0, "air_dribble_events": 1},
        {"update": 11, "spin_without_touch_pct": 30.0, "air_dribble_events": 1},
    ]
    assert supervisor.evaluate_reward_hacking(skipped_nonfinite)

    # Latest missing/non-finite spin or only one finite row does not fire.
    assert supervisor.evaluate_reward_hacking(rows(10.0, float("nan"))) == []
    single = [{"update": 11, "spin_without_touch_pct": 40.0}]
    assert supervisor.evaluate_reward_hacking(single) == []

    # Invalid/zero-episode guard rows are not required for the spin rule.
    invalid_guard = rows(10.0, 40.0)
    for row in invalid_guard:
        row["guard_episodes"] = 0
    assert supervisor.evaluate_reward_hacking(invalid_guard)

    # Custom thresholds and check_rollback wiring.
    custom = rows(10.0, 18.0)
    assert supervisor.evaluate_reward_hacking(
        custom, spin_pct_threshold=15.0, spin_rise_threshold=5.0
    )
    assert supervisor.evaluate_reward_hacking(
        custom, spin_pct_threshold=20.0, spin_rise_threshold=5.0
    ) == []
    state = supervisor.default_rollback_state()
    should_off, reason_off, _, _ = supervisor.check_rollback(rows(10.0, 40.0), state)
    assert should_off is False
    assert reason_off == ""
    should_on, reason_on, _, _ = supervisor.check_rollback(
        rows(10.0, 40.0), state, reward_hack_guard=True
    )
    assert should_on is True
    assert reason_on.startswith("reward_hacking_spin_without_touch")


def test_phase5c_reward_hack_air_time_dominance_rule() -> None:
    def latest_row(**overrides: object) -> dict:
        row: dict[str, object] = {
            "update": 11,
            "elo": 1000.0,
            "nan_count": 0,
            "reward_flip_reset": 1.0,
            "reward_double_tap": 1.0,
            "reward_double_tap_goal": 0.0,
            "reward_musty_flick": 0.0,
            "reward_mechanical_goal": 0.0,
            "reward_air_time": 8.0,
            "flip_reset_events": 0,
            "double_tap_events": 0,
            "musty_flick_events": 0,
            "air_dribble_events": 0,
        }
        row.update(overrides)
        return row

    def rows(**overrides: object) -> list[dict]:
        return [
            {"update": 10, "elo": 1000.0, "nan_count": 0},
            latest_row(**overrides),
        ]

    fired = supervisor.evaluate_reward_hacking(rows())
    assert len(fired) == 1
    assert fired[0].startswith("reward_hacking_air_time_dominance")

    # Exact share boundary (>= 0.8) fires.
    assert supervisor.evaluate_reward_hacking(rows(reward_air_time=8.0))

    # Below dominance threshold does not fire.
    assert supervisor.evaluate_reward_hacking(rows(reward_air_time=7.9)) == []
    assert supervisor.evaluate_reward_hacking(
        rows(reward_air_time=9.0), airtime_dominance=0.95
    ) == []

    # Any mechanic event suppresses the rule.
    for event_key in (
        "flip_reset_events",
        "double_tap_events",
        "musty_flick_events",
        "air_dribble_events",
    ):
        assert supervisor.evaluate_reward_hacking(rows(**{event_key: 1})) == []

    # Total reward magnitude 0 / undefined / non-finite does not fire (no 0/0).
    assert supervisor.evaluate_reward_hacking(
        rows(
            reward_flip_reset=0.0,
            reward_double_tap=0.0,
            reward_air_time=0.0,
        )
    ) == []
    assert supervisor.evaluate_reward_hacking(rows(reward_air_time=float("nan"))) == []
    assert supervisor.evaluate_reward_hacking(
        rows(
            reward_flip_reset=float("nan"),
            reward_double_tap=float("inf"),
            reward_air_time=float("nan"),
        )
    ) == []
    all_missing = [{"update": 10}, {"update": 11}]
    assert supervisor.evaluate_reward_hacking(all_missing) == []

    # Missing events count as zero; negative/magnitude handling uses absolute values.
    assert supervisor.evaluate_reward_hacking(
        rows(
            reward_flip_reset=-1.0,
            reward_double_tap=1.0,
            reward_air_time=8.0,
            flip_reset_events=None,
        )
    )
    # reward_air_time zero with other terms present is not dominance.
    assert supervisor.evaluate_reward_hacking(rows(reward_air_time=0.0)) == []

    state = supervisor.default_rollback_state()
    should_off, reason_off, _, _ = supervisor.check_rollback(rows(), state)
    assert should_off is False
    assert reason_off == ""
    should_on, reason_on, _, _ = supervisor.check_rollback(
        rows(), state, reward_hack_guard=True
    )
    assert should_on is True
    assert reason_on.startswith("reward_hacking_air_time_dominance")


def test_phase5c_check_rollback_combines_rules_and_preserves_existing_when_disabled() -> None:
    state = supervisor.default_rollback_state()

    # Existing nan_count rollback is unchanged when the guard is disabled.
    nan_rows = [
        {"update": 10, "elo": 1000.0, "nan_count": 0, "spin_without_touch_pct": 5.0},
        {"update": 11, "elo": 1000.0, "nan_count": 3, "spin_without_touch_pct": 40.0},
    ]
    should_nan, reason_nan, _, _ = supervisor.check_rollback(nan_rows, state)
    assert should_nan is True
    assert reason_nan == "nan_count > 0 detected at update(s) [11]"
    # With guard enabled, the hack reason is combined with the existing reason.
    should_nan_on, reason_nan_on, _, _ = supervisor.check_rollback(
        nan_rows, state, reward_hack_guard=True
    )
    assert should_nan_on is True
    assert reason_nan_on.startswith("nan_count > 0 detected at update(s) [11]")
    assert "reward_hacking_spin_without_touch" in reason_nan_on

    # Existing ELO rollback is unchanged when disabled.
    elo_rows = [
        {"update": 10, "elo": 1100.0, "nan_count": 0, "spin_without_touch_pct": 5.0},
        {"update": 11, "elo": 1080.0, "nan_count": 0, "spin_without_touch_pct": 40.0},
    ]
    should_elo, reason_elo, _, _ = supervisor.check_rollback(elo_rows, state)
    assert should_elo is True
    assert reason_elo.startswith("elo dropped by 20.00")

    # Existing guard rollback is unchanged when disabled; combined when enabled.
    guard_rows = [
        {
            "update": 9,
            "elo": 1000.0,
            "nan_count": 0,
            "spin_without_touch_pct": 5.0,
            "air_dribble_events": 2,
            "touches_per_min": 10.0,
            "guard_winrate": 0.80,
            "guard_freestyle_score": 2.0,
            "guard_episodes": 100,
        },
        {
            "update": 11,
            "elo": 1000.0,
            "nan_count": 0,
            "spin_without_touch_pct": 35.0,
            "air_dribble_events": 2,
            "touches_per_min": 10.0,
            "guard_winrate": 0.50,
            "guard_freestyle_score": 2.0,
            "guard_episodes": 100,
        },
    ]
    guard_state = {
        "pending_evaluation": True,
        "last_edit_update": 10,
        "pre_edit_guard_winrate": 0.80,
        "pre_edit_guard_freestyle_score": 2.0,
        "best_elo": 1000.0,
    }
    should_guard, reason_guard, _, _ = supervisor.check_rollback(guard_rows, guard_state)
    assert should_guard is True
    assert reason_guard.startswith("guard_winrate dropped")
    assert "reward_hacking" not in reason_guard

    should_guard_on, reason_guard_on, _, _ = supervisor.check_rollback(
        guard_rows, guard_state, reward_hack_guard=True
    )
    assert should_guard_on is True
    assert reason_guard_on.startswith("guard_winrate dropped")
    assert "reward_hacking_spin_without_touch" in reason_guard_on

    # Rows that would fire the hack rules alone do not roll back when disabled.
    hack_only_rows = [
        {
            "update": 10,
            "elo": 1000.0,
            "nan_count": 0,
            "spin_without_touch_pct": 10.0,
            "air_dribble_events": 1,
            "touches_per_min": 10.0,
            "reward_air_time": 1.0,
        },
        {
            "update": 11,
            "elo": 1000.0,
            "nan_count": 0,
            "spin_without_touch_pct": 40.0,
            "air_dribble_events": 0,
            "touches_per_min": 9.0,
            "reward_air_time": 9.0,
            "reward_flip_reset": 1.0,
        },
    ]
    should_off, reason_off, best_elo, _ = supervisor.check_rollback(hack_only_rows, state)
    assert should_off is False
    assert reason_off == ""
    assert best_elo == pytest.approx(1000.0)
    should_on, reason_on, _, _ = supervisor.check_rollback(
        hack_only_rows, state, reward_hack_guard=True
    )
    assert should_on is True
    assert reason_on.startswith("reward_hacking_spin_without_touch")
    assert "reward_hacking_air_time_dominance" in reason_on

    # Already rolled back at the latest update: no repeated rollback.
    rolled_state = dict(state)
    rolled_state["last_rollback_update"] = 11
    should_after_rb, reason_after_rb, _, _ = supervisor.check_rollback(
        hack_only_rows, rolled_state, reward_hack_guard=True
    )
    assert should_after_rb is False
    assert reason_after_rb == ""


# ---------------------------------------------------------------------------
# CLI flags wiring
# ---------------------------------------------------------------------------


def test_phase5c_cli_reward_hack_guard_flags_and_defaults(tmp_path: Path) -> None:
    parser = supervisor.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.reward_hack_guard is False
    assert defaults.reward_hack_spin_pct == 25.0
    assert defaults.reward_hack_spin_rise == 5.0
    assert defaults.reward_hack_airtime_dominance == 0.8

    parsed = parser.parse_args(
        [
            "--reward-hack-guard",
            "--reward-hack-spin-pct",
            "30.0",
            "--reward-hack-spin-rise",
            "7.5",
            "--reward-hack-airtime-dominance",
            "0.9",
        ]
    )
    assert parsed.reward_hack_guard is True
    assert parsed.reward_hack_spin_pct == 30.0
    assert parsed.reward_hack_spin_rise == 7.5
    assert parsed.reward_hack_airtime_dominance == 0.9

    sup_defaults = supervisor.SupervisorConfig()
    assert sup_defaults.reward_hack_guard is False
    assert sup_defaults.reward_hack_spin_pct == 25.0
    assert sup_defaults.reward_hack_spin_rise == 5.0
    assert sup_defaults.reward_hack_airtime_dominance == 0.8

    metrics_path = tmp_path / "metrics.jsonl"
    config_path = tmp_path / "config.json"
    log_path = tmp_path / "decision_log.md"
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)
    _write_jsonl(
        metrics_path,
        [
            {
                "update": 10,
                "elo": 1000.0,
                "nan_count": 0,
                "spin_without_touch_pct": 10.0,
                "air_dribble_events": 4,
                "touches_per_min": 20.0,
            },
            {
                "update": 11,
                "elo": 1000.0,
                "nan_count": 0,
                "spin_without_touch_pct": 30.0,
                "air_dribble_events": 4,
                "touches_per_min": 20.0,
            },
        ],
    )
    base_args = [
        "--metrics",
        str(metrics_path),
        "--config",
        str(config_path),
        "--log",
        str(log_path),
        "--save-dir",
        str(save_dir),
        "--mode",
        "rule",
        "--once",
    ]

    # Default: guard disabled, no rollback.
    res_off = _run_tool(base_args)
    assert res_off.returncode == 0, res_off.stderr
    dec_off = json.loads(res_off.stdout.strip().splitlines()[-1])
    assert dec_off["action"] != "rollback"
    assert dec_off["rolled_back"] is False
    assert not (save_dir / "rollback_request.json").exists()

    # Enabled via CLI: rollback with reward_hacking reason.
    res_on = _run_tool([*base_args, "--reward-hack-guard"])
    assert res_on.returncode == 0, res_on.stderr
    dec_on = json.loads(res_on.stdout.strip().splitlines()[-1])
    assert dec_on["action"] == "rollback"
    assert dec_on["rolled_back"] is True
    assert dec_on["rollback_reason"].startswith("reward_hacking_spin_without_touch")
    rb_req = json.loads((save_dir / "rollback_request.json").read_text(encoding="utf-8"))
    assert rb_req["reason"].startswith("reward_hacking_spin_without_touch")

    # Custom threshold prevents firing (reset state/save dir).
    save_dir2 = tmp_path / "save2"
    save_dir2.mkdir()
    args_custom = [
        "--metrics",
        str(metrics_path),
        "--config",
        str(config_path),
        "--log",
        str(log_path),
        "--save-dir",
        str(save_dir2),
        "--mode",
        "rule",
        "--reward-hack-guard",
        "--reward-hack-spin-pct",
        "35.0",
        "--once",
    ]
    res_custom = _run_tool(args_custom)
    assert res_custom.returncode == 0, res_custom.stderr
    dec_custom = json.loads(res_custom.stdout.strip().splitlines()[-1])
    assert dec_custom["action"] != "rollback"
    assert not (save_dir2 / "rollback_request.json").exists()

    # Air-time dominance via CLI.
    save_dir3 = tmp_path / "save3"
    save_dir3.mkdir()
    airtime_metrics = tmp_path / "metrics_airtime.jsonl"
    _write_jsonl(
        airtime_metrics,
        [
            {"update": 10, "elo": 1000.0, "nan_count": 0},
            {
                "update": 11,
                "elo": 1000.0,
                "nan_count": 0,
                "reward_air_time": 9.0,
                "reward_flip_reset": 1.0,
                "flip_reset_events": 0,
                "double_tap_events": 0,
                "musty_flick_events": 0,
                "air_dribble_events": 0,
            },
        ],
    )
    res_air = _run_tool(
        [
            "--metrics",
            str(airtime_metrics),
            "--config",
            str(config_path),
            "--log",
            str(log_path),
            "--save-dir",
            str(save_dir3),
            "--mode",
            "rule",
            "--reward-hack-guard",
            "--once",
        ]
    )
    assert res_air.returncode == 0, res_air.stderr
    dec_air = json.loads(res_air.stdout.strip().splitlines()[-1])
    assert dec_air["action"] == "rollback"
    assert dec_air["rollback_reason"].startswith("reward_hacking_air_time_dominance")
