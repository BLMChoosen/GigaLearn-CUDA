#!/usr/bin/env python3
"""Training metrics supervisor, guardrail engine, and auto-rollback daemon for GigaLearn-CUDA."""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

PARAM_BOUNDS: dict[str, tuple[float, float, bool]] = {
    # mutator_weights (float)
    "mutator_weights.kickoff": (0.0, 100.0, False),
    "mutator_weights.fuzzed_kickoff": (0.0, 100.0, False),
    "mutator_weights.random": (0.0, 100.0, False),
    "mutator_weights.shot_striker": (0.0, 100.0, False),
    "mutator_weights.save_defense": (0.0, 100.0, False),
    "mutator_weights.aerial": (0.0, 100.0, False),
    "mutator_weights.air_dribble": (0.0, 100.0, False),
    "mutator_weights.double_tap": (0.0, 100.0, False),
    "mutator_weights.wall_play": (0.0, 100.0, False),
    "mutator_weights.replay": (0.0, 100.0, False),
    "mutator_weights.wall_air_dribble": (0.0, 100.0, False),
    "mutator_weights.backboard_double_tap": (0.0, 100.0, False),
    "mutator_weights.hood_flick_musty": (0.0, 100.0, False),
    # replay_bucket_weights (float)
    "replay_bucket_weights.ground": (0.0, 100.0, False),
    "replay_bucket_weights.aerial": (0.0, 100.0, False),
    "replay_bucket_weights.wall": (0.0, 100.0, False),
    "replay_bucket_weights.save": (0.0, 100.0, False),
    "replay_bucket_weights.pre_goal": (0.0, 100.0, False),
    # reward_weights
    "reward_weights.goal": (0.0, 100.0, False),
    "reward_weights.concede_scale": (-10.0, 10.0, False),
    "reward_weights.touch": (0.0, 100.0, False),
    "reward_weights.shot": (0.0, 100.0, False),
    "reward_weights.save": (0.0, 100.0, False),
    "reward_weights.assist": (0.0, 100.0, False),
    "reward_weights.velocity_ball_to_goal": (0.0, 100.0, False),
    "reward_weights.velocity_player_to_ball": (0.0, 100.0, False),
    "reward_weights.align_ball_goal": (0.0, 100.0, False),
    "reward_weights.air_touch": (0.0, 100.0, False),
    "reward_weights.air_dribble": (0.0, 100.0, False),
    "reward_weights.ball_speed": (0.0, 100.0, False),
    "reward_weights.boost_pickup": (0.0, 100.0, False),
    "reward_weights.save_boost": (0.0, 100.0, False),
    "reward_weights.demo": (0.0, 100.0, False),
    "reward_weights.demoed_scale": (-10.0, 10.0, False),
    "reward_weights.flip_reset": (0.0, 100.0, False),
    "reward_weights.double_tap": (0.0, 100.0, False),
    "reward_weights.double_tap_goal": (0.0, 100.0, False),
    "reward_weights.musty_flick": (0.0, 100.0, False),
    "reward_weights.mechanical_goal": (0.0, 100.0, False),
    "reward_weights.air_time": (0.0, 100.0, False),
    "reward_weights.zero_sum": (0.0, 1.0, True),
    "reward_weights.team_spirit": (0.0, 1.0, False),
    "reward_weights.opponent_scale": (0.0, 2.0, False),
    # penalty_weights (subtracted from reward; stored as positive magnitudes)
    "penalty_weights.spin_without_touch": (0.0, 100.0, False),
    # ppo
    "ppo.lr": (1e-6, 1e-2, False),
    "ppo.policy_lr": (1e-6, 1e-2, False),
    "ppo.critic_lr": (1e-6, 1e-2, False),
    "ppo.shared_head_lr": (1e-6, 1e-2, False),
    "ppo.ent_coef": (0.0, 0.2, False),
    "ppo.gamma": (0.80, 0.9999, False),
    "ppo.gae_lambda": (0.50, 1.0, False),
    "ppo.clip_range": (0.05, 0.5, False),
    "ppo.epochs": (1.0, 16.0, True),
    "ppo.minibatch_size": (64.0, 262144.0, True),
    "ppo.vf_coef": (0.0, 10.0, False),
    "ppo.max_grad_norm": (0.05, 20.0, False),
    # self_play
    "self_play.chance": (0.0, 1.0, False),
    "self_play.pool_fraction": (0.0, 1.0, False),
    "self_play.snapshot_interval": (1000.0, 100000000.0, True),
    "self_play.timeout_seconds": (2.0, 600.0, False),
    "self_play.no_touch_timeout": (0.0, 120.0, False),
}

ZERO_ACTIVATION_STEP: dict[str, float] = {
    "ppo.ent_coef": 0.01,
    "self_play.chance": 0.05,
    "self_play.pool_fraction": 0.05,
    "self_play.no_touch_timeout": 5.0,
    "reward_weights.team_spirit": 0.1,
    "reward_weights.flip_reset": 0.05,
    "reward_weights.double_tap": 0.05,
    "reward_weights.double_tap_goal": 0.1,
    "reward_weights.musty_flick": 0.05,
    "reward_weights.mechanical_goal": 0.1,
    "reward_weights.air_time": 0.05,
    "penalty_weights.spin_without_touch": 0.05,
}

FREESTYLE_METRIC_KEYS: tuple[str, ...] = (
    "air_dribble_events",
    "flip_reset_events",
    "double_tap_events",
    "double_tap_goals",
    "musty_flick_events",
    "mechanical_goals",
    "mechanical_goal_pct",
    "air_time_pct",
    "spin_without_touch_pct",
)

REWARD_TERM_METRIC_KEYS: tuple[str, ...] = (
    "reward_flip_reset",
    "reward_double_tap",
    "reward_double_tap_goal",
    "reward_musty_flick",
    "reward_mechanical_goal",
    "reward_air_time",
)

PENALTY_METRIC_KEYS: tuple[str, ...] = ("penalty_spin_without_touch",)

POOL_METRIC_KEYS: tuple[str, ...] = (
    "pool_entries",
    "pool_elo",
    "pool_win_rate",
    "pool_selected_id",
)

GUARD_METRIC_KEYS: tuple[str, ...] = (
    "guard_winrate",
    "guard_air_dribble_per_min",
    "guard_flip_reset_per_min",
    "guard_double_tap_per_min",
    "guard_musty_per_min",
    "guard_mechanical_goal_pct",
    "guard_freestyle_score",
)


def default_dynamic_config() -> dict[str, Any]:
    return {
        "version": 1,
        "mutator_weights": {
            "kickoff": 1.0,
            "fuzzed_kickoff": 0.0,
            "random": 0.0,
            "shot_striker": 0.0,
            "save_defense": 0.0,
            "aerial": 0.0,
            "air_dribble": 0.0,
            "double_tap": 0.0,
            "wall_play": 0.0,
            "replay": 0.0,
            "wall_air_dribble": 0.0,
            "backboard_double_tap": 0.0,
            "hood_flick_musty": 0.0,
        },
        "replay_bucket_weights": {
            "ground": 0.2,
            "aerial": 0.25,
            "wall": 0.2,
            "save": 0.2,
            "pre_goal": 0.15,
        },
        "reward_weights": {
            "goal": 10.0,
            "concede_scale": -1.0,
            "touch": 1.0,
            "shot": 0.0,
            "save": 0.0,
            "assist": 0.0,
            "velocity_ball_to_goal": 0.5,
            "velocity_player_to_ball": 0.1,
            "align_ball_goal": 0.0,
            "air_touch": 0.0,
            "air_dribble": 0.0,
            "ball_speed": 0.0,
            "boost_pickup": 0.0,
            "save_boost": 0.0,
            "demo": 0.0,
            "demoed_scale": 0.0,
            "flip_reset": 0.0,
            "double_tap": 0.0,
            "double_tap_goal": 0.0,
            "musty_flick": 0.0,
            "mechanical_goal": 0.0,
            "air_time": 0.0,
            "zero_sum": False,
            "team_spirit": 0.0,
            "opponent_scale": 1.0,
        },
        "penalty_weights": {
            "spin_without_touch": 0.0,
        },
        "ppo": {
            "lr": 3e-4,
            "policy_lr": 3e-4,
            "critic_lr": 3e-4,
            "shared_head_lr": 3e-4,
            "ent_coef": 0.01,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "epochs": 3,
            "minibatch_size": 16384,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
        },
        "self_play": {
            "chance": 0.25,
            "pool_fraction": 0.0,
            "pool_sampling": "uniform",
            "snapshot_interval": 500000,
            "timeout_seconds": 300.0,
            "no_touch_timeout": 0.0,
        },
    }


def default_rollback_state() -> dict[str, Any]:
    return {
        "best_elo": None,
        "best_update": None,
        "last_seen_update": None,
        "last_edit_update": None,
        "last_rollback_update": None,
        "pre_edit_elo": None,
        "pre_edit_guard_winrate": None,
        "pre_edit_guard_freestyle_score": None,
        "pre_edit_guard_metrics": {},
        "prev_config": None,
        "pending_evaluation": False,
        "next_request_id": 1,
        "rollback_count": 0,
    }


@dataclass
class SupervisorConfig:
    metrics_path: Path = Path("metrics.jsonl")
    config_path: Path = Path("config.json")
    log_path: Path = Path("decision_log.md")
    save_dir: Path = Path(".")
    rollback_state_path: Path | None = None
    mode: str = "rule"  # dry-run | rule | llm
    cooldown_updates: int = 10
    rollback_elo_drop: float = 15.0
    rollback_guard_drop: float = 0.15
    max_deltas_per_window: int = 2
    max_rel_step: float = 0.25
    poll_seconds: float = 15.0
    api_base: str | None = None
    api_key: str | None = None
    model: str | None = None
    opencode_cmd: str | None = None
    reward_hack_guard: bool = False
    reward_hack_spin_pct: float = 25.0
    reward_hack_spin_rise: float = 5.0
    reward_hack_airtime_dominance: float = 0.8

    def resolved_rollback_state_path(self) -> Path:
        if self.rollback_state_path is not None:
            return self.rollback_state_path
        return self.save_dir / "rollback_state.json"

    def rollback_request_path(self) -> Path:
        return self.save_dir / "rollback_request.json"


@dataclass
class SupervisorDecision:
    action: str  # noop | cooldown | edit | rollback
    dry_run: bool
    latest_update: int | None
    latest_elo: float | None
    best_elo: float | None
    applied_deltas: dict[str, Any] = field(default_factory=dict)
    rejected_deltas: dict[str, str] = field(default_factory=dict)
    rolled_back: bool = False
    rollback_reason: str = ""
    reason: str = ""
    resulting_config: dict[str, Any] | None = None
    guard_metrics: dict[str, Any] = field(default_factory=dict)
    guard_baseline: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "dry_run": self.dry_run,
            "latest_update": self.latest_update,
            "latest_elo": self.latest_elo,
            "best_elo": self.best_elo,
            "applied_deltas": self.applied_deltas,
            "rejected_deltas": self.rejected_deltas,
            "rolled_back": self.rolled_back,
            "rollback_reason": self.rollback_reason,
            "reason": self.reason,
            "guard_metrics": self.guard_metrics,
            "guard_baseline": self.guard_baseline,
        }


def atomic_write_text(path: str | os.PathLike[str], content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)


def atomic_write_json(path: str | os.PathLike[str], payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    atomic_write_text(path, text)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def get_nested(cfg: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def set_nested(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def clamp_param_value(dotted_key: str, value: Any) -> float | int | bool:
    if dotted_key not in PARAM_BOUNDS:
        raise KeyError(f"Unknown parameter path: {dotted_key}")
    lo, hi, is_int = PARAM_BOUNDS[dotted_key]
    if dotted_key == "reward_weights.zero_sum":
        if isinstance(value, bool):
            return value
        if _is_finite_number(value):
            return bool(float(value) != 0.0)
        raise ValueError(f"Invalid boolean/numeric value for {dotted_key}: {value!r}")

    if _is_finite_number(value):
        num = float(value)
    else:
        raise ValueError(f"Non-finite or non-numeric value for {dotted_key}: {value!r}")

    clamped = min(max(num, lo), hi)
    if is_int:
        return int(round(clamped))
    return float(clamped)


def clamp_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge with defaults and strictly clamp every DynamicConfig parameter to schema bounds."""
    out = default_dynamic_config()
    for structural_key in (
        "mode",
        "num_envs",
        "rollout_steps",
        "hidden_dim",
        "num_layers",
        "layer_norm",
        "network",
        "structural",
    ):
        if structural_key in cfg:
            out[structural_key] = copy.deepcopy(cfg[structural_key])

    if isinstance(cfg.get("version"), int) and not isinstance(cfg.get("version"), bool):
        out["version"] = max(1, int(cfg["version"]))

    for dotted_key in PARAM_BOUNDS:
        val = get_nested(cfg, dotted_key)
        if val is not None:
            try:
                set_nested(out, dotted_key, clamp_param_value(dotted_key, val))
            except (ValueError, TypeError):
                pass

    # self_play.pool_sampling is a hot-reloadable string enum validated by C++ (not a
    # numeric PARAM_BOUNDS entry); preserve any provided string untouched.
    raw_self_play = cfg.get("self_play")
    if isinstance(raw_self_play, dict):
        raw_sampling = raw_self_play.get("pool_sampling")
        if isinstance(raw_sampling, str):
            out["self_play"]["pool_sampling"] = raw_sampling

    mut = out["mutator_weights"]
    if sum(float(v) for v in mut.values()) <= 0.0:
        mut["kickoff"] = 1.0
    return out


def bound_relative_step(
    dotted_key: str,
    current_val: float | int | bool,
    proposed_val: Any,
    max_rel_step: float = 0.25,
) -> float | int | bool:
    """Bound target value within +-max_rel_step of current_val and clamp to schema bounds."""
    if dotted_key not in PARAM_BOUNDS:
        raise KeyError(f"Unknown parameter path: {dotted_key}")
    lo, hi, is_int = PARAM_BOUNDS[dotted_key]
    target = clamp_param_value(dotted_key, proposed_val)
    if dotted_key == "reward_weights.zero_sum":
        return bool(target)

    cur = float(current_val)
    tgt = float(target)

    if abs(cur) <= 1e-12:
        if abs(tgt) <= 1e-12:
            bounded = 0.0
        else:
            max_init = ZERO_ACTIVATION_STEP.get(dotted_key, 0.05)
            bounded = math.copysign(min(abs(tgt), max_init), tgt)
    else:
        lo_rel = cur * (1.0 - max_rel_step) if cur > 0.0 else cur * (1.0 + max_rel_step)
        hi_rel = cur * (1.0 + max_rel_step) if cur > 0.0 else cur * (1.0 - max_rel_step)
        bounded = min(max(tgt, lo_rel), hi_rel)

    bounded = min(max(bounded, lo), hi)
    if is_int:
        return int(round(bounded))
    return float(bounded)


def apply_guardrails(
    current_config: dict[str, Any],
    proposed_deltas: dict[str, Any],
    latest_update: int | None = None,
    last_edit_update: int | None = None,
    cooldown_updates: int = 10,
    max_deltas: int = 2,
    max_rel_step: float = 0.25,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], bool]:
    """Enforce cooldown, max-delta cap, +-25% step bound, and schema clamping.

    Returns (new_config, applied_deltas, rejected_deltas, cooldown_blocked).
    """
    base_cfg = clamp_config(current_config)
    applied: dict[str, Any] = {}
    rejected: dict[str, str] = {}

    if (
        cooldown_updates > 0
        and last_edit_update is not None
        and latest_update is not None
        and (latest_update - last_edit_update) < cooldown_updates
    ):
        remaining = cooldown_updates - (latest_update - last_edit_update)
        for k in proposed_deltas:
            rejected[k] = f"cooldown_active ({remaining} updates remaining)"
        return base_cfg, applied, rejected, True

    new_cfg = copy.deepcopy(base_cfg)
    for key, raw_val in proposed_deltas.items():
        if key not in PARAM_BOUNDS:
            rejected[key] = "unknown_parameter"
            continue
        if isinstance(raw_val, bool) and key != "reward_weights.zero_sum":
            rejected[key] = "invalid_boolean"
            continue
        if not _is_finite_number(raw_val) and not (
            isinstance(raw_val, bool) and key == "reward_weights.zero_sum"
        ):
            rejected[key] = "non_finite_or_invalid"
            continue
        if len(applied) >= max_deltas:
            rejected[key] = f"max_deltas_exceeded (limit={max_deltas})"
            continue

        cur_val = get_nested(new_cfg, key)
        bounded_val = bound_relative_step(key, cur_val, raw_val, max_rel_step=max_rel_step)
        if bounded_val == cur_val:
            rejected[key] = "no_change_after_clamp"
            continue

        set_nested(new_cfg, key, bounded_val)
        applied[key] = bounded_val

    if applied:
        new_cfg = clamp_config(new_cfg)
        new_cfg["version"] = int(base_cfg.get("version", 1)) + 1

    return new_cfg, applied, rejected, False


def load_metrics(metrics_path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read metrics.jsonl, tolerating blank or incomplete trailing lines."""
    path = Path(metrics_path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "update" in obj:
                rows.append(obj)
    rows.sort(key=lambda r: int(r.get("update", 0)))
    return rows


def _guard_episodes_valid(row: dict[str, Any]) -> bool:
    """If guard_episodes is present it must be finite and > 0 (non-empty evaluation)."""
    if "guard_episodes" not in row:
        return True
    raw = row.get("guard_episodes")
    if raw is None:
        return False
    if not _is_finite_number(raw):
        return False
    return float(raw) > 0.0


def _guard_snapshot_from_row(row: dict[str, Any]) -> dict[str, float]:
    """Extract finite guard metrics from one metrics row; {} if invalid/absent."""
    if not _guard_episodes_valid(row):
        return {}
    snap: dict[str, float] = {}
    for key in GUARD_METRIC_KEYS:
        val = row.get(key)
        if _is_finite_number(val):
            snap[key] = float(val)
    if "guard_winrate" not in snap and "guard_freestyle_score" not in snap:
        return {}
    if "guard_episodes" in row and _is_finite_number(row.get("guard_episodes")):
        snap["guard_episodes"] = float(row["guard_episodes"])
    return snap


def find_latest_guard_snapshot(metrics_rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Return the latest valid (finite, non-empty) guard metric snapshot, or {}."""
    for row in reversed(list(metrics_rows)):
        snap = _guard_snapshot_from_row(row)
        if snap:
            return snap
    return {}


def _check_standard_rollback(
    metrics_rows: Sequence[dict[str, Any]],
    state: dict[str, Any],
    rollback_elo_drop: float = 15.0,
    rollback_guard_drop: float = 0.15,
) -> tuple[bool, str, float | None, int | None]:
    """Evaluate the standard rollback triggers.

    Triggers (in order): nan_count > 0, ELO drop >= rollback_elo_drop, or (only while
    pending_evaluation with a valid pre-edit guard baseline > 0) a relative drop
    > rollback_guard_drop in guard_winrate and/or guard_freestyle_score on a valid
    guard-eval metrics row after the last edit/rollback update. Guard rows with
    guard_episodes <= 0 or non-finite values are ignored.

    Returns (should_rollback, reason, observed_best_elo, observed_best_update).
    """
    best_elo = state.get("best_elo")
    best_update = state.get("best_update")
    last_rollback_update = state.get("last_rollback_update")
    last_seen_update = state.get("last_seen_update")
    pre_edit_elo = state.get("pre_edit_elo")

    if not metrics_rows:
        return False, "", best_elo, best_update

    # Scan new rows for nan_count > 0 and track best ELO seen across history
    nan_rows: list[int] = []
    for row in metrics_rows:
        upd = int(row.get("update", 0))
        elo_raw = row.get("elo")
        if _is_finite_number(elo_raw):
            elo_val = float(elo_raw)
            if best_elo is None or elo_val > float(best_elo):
                best_elo = elo_val
                best_update = upd

        is_unprocessed = (
            last_rollback_update is None or upd > int(last_rollback_update)
        ) and (last_seen_update is None or upd >= int(last_seen_update))
        nan_cnt = row.get("nan_count", 0)
        if is_unprocessed and _is_finite_number(nan_cnt) and int(nan_cnt) > 0:
            nan_rows.append(upd)

    latest = metrics_rows[-1]
    latest_upd = int(latest.get("update", 0))

    if last_rollback_update is not None and latest_upd <= int(last_rollback_update):
        return False, "", best_elo, best_update

    if nan_rows:
        return (
            True,
            f"nan_count > 0 detected at update(s) {nan_rows}",
            best_elo,
            best_update,
        )

    latest_elo_raw = latest.get("elo")
    if _is_finite_number(latest_elo_raw):
        latest_elo = float(latest_elo_raw)
        candidates: list[tuple[str, float]] = []
        if best_elo is not None:
            candidates.append(("best_elo", float(best_elo)))
        if pre_edit_elo is not None and state.get("pending_evaluation", False):
            candidates.append(("pre_edit_elo", float(pre_edit_elo)))
        for label, ref_elo in candidates:
            drop = ref_elo - latest_elo
            if drop >= rollback_elo_drop:
                return (
                    True,
                    f"elo dropped by {drop:.2f} (latest={latest_elo:.2f} vs {label}={ref_elo:.2f}, threshold={rollback_elo_drop:.2f})",
                    best_elo,
                    best_update,
                )

    # Guard evaluation rollback: only while an edit is pending evaluation with a valid
    # baseline captured at the last edit, and only from a valid guard-eval row after it.
    if state.get("pending_evaluation", False):
        last_edit_update = state.get("last_edit_update")
        last_rb_update = state.get("last_rollback_update")
        cutoff: int | None = None
        for cand in (last_edit_update, last_rb_update):
            if cand is not None:
                cutoff = int(cand) if cutoff is None else max(cutoff, int(cand))

        ordered_rows = sorted(metrics_rows, key=lambda r: int(r.get("update", 0)))
        latest_guard_row: dict[str, Any] | None = None
        for row in ordered_rows:
            upd = int(row.get("update", 0))
            if cutoff is not None and upd <= cutoff:
                continue
            has_guard_key = any(k in row for k in GUARD_METRIC_KEYS) or (
                "guard_episodes" in row
            )
            if has_guard_key:
                latest_guard_row = row

        if latest_guard_row is not None and _guard_episodes_valid(latest_guard_row):
            latest_guard = _guard_snapshot_from_row(latest_guard_row)
            baseline_metrics = state.get("pre_edit_guard_metrics")
            if not isinstance(baseline_metrics, dict):
                baseline_metrics = {}
            base_win = state.get("pre_edit_guard_winrate")
            if base_win is None:
                base_win = baseline_metrics.get("guard_winrate")
            base_score = state.get("pre_edit_guard_freestyle_score")
            if base_score is None:
                base_score = baseline_metrics.get("guard_freestyle_score")

            guard_reasons: list[str] = []
            if (
                "guard_winrate" in latest_guard
                and _is_finite_number(base_win)
                and float(base_win) > 0.0
            ):
                latest_val = latest_guard["guard_winrate"]
                rel_drop = (float(base_win) - latest_val) / float(base_win)
                if rel_drop > rollback_guard_drop:
                    guard_reasons.append(
                        f"guard_winrate dropped by {rel_drop * 100.0:.1f}% "
                        f"(latest={latest_val:.4f} vs pre_edit_guard_winrate={float(base_win):.4f}, "
                        f"threshold={rollback_guard_drop * 100.0:.1f}%)"
                    )
            if (
                "guard_freestyle_score" in latest_guard
                and _is_finite_number(base_score)
                and float(base_score) > 0.0
            ):
                latest_val = latest_guard["guard_freestyle_score"]
                rel_drop = (float(base_score) - latest_val) / float(base_score)
                if rel_drop > rollback_guard_drop:
                    guard_reasons.append(
                        f"guard_freestyle_score dropped by {rel_drop * 100.0:.1f}% "
                        f"(latest={latest_val:.4f} vs pre_edit_guard_freestyle_score={float(base_score):.4f}, "
                        f"threshold={rollback_guard_drop * 100.0:.1f}%)"
                    )
            if guard_reasons:
                return True, "; ".join(guard_reasons), best_elo, best_update

    return False, "", best_elo, best_update


def _metric_float_or_zero(row: dict[str, Any], key: str) -> float:
    """Return a finite metric value, or 0.0 when missing/non-finite/boolean."""
    raw = row.get(key)
    if _is_finite_number(raw):
        return float(raw)
    return 0.0


def evaluate_reward_hacking(
    metrics_rows: Sequence[dict[str, Any]],
    spin_pct_threshold: float = 25.0,
    spin_rise_threshold: float = 5.0,
    airtime_dominance: float = 0.8,
) -> list[str]:
    """Evaluate the optional anti-reward-hacking rollback rules.

    Returns a list of reason strings (empty when no rule fires):
    - ``reward_hacking_spin_without_touch``: latest row's finite
      ``spin_without_touch_pct`` >= ``spin_pct_threshold`` and rose by at least
      ``spin_rise_threshold`` percentage points vs the earliest finite baseline row,
      while neither ``air_dribble_events`` nor ``touches_per_min`` increased
      (missing baseline values count as 0).
    - ``reward_hacking_air_time_dominance``: latest row's ``reward_air_time`` share of
      total ``reward_*`` term magnitudes (``REWARD_TERM_METRIC_KEYS``, non-finite or
      missing treated as 0) is > 0, >= ``airtime_dominance``, and
      ``flip_reset_events + double_tap_events + musty_flick_events +
      air_dribble_events == 0``.
    """
    reasons: list[str] = []
    if not metrics_rows:
        return reasons

    latest = metrics_rows[-1]

    # 1. Spin-without-touch reward hacking.
    latest_spin_raw = latest.get("spin_without_touch_pct")
    if _is_finite_number(latest_spin_raw):
        latest_spin = float(latest_spin_raw)
        baseline_row: dict[str, Any] | None = None
        baseline_spin: float | None = None
        for row in metrics_rows:
            raw = row.get("spin_without_touch_pct")
            if _is_finite_number(raw):
                baseline_row = row
                baseline_spin = float(raw)
                break
        if baseline_row is not None and baseline_spin is not None:
            rise = latest_spin - baseline_spin
            if latest_spin >= spin_pct_threshold and rise >= spin_rise_threshold:
                base_air = _metric_float_or_zero(baseline_row, "air_dribble_events")
                latest_air = _metric_float_or_zero(latest, "air_dribble_events")
                base_touches = _metric_float_or_zero(baseline_row, "touches_per_min")
                latest_touches = _metric_float_or_zero(latest, "touches_per_min")
                if latest_air <= base_air and latest_touches <= base_touches:
                    reasons.append(
                        f"reward_hacking_spin_without_touch: spin_without_touch_pct="
                        f"{latest_spin:.2f}% >= threshold {spin_pct_threshold:.2f}% and rose "
                        f"{rise:.2f}pp >= {spin_rise_threshold:.2f}pp vs baseline "
                        f"{baseline_spin:.2f}% while air_dribble_events "
                        f"({latest_air:g} vs {base_air:g}) and touches_per_min "
                        f"({latest_touches:g} vs {base_touches:g}) did not increase"
                    )

    # 2. Air-time reward dominance without mechanic events.
    reward_magnitudes = {
        key: abs(_metric_float_or_zero(latest, key)) for key in REWARD_TERM_METRIC_KEYS
    }
    total_reward_magnitude = sum(reward_magnitudes.values())
    if total_reward_magnitude > 0.0:
        air_time_magnitude = reward_magnitudes["reward_air_time"]
        share = air_time_magnitude / total_reward_magnitude
        mechanic_events = sum(
            _metric_float_or_zero(latest, key)
            for key in (
                "flip_reset_events",
                "double_tap_events",
                "musty_flick_events",
                "air_dribble_events",
            )
        )
        if (
            air_time_magnitude > 0.0
            and share >= airtime_dominance
            and mechanic_events == 0.0
        ):
            reasons.append(
                f"reward_hacking_air_time_dominance: reward_air_time share "
                f"{share * 100.0:.1f}% >= {airtime_dominance * 100.0:.1f}% of total "
                f"reward_* magnitude {total_reward_magnitude:.4f} with zero mechanic "
                f"events (flip_reset+double_tap+musty_flick+air_dribble=0)"
            )

    return reasons


def check_rollback(
    metrics_rows: Sequence[dict[str, Any]],
    state: dict[str, Any],
    rollback_elo_drop: float = 15.0,
    rollback_guard_drop: float = 0.15,
    reward_hack_guard: bool = False,
    reward_hack_spin_pct: float = 25.0,
    reward_hack_spin_rise: float = 5.0,
    reward_hack_airtime_dominance: float = 0.8,
) -> tuple[bool, str, float | None, int | None]:
    """Evaluate rollback triggers, optionally including anti-reward-hacking rules.

    With ``reward_hack_guard=False`` (default) this is identical to the standard
    nan_count / ELO / guard-eval rollback behavior. When enabled, any fired
    anti-reward-hacking reasons are appended to the existing rollback reason (or
    returned on their own when no standard trigger fired).

    Returns (should_rollback, reason, observed_best_elo, observed_best_update).
    """
    should_rb, reason, best_elo, best_update = _check_standard_rollback(
        metrics_rows,
        state,
        rollback_elo_drop=rollback_elo_drop,
        rollback_guard_drop=rollback_guard_drop,
    )
    if not reward_hack_guard or not metrics_rows:
        return should_rb, reason, best_elo, best_update

    last_rollback_update = state.get("last_rollback_update")
    latest_upd = int(metrics_rows[-1].get("update", 0))
    if last_rollback_update is not None and latest_upd <= int(last_rollback_update):
        return should_rb, reason, best_elo, best_update

    hack_reasons = evaluate_reward_hacking(
        metrics_rows,
        spin_pct_threshold=reward_hack_spin_pct,
        spin_rise_threshold=reward_hack_spin_rise,
        airtime_dominance=reward_hack_airtime_dominance,
    )
    if not hack_reasons:
        return should_rb, reason, best_elo, best_update

    if should_rb and reason:
        combined = "; ".join([reason, *hack_reasons])
    else:
        combined = "; ".join(hack_reasons)
    return True, combined, best_elo, best_update


def propose_rule_deltas(
    metrics_rows: Sequence[dict[str, Any]],
    current_config: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Deterministic rule-based tuning heuristic (max 2 proposals)."""
    if not metrics_rows:
        return {}, "no metrics available"

    latest = metrics_rows[-1]
    ppo = current_config.get("ppo", {})
    mut = current_config.get("mutator_weights", {})
    rew = current_config.get("reward_weights", {})

    proposals: dict[str, Any] = {}
    reasons: list[str] = []

    approx_kl = latest.get("approx_kl")
    explained_var = latest.get("explained_variance")
    entropy = latest.get("entropy")
    clip_fraction = latest.get("clip_fraction")
    aerial_pct = latest.get("aerial_touch_pct")
    avg_boost = latest.get("avg_boost")

    cur_lr = float(ppo.get("lr", 3e-4))
    if _is_finite_number(approx_kl):
        kl = float(approx_kl)
        if kl > 0.03:
            proposals["ppo.lr"] = cur_lr * 0.80
            reasons.append(f"approx_kl={kl:.4f}>0.03 -> reduce lr")
        elif kl < 0.004 and _is_finite_number(explained_var) and float(explained_var) > 0.3:
            proposals["ppo.lr"] = cur_lr * 1.15
            reasons.append(f"approx_kl={kl:.4f}<0.004 with ev={float(explained_var):.2f} -> increase lr")

    cur_ent = float(ppo.get("ent_coef", 0.01))
    if (_is_finite_number(entropy) and float(entropy) < 0.25) or (
        _is_finite_number(clip_fraction) and float(clip_fraction) > 0.25
    ):
        proposals["ppo.ent_coef"] = max(cur_ent * 1.20, 0.01) if cur_ent > 0 else 0.01
        reasons.append("low entropy or high clip_fraction -> increase ent_coef")

    if len(proposals) < 2 and _is_finite_number(aerial_pct) and float(aerial_pct) < 12.0:
        cur_aer = float(mut.get("aerial", 0.0))
        if cur_aer > 0.0:
            proposals["mutator_weights.aerial"] = cur_aer * 1.20
            reasons.append(f"aerial_touch_pct={float(aerial_pct):.1f}%<12% -> increase aerial mutator")
        elif float(rew.get("air_touch", 0.0)) == 0.0:
            proposals["mutator_weights.aerial"] = 0.05
            reasons.append(f"aerial_touch_pct={float(aerial_pct):.1f}%<12% -> enable aerial mutator")

    if len(proposals) < 2 and _is_finite_number(avg_boost) and float(avg_boost) < 20.0:
        cur_sb = float(rew.get("save_boost", 0.0))
        proposals["reward_weights.save_boost"] = cur_sb * 1.20 if cur_sb > 0.0 else 0.05
        reasons.append(f"avg_boost={float(avg_boost):.1f}<20 -> increase save_boost")

    return proposals, "; ".join(reasons) if reasons else "metrics within nominal bounds"


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("LLM response JSON must be an object")
    return obj


def _build_llm_prompt(
    metrics_rows: Sequence[dict[str, Any]],
    current_config: dict[str, Any],
) -> str:
    tail = list(metrics_rows[-10:])
    base_cols = ["update", "elo", "approx_kl", "entropy", "explained_variance", "nan_count"]
    freestyle_cols = [k for k in FREESTYLE_METRIC_KEYS if any(k in r for r in tail)]
    reward_cols = [
        k
        for k in (*REWARD_TERM_METRIC_KEYS, *PENALTY_METRIC_KEYS)
        if any(k in r for r in tail)
    ]
    pool_cols = [k for k in POOL_METRIC_KEYS if any(k in r for r in tail)]
    guard_cols = [
        k for k in (*GUARD_METRIC_KEYS, "guard_episodes") if any(k in r for r in tail)
    ]
    cols = base_cols + freestyle_cols + reward_cols + pool_cols + guard_cols

    def _fmt_cell(value: Any) -> str:
        if _is_finite_number(value):
            return f"{float(value):.6g}"
        if isinstance(value, str):
            return value.replace("|", "\\|") if value else '""'
        return "n/a"

    table_lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in tail:
        table_lines.append("| " + " | ".join(_fmt_cell(row.get(c)) for c in cols) + " |")
    metrics_table = "\n".join(table_lines)

    allowed_params = "\n".join(
        f"  - {key}: [{lo}, {hi}]" + (" (integer)" if is_int else "")
        for key, (lo, hi, is_int) in PARAM_BOUNDS.items()
    )
    return (
        "You are an autonomous RL training supervisor for GigaLearn-CUDA (Rocket League PPO).\n"
        "Respond ONLY with a valid JSON object matching this schema:\n"
        '{"deltas": {"<section.param>": <number>, ...}, "reason": "<short explanation>"}\n'
        "Full policy/template: docs/SUPERVISOR_PROMPT.md.\n\n"
        "Rules for the JSON patch:\n"
        "- Only keys listed below in PARAM_BOUNDS may be edited; they are JSON dynamic-config values.\n"
        "- Propose at most 2 parameter deltas per window; each relative change must be within "
        "+-25% of the current value; respect the cooldown between edits.\n"
        "- Prohibited: never edit CUDA/C++ source, observation builder, action space, network "
        "structure/topology, structural fields (mode/num_envs/rollout_steps/hidden_dim/num_layers/"
        "layer_norm/activation/residual), or reward code. Only a JSON config patch inside "
        "PARAM_BOUNDS is allowed; unknown or structural keys are rejected as unknown_parameter.\n"
        "- New Phase 5C parameters: reward_weights.flip_reset, reward_weights.double_tap, "
        "reward_weights.double_tap_goal, reward_weights.musty_flick, reward_weights.mechanical_goal, "
        "reward_weights.air_time, penalty_weights.spin_without_touch, and self_play.pool_fraction "
        "(penalty is subtracted from reward; self_play.pool_sampling is a string enum validated "
        "by C++, read-only here).\n"
        "- Anti-reward-hacking guidance: do not raise reward_weights.air_time (or other aerial "
        "weights) while spin_without_touch_pct rises without mechanic/touch gains; prefer "
        "event-based mechanic weights (flip_reset, double_tap, double_tap_goal, musty_flick, "
        "mechanical_goal) and penalty_weights.spin_without_touch; keep goal/touch as the "
        "competitive base.\n"
        "- Fallback/no-op: if metrics look healthy, uncertain, or no safe bounded change applies, "
        'return empty deltas {"deltas": {}, "reason": "..."} (no-op).\n\n'
        "Allowed parameters (bounds):\n"
        f"{allowed_params}\n\n"
        "Tracked freestyle metrics:\n"
        f"  {', '.join(FREESTYLE_METRIC_KEYS)}\n"
        "Tracked reward/penalty term telemetry (per agent-step raw weighted magnitude):\n"
        f"  {', '.join(REWARD_TERM_METRIC_KEYS)}, {', '.join(PENALTY_METRIC_KEYS)}\n"
        "Tracked pool metrics (emitted only when pool entries > 0):\n"
        f"  {', '.join(POOL_METRIC_KEYS)}\n"
        "Tracked guard-eval metrics (fixed-seed eval vs frozen anchor):\n"
        f"  {', '.join(GUARD_METRIC_KEYS)}, guard_episodes\n"
        "Guard rollback rule: while pending evaluation after an edit, a relative drop > 15% "
        "(configurable) in guard_winrate or guard_freestyle_score triggers auto-rollback; "
        "missing/invalid/zero-episode guard rows are ignored.\n"
        "Anti-reward-hacking rollback rules (optional, --reward-hack-guard; disabled by default):\n"
        "  - reward_hacking_spin_without_touch: rollback if latest spin_without_touch_pct >= "
        "--reward-hack-spin-pct (default 25.0) and rose >= --reward-hack-spin-rise "
        "(default 5.0 percentage points) vs the earliest finite baseline row while neither "
        "air_dribble_events nor touches_per_min increased.\n"
        "  - reward_hacking_air_time_dominance: rollback if reward_air_time share of total "
        "reward_* term magnitudes >= --reward-hack-airtime-dominance (default 0.8) and "
        "flip_reset_events + double_tap_events + musty_flick_events + air_dribble_events == 0 "
        "(with total reward_* > 0).\n\n"
        f"Current config:\n{json.dumps(current_config, indent=2)}\n\n"
        f"Recent metrics table:\n{metrics_table}\n\n"
        f"Recent metrics JSON:\n{json.dumps(tail, indent=2)}\n"
    )


def propose_llm_deltas(
    metrics_rows: Sequence[dict[str, Any]],
    current_config: dict[str, Any],
    sup_cfg: SupervisorConfig,
) -> tuple[dict[str, Any], str]:
    """Query OpenCode CLI or OpenAI-compatible HTTP API, falling back safely on error."""
    if not metrics_rows:
        return {}, "no metrics available"

    prompt = _build_llm_prompt(metrics_rows, current_config)

    if sup_cfg.opencode_cmd:
        try:
            cmd = shlex.split(sup_cfg.opencode_cmd)
            proc = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0:
                return {}, f"opencode command failed (rc={proc.returncode}): {proc.stderr.strip()}"
            parsed = _extract_json_object(proc.stdout)
            deltas = parsed.get("deltas", {})
            reason = str(parsed.get("reason", "opencode proposal"))
            if not isinstance(deltas, dict):
                return {}, "opencode response 'deltas' was not an object"
            return deltas, reason
        except Exception as exc:
            return {}, f"opencode error: {exc}"

    api_base = sup_cfg.api_base or os.environ.get("OPENAI_API_BASE")
    api_key = sup_cfg.api_key or os.environ.get("OPENAI_API_KEY", "")
    model = sup_cfg.model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    if not api_base:
        return {}, "llm mode requested without --api-base or --opencode-cmd; no-op"

    url = api_base.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
        resp_obj = json.loads(raw)
        content = resp_obj["choices"][0]["message"]["content"]
        parsed = _extract_json_object(content)
        deltas = parsed.get("deltas", {})
        reason = str(parsed.get("reason", "llm proposal"))
        if not isinstance(deltas, dict):
            return {}, "llm response 'deltas' was not an object"
        return deltas, reason
    except (urllib.error.URLError, KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
        return {}, f"llm API error: {exc}"


def _append_log(log_path: Path, decision: SupervisorDecision) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prefix = "[DRY-RUN] " if decision.dry_run else ""
    lines = [
        f"## {ts} {prefix}action={decision.action} update={decision.latest_update}",
        f"- **ELO:** latest={decision.latest_elo} best={decision.best_elo}",
    ]
    if decision.rolled_back:
        lines.append(f"- **Rollback Reason:** {decision.rollback_reason}")
    if decision.reason:
        lines.append(f"- **Reason:** {decision.reason}")
    if decision.applied_deltas:
        lines.append(f"- **Applied Deltas:** `{json.dumps(decision.applied_deltas)}`")
    if decision.rejected_deltas:
        lines.append(f"- **Rejected Deltas:** `{json.dumps(decision.rejected_deltas)}`")
    if decision.guard_metrics:
        lines.append(f"- **Guard Metrics:** `{json.dumps(decision.guard_metrics)}`")
    if decision.guard_baseline:
        lines.append(f"- **Guard Baseline:** `{json.dumps(decision.guard_baseline)}`")
    lines.append("")
    with open(log_path, "a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


class Supervisor:
    def __init__(self, cfg: SupervisorConfig) -> None:
        self.cfg = cfg

    def load_config(self) -> dict[str, Any]:
        if not self.cfg.config_path.exists():
            return default_dynamic_config()
        raw = json.loads(self.cfg.config_path.read_text(encoding="utf-8"))
        return clamp_config(raw)

    def load_state(self) -> dict[str, Any]:
        state_path = self.cfg.resolved_rollback_state_path()
        state = default_rollback_state()
        if state_path.exists():
            try:
                loaded = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state.update(loaded)
            except json.JSONDecodeError:
                pass
        return state

    def step_once(self) -> SupervisorDecision:
        dry_run = self.cfg.mode == "dry-run"
        metrics_rows = load_metrics(self.cfg.metrics_path)
        current_config = self.load_config()
        state = self.load_state()

        if not metrics_rows:
            dec = SupervisorDecision(
                action="noop",
                dry_run=dry_run,
                latest_update=None,
                latest_elo=None,
                best_elo=state.get("best_elo"),
                reason="metrics.jsonl missing or empty",
                resulting_config=current_config,
            )
            _append_log(self.cfg.log_path, dec)
            return dec

        latest = metrics_rows[-1]
        latest_update = int(latest.get("update", 0))
        latest_elo = float(latest["elo"]) if _is_finite_number(latest.get("elo")) else None
        latest_guard_metrics = find_latest_guard_snapshot(metrics_rows)
        pre_edit_guard_baseline = {
            "guard_winrate": state.get("pre_edit_guard_winrate"),
            "guard_freestyle_score": state.get("pre_edit_guard_freestyle_score"),
        }

        should_rb, rb_reason, best_elo, best_update = check_rollback(
            metrics_rows,
            state,
            rollback_elo_drop=self.cfg.rollback_elo_drop,
            rollback_guard_drop=self.cfg.rollback_guard_drop,
            reward_hack_guard=self.cfg.reward_hack_guard,
            reward_hack_spin_pct=self.cfg.reward_hack_spin_pct,
            reward_hack_spin_rise=self.cfg.reward_hack_spin_rise,
            reward_hack_airtime_dominance=self.cfg.reward_hack_airtime_dominance,
        )
        state["best_elo"] = best_elo
        state["best_update"] = best_update

        if should_rb:
            prev_cfg = state.get("prev_config")
            restored_cfg = (
                clamp_config(prev_cfg) if isinstance(prev_cfg, dict) else copy.deepcopy(current_config)
            )
            req_id = int(state.get("next_request_id", 1))
            if not dry_run:
                if isinstance(prev_cfg, dict):
                    atomic_write_json(self.cfg.config_path, restored_cfg)
                rb_req = {
                    "target": "best",
                    "request_id": req_id,
                    "reason": rb_reason,
                }
                atomic_write_json(self.cfg.rollback_request_path(), rb_req)
                state["pending_evaluation"] = False
                state["prev_config"] = None
                state["pre_edit_elo"] = None
                state["pre_edit_guard_winrate"] = None
                state["pre_edit_guard_freestyle_score"] = None
                state["pre_edit_guard_metrics"] = {}
                state["last_rollback_update"] = latest_update
                state["last_edit_update"] = latest_update
                state["last_seen_update"] = latest_update
                state["next_request_id"] = req_id + 1
                state["rollback_count"] = int(state.get("rollback_count", 0)) + 1
                atomic_write_json(self.cfg.resolved_rollback_state_path(), state)

            dec = SupervisorDecision(
                action="rollback",
                dry_run=dry_run,
                latest_update=latest_update,
                latest_elo=latest_elo,
                best_elo=best_elo,
                rolled_back=True,
                rollback_reason=rb_reason,
                reason=rb_reason,
                resulting_config=restored_cfg,
                guard_metrics=latest_guard_metrics,
                guard_baseline=pre_edit_guard_baseline,
            )
            _append_log(self.cfg.log_path, dec)
            return dec

        if self.cfg.mode == "llm":
            proposed_deltas, reason = propose_llm_deltas(metrics_rows, current_config, self.cfg)
        else:
            proposed_deltas, reason = propose_rule_deltas(metrics_rows, current_config)

        new_cfg, applied, rejected, cooldown_blocked = apply_guardrails(
            current_config,
            proposed_deltas,
            latest_update=latest_update,
            last_edit_update=state.get("last_edit_update"),
            cooldown_updates=self.cfg.cooldown_updates,
            max_deltas=self.cfg.max_deltas_per_window,
            max_rel_step=self.cfg.max_rel_step,
        )

        if cooldown_blocked:
            action = "cooldown"
        elif applied:
            action = "edit"
        else:
            action = "noop"

        guard_snapshot_for_edit = find_latest_guard_snapshot(metrics_rows)
        edit_guard_baseline = {
            "guard_winrate": guard_snapshot_for_edit.get("guard_winrate"),
            "guard_freestyle_score": guard_snapshot_for_edit.get("guard_freestyle_score"),
        }

        if not dry_run:
            if applied:
                state["prev_config"] = copy.deepcopy(current_config)
                state["pre_edit_elo"] = latest_elo
                state["pre_edit_guard_winrate"] = guard_snapshot_for_edit.get("guard_winrate")
                state["pre_edit_guard_freestyle_score"] = guard_snapshot_for_edit.get(
                    "guard_freestyle_score"
                )
                state["pre_edit_guard_metrics"] = guard_snapshot_for_edit
                state["last_edit_update"] = latest_update
                state["pending_evaluation"] = True
                atomic_write_json(self.cfg.config_path, new_cfg)
            state["last_seen_update"] = latest_update
            atomic_write_json(self.cfg.resolved_rollback_state_path(), state)

        dec = SupervisorDecision(
            action=action,
            dry_run=dry_run,
            latest_update=latest_update,
            latest_elo=latest_elo,
            best_elo=best_elo,
            applied_deltas=applied,
            rejected_deltas=rejected,
            reason=reason,
            resulting_config=new_cfg if applied else current_config,
            guard_metrics=latest_guard_metrics,
            guard_baseline=edit_guard_baseline if applied else pre_edit_guard_baseline,
        )
        _append_log(self.cfg.log_path, dec)
        return dec


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GigaLearn-CUDA training supervisor with guardrails & auto-rollback."
    )
    parser.add_argument("--metrics", default="metrics.jsonl", help="Path to metrics.jsonl.")
    parser.add_argument("--config", default="config.json", help="Path to config.json.")
    parser.add_argument("--log", default="decision_log.md", help="Path to decision_log.md.")
    parser.add_argument("--save-dir", default=".", help="Checkpoint save directory.")
    parser.add_argument(
        "--rollback-state",
        default=None,
        help="Path to rollback_state.json (default: <save-dir>/rollback_state.json).",
    )
    parser.add_argument(
        "--mode",
        default="rule",
        choices=("dry-run", "rule", "llm"),
        help="Decision mode: dry-run, rule, or llm (default: rule).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Convenience flag equivalent to --mode dry-run.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single evaluation pass and exit.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=15.0,
        help="Polling interval in seconds when not using --once (default: 15.0).",
    )
    parser.add_argument(
        "--cooldown-updates",
        type=int,
        default=10,
        help="Minimum update interval between config edits (default: 10).",
    )
    parser.add_argument(
        "--rollback-elo-drop",
        type=float,
        default=15.0,
        help="ELO drop threshold from best/pre-edit ELO triggering rollback (default: 15.0).",
    )
    parser.add_argument(
        "--rollback-guard-drop",
        type=float,
        default=0.15,
        help="Relative guard metric drop (> fraction) triggering rollback (default: 0.15 = 15%%).",
    )
    parser.add_argument(
        "--reward-hack-guard",
        action="store_true",
        default=False,
        help="Enable optional anti-reward-hacking rollback rules (default: off).",
    )
    parser.add_argument(
        "--reward-hack-spin-pct",
        type=float,
        default=25.0,
        help="spin_without_touch_pct threshold (%%) for the anti-hack guard (default: 25.0).",
    )
    parser.add_argument(
        "--reward-hack-spin-rise",
        type=float,
        default=5.0,
        help="Minimum spin_without_touch_pct rise (percentage points) vs baseline (default: 5.0).",
    )
    parser.add_argument(
        "--reward-hack-airtime-dominance",
        type=float,
        default=0.8,
        help="Minimum reward_air_time share of total reward_* magnitude (default: 0.8).",
    )
    parser.add_argument("--api-base", default=None, help="OpenAI-compatible API base URL.")
    parser.add_argument("--api-key", default=None, help="API key for LLM endpoint.")
    parser.add_argument("--model", default=None, help="Model name for LLM endpoint.")
    parser.add_argument("--opencode-cmd", default=None, help="OpenCode CLI command for LLM mode.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    mode = "dry-run" if args.dry_run else args.mode

    cfg = SupervisorConfig(
        metrics_path=Path(args.metrics),
        config_path=Path(args.config),
        log_path=Path(args.log),
        save_dir=Path(args.save_dir),
        rollback_state_path=Path(args.rollback_state) if args.rollback_state else None,
        mode=mode,
        cooldown_updates=args.cooldown_updates,
        rollback_elo_drop=args.rollback_elo_drop,
        rollback_guard_drop=args.rollback_guard_drop,
        poll_seconds=args.poll_seconds,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        opencode_cmd=args.opencode_cmd,
        reward_hack_guard=args.reward_hack_guard,
        reward_hack_spin_pct=args.reward_hack_spin_pct,
        reward_hack_spin_rise=args.reward_hack_spin_rise,
        reward_hack_airtime_dominance=args.reward_hack_airtime_dominance,
    )
    sup = Supervisor(cfg)

    while True:
        decision = sup.step_once()
        print(json.dumps(decision.to_dict()))
        if args.once:
            return 0
        time.sleep(max(0.1, float(cfg.poll_seconds)))


if __name__ == "__main__":
    raise SystemExit(main())
