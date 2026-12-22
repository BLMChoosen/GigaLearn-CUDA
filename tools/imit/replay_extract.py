"""Time-aware rrrocket extraction, 15 Hz resampling, episode/phase detection and
offline high-density aerial/mechanical category masks for Phase 5B (RLD1).

This module is intentionally free of any third-party dependency besides NumPy
and reuses the actor/state reconstruction helpers from ``tools/prepare_replays.py``
(team/car ordering, quaternion conversion, boost conversion, state sanitization).

Approximations (replay network frames have no gameplay flags such as
``is_on_ground``, ``has_flipped`` or touch events):

* ``ball_above_crossbar``: ball z >= THRESHOLDS["ball_above_crossbar_z"].
* ``air_car_ball_contact``: any car with car z > THRESHOLDS["car_airborne_z"]
  whose 3D distance to the ball is <= THRESHOLDS["air_car_touch_dist"].
* ``flip_after_aerial``: any car with car z > THRESHOLDS["flip_reset_min_car_z"],
  ball z >= THRESHOLDS["flip_reset_min_ball_z"], 3D distance to ball <=
  THRESHOLDS["air_car_touch_dist"], angular-velocity magnitude >=
  THRESHOLDS["flip_min_ang_vel"] and airborne time <=
  THRESHOLDS["flip_max_air_time"].  Airborne time is derived from the resampled
  states: time since the car last had z <= car_airborne_z within the episode.
* ``air_dribble_window``: a state is an "aerial touch" when the ball z >=
  THRESHOLDS["air_dribble_min_ball_z"] and at least one airborne car (z >
  car_airborne_z) is within air_car_touch_dist of the ball.  Whenever at least
  THRESHOLDS["air_dribble_min_touches"] touches occur within a time span of
  <= THRESHOLDS["air_dribble_max_gap_s"] seconds, all states from the first to
  the last touch of that qualifying window are marked.
* ``backboard_window``: |ball.y| >= THRESHOLDS["backboard_min_abs_y"] and
  ball.z > THRESHOLDS["backboard_min_z"].
* ``wall_air_window``: any car with car.z >= THRESHOLDS["wall_min_z"] on/near a
  wall (|car.x| >= wall_side_x or |car.y| >= wall_back_y) while the ball is
  high (ball.z >= THRESHOLDS["aerial_dense_ball_z"]).
* ``hood_window``: any car whose body up-vector world-z component
  (1 - 2*(qx^2 + qy^2), from quaternion rotates +z) is <=
  THRESHOLDS["hood_max_car_up_z"] and whose 3D distance to the ball is
  <= THRESHOLDS["hood_max_ball_dist"].
* ``aerial_dense``: union of (ball.z >= aerial_dense_ball_z and ball speed >=
  aerial_dense_min_ball_speed), (any car z >= aerial_dense_car_z) and the
  air_car_ball_contact / flip_after_aerial / air_dribble_window masks.

The values of the thresholds are frozen in ``tools/imit/contracts.py``.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

try:  # pragma: no cover - import style depends on caller
    from imit import contracts as C
except ImportError:  # pragma: no cover
    from . import contracts as C  # type: ignore

import prepare_replays as pr  # noqa: E402

TICK_RATE = C.TICK_RATE
BALL_FLOATS = C.BALL_FLOATS
CAR_FLOATS = C.CAR_FLOATS

# Phase / episode detection heuristics (documented in docs/PHASE5B_IMITATION.md).
PAUSE_GAP_S = 1.0
TELEPORT_JUMP_THRESHOLD = 1500.0
KICKOFF_BALL_XY_MAX = 150.0
KICKOFF_BALL_Z_MAX = 200.0
KICKOFF_BALL_SPEED_MAX = 100.0
KICKOFF_CAR_SPEED_MAX = 200.0
KICKOFF_CAR_SPAWN_RADIUS = 400.0
KICKOFF_MAX_DURATION_S = 8.0
GOAL_RESET_BALL_XY_MAX = 200.0
GOAL_RESET_BALL_Z_MAX = 250.0
GOAL_RESET_BALL_SPEED_MAX = 150.0
GOAL_FALLBACK_ABS_Y = 5050.0
GOAL_FALLBACK_ABS_X = 1000.0
GOAL_FALLBACK_Z = 750.0


class ReplayRejected(Exception):
    """Raised when a replay cannot be converted into an RLD1 replay result."""

    def __init__(self, reason: str, message: str = "") -> None:
        self.reason = str(reason)
        self.message = str(message or reason)
        super().__init__(self.message)


@dataclass
class ReplaySeries:
    """Usable per-frame states decoded from an rrrocket network document."""

    times: np.ndarray  # float64 (N,)
    states: np.ndarray  # float32 (N, 9 + 14*C)
    frames: np.ndarray  # int64 (N,) original network frame indices
    all_frame_times: np.ndarray  # float64 (F,) with NaN for invalid/missing times
    goal_events: list[tuple[float, int]] = field(default_factory=list)
    properties: dict[str, Any] = field(default_factory=dict)
    game_type: str = ""
    team_size: int | None = None
    dropped_nonfinite: int = 0
    total_network_frames: int = 0


@dataclass
class ResampledSeries:
    """Uniform-grid resampled states (time_s is float64; grid step dt)."""

    time_s: np.ndarray  # float64 (M,)
    states: np.ndarray  # float32 (M, F), sanitized
    paused_mask: np.ndarray  # bool (M,) large raw frame time gap hold
    teleport_mask: np.ndarray  # bool (M,) reset/teleport hold (no lerp across jump)
    dt: float
    dropped_raw_nonfinite: int = 0


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _parse_team_size(properties: Mapping[str, Any]) -> int | None:
    for key in ("TeamSize", "team_size", "teamSize"):
        if key in properties and properties[key] is not None:
            try:
                return int(properties[key])
            except (TypeError, ValueError):
                return None
    return None


def _expected_team_size(mode: str | None) -> int | None:
    if not mode:
        return None
    key = str(mode).strip().lower()
    if key == "1v1":
        return 1
    if key == "2v2":
        return 2
    if key == "3v3":
        return 3
    if key == "1v0":
        return None  # allow TeamSize 1 or missing for 1v0 synthetic docs
    return None


def check_mode_compat(properties: Mapping[str, Any], mode: str | None) -> int | None:
    team_size = _parse_team_size(properties)
    if mode is None:
        return team_size
    expected = _expected_team_size(mode)
    if expected is not None and team_size is not None and team_size != expected:
        raise ReplayRejected(
            "mode_mismatch",
            f"replay TeamSize={team_size} does not match requested mode {mode!r}",
        )
    if str(mode).strip().lower() == "1v0" and team_size is not None and team_size > 1:
        raise ReplayRejected(
            "mode_mismatch",
            f"replay TeamSize={team_size} does not match requested mode {mode!r}",
        )
    return team_size


def _frame_index_to_time(
    frame_index: int,
    all_frame_times: np.ndarray,
    usable_frames: np.ndarray,
    usable_times: np.ndarray,
) -> float | None:
    if frame_index < 0:
        return None
    if frame_index < all_frame_times.size:
        t = all_frame_times[frame_index]
        if math.isfinite(float(t)):
            return float(t)
    if usable_frames.size == 0:
        return None
    pos = int(np.searchsorted(usable_frames, frame_index, side="left"))
    if pos < usable_frames.size:
        return float(usable_times[pos])
    return float(usable_times[-1])


def _detect_goal_events(
    doc: Mapping[str, Any],
    properties: Mapping[str, Any],
    all_frame_times: np.ndarray,
    usable_frames: np.ndarray,
    usable_times: np.ndarray,
    raw_states: np.ndarray,
) -> list[tuple[float, int]]:
    events: list[tuple[float, int]] = []

    goals = properties.get("Goals")
    if isinstance(goals, list) and goals:
        for goal in goals:
            if not isinstance(goal, Mapping):
                continue
            fi = goal.get("frame")
            try:
                frame_idx = int(fi)
            except (TypeError, ValueError):
                continue
            t = _frame_index_to_time(frame_idx, all_frame_times, usable_frames, usable_times)
            if t is None:
                continue
            team = -1
            try:
                if goal.get("PlayerTeam") is not None:
                    team = int(goal["PlayerTeam"])
            except (TypeError, ValueError):
                team = -1
            events.append((float(t), team))

    if not events:
        tick_marks = doc.get("tick_marks")
        if isinstance(tick_marks, list):
            for mark in tick_marks:
                if not isinstance(mark, Mapping):
                    continue
                desc = str(mark.get("description") or "")
                low = desc.lower()
                if "goal" not in low or "save" in low or "assist" in low:
                    continue
                try:
                    frame_idx = int(mark.get("frame"))
                except (TypeError, ValueError):
                    continue
                t = _frame_index_to_time(
                    frame_idx, all_frame_times, usable_frames, usable_times
                )
                if t is None:
                    continue
                team = -1
                if "team0" in low:
                    team = 0
                elif "team1" in low:
                    team = 1
                events.append((float(t), team))

    if not events and raw_states.size:
        # Fallback: detect crossing into the goal mouths on raw usable frames.
        ball = np.asarray(raw_states[:, 0:3], dtype=np.float64)
        in_goal = (
            (np.abs(ball[:, 1]) >= GOAL_FALLBACK_ABS_Y)
            & (np.abs(ball[:, 0]) <= GOAL_FALLBACK_ABS_X)
            & (ball[:, 2] <= GOAL_FALLBACK_Z)
        )
        prev = False
        for idx in range(ball.shape[0]):
            cur = bool(in_goal[idx])
            if cur and not prev:
                team = 0 if ball[idx, 1] >= 0.0 else 1
                events.append((float(usable_times[idx]), team))
            prev = cur

    if not events:
        return []

    events.sort(key=lambda item: item[0])
    deduped: list[tuple[float, int]] = []
    for event in events:
        if deduped and abs(event[0] - deduped[-1][0]) < 0.05:
            continue
        deduped.append(event)
    return deduped


def rrrocket_extract_series(
    doc: Mapping[str, Any],
    cars_per_env: int,
    *,
    mode: str | None = None,
    require_soccar: bool = True,
) -> ReplaySeries:
    """Decode rrrocket JSON into time-tagged states (same reconstruction as
    ``prepare_replays.rrrocket_extract_states``, preserving frame ``time``).

    Raises :class:`ReplayRejected` with a deterministic reason code for
    unsupported/non-Soccar/mode-mismatch/empty/corrupt documents.
    """
    if not isinstance(doc, Mapping):
        raise ReplayRejected("invalid_doc", "rrrocket JSON root is not an object")
    if cars_per_env < 1:
        raise ValueError(f"cars_per_env must be >= 1, got {cars_per_env}")
    expected_cols = pr.floats_per_state_for_cars(cars_per_env)

    game_type = str(doc.get("game_type") or "")
    if require_soccar and ("Soccar" not in game_type):
        raise ReplayRejected(
            "unsupported_game_type",
            f"unsupported replay game_type {game_type!r}; expected a Soccar replay",
        )

    properties = doc.get("properties")
    if not isinstance(properties, Mapping):
        properties = {}
    team_size = check_mode_compat(properties, mode)

    network = doc.get("network_frames") or {}
    if not isinstance(network, Mapping):
        raise ReplayRejected("empty_replay", "network_frames is not an object")
    frames = network.get("frames") or []
    if not isinstance(frames, list) or not frames:
        raise ReplayRejected("empty_replay", "rrrocket JSON has no network_frames.frames")

    objects = doc.get("objects") or []
    if not isinstance(objects, list):
        objects = []

    def object_name(actor: Mapping[str, Any]) -> str:
        oid = actor.get("object_id")
        if isinstance(oid, int) and 0 <= oid < len(objects):
            return str(objects[oid])
        return ""

    num_teams = 2 if cars_per_env > 1 else 1
    cars_per_team = max(1, cars_per_env // num_teams)

    def empty_rb() -> dict[str, Any]:
        return {
            "pos": [0.0, 0.0, 0.0],
            "vel": [0.0, 0.0, 0.0],
            "ang": [0.0, 0.0, 0.0],
            "rot": [1.0, 0.0, 0.0, 0.0],
        }

    rb_by_actor: dict[int, dict[str, Any]] = {}
    team_by_actor: dict[int, int] = {}
    boost_by_actor: dict[int, float] = {}
    car_ids: set[int] = set()
    car_spawn_seq: dict[int, int] = {}
    active_ball: int | None = None
    spawn_seq = 0

    def apply_vec(dst: list[float], src: Any) -> None:
        if not isinstance(src, Mapping):
            return
        for i, key in enumerate(("x", "y", "z")):
            val = src.get(key)
            if val is not None:
                try:
                    dst[i] = float(val)
                except (TypeError, ValueError):
                    pass

    def apply_rigid_body(actor_id: int, body: Any) -> None:
        if not isinstance(body, Mapping):
            return
        cur = rb_by_actor.setdefault(actor_id, empty_rb())
        apply_vec(cur["pos"], body.get("location"))
        apply_vec(cur["vel"], body.get("linear_velocity"))
        apply_vec(cur["ang"], body.get("angular_velocity"))
        if body.get("rotation") is not None:
            cur["rot"] = list(pr._rrrocket_rotation_to_wxyz(body.get("rotation")))

    def apply_initial_trajectory(actor_id: int, initial: Any) -> None:
        if not isinstance(initial, Mapping):
            return
        cur = rb_by_actor.setdefault(actor_id, empty_rb())
        apply_vec(cur["pos"], initial.get("location"))
        if initial.get("rotation") is not None:
            cur["rot"] = list(pr._rrrocket_rotation_to_wxyz(initial.get("rotation")))

    def apply_attribute(actor_id: int, attr: Any) -> None:
        if not isinstance(attr, Mapping):
            return
        body = attr.get("RigidBody")
        if body is None:
            body = attr.get("TAGame.RBActor_TA:ReplicatedRBState")
        if body is not None:
            apply_rigid_body(actor_id, body)
        tp = attr.get("TeamPaint")
        if isinstance(tp, Mapping) and tp.get("team") is not None:
            try:
                team_by_actor[actor_id] = int(tp["team"])
            except (TypeError, ValueError):
                pass
        byte_val = attr.get("Byte")
        if actor_id in car_ids and byte_val is not None:
            try:
                boost_by_actor[actor_id] = float(
                    np.clip(float(byte_val) * (100.0 / 255.0), 0.0, 100.0)
                )
            except (TypeError, ValueError):
                pass

    all_frame_times = np.full(len(frames), np.nan, dtype=np.float64)
    row_times: list[float] = []
    row_frames: list[int] = []
    row_states: list[np.ndarray] = []
    dropped_nonfinite = 0

    for frame_idx, frame in enumerate(frames):
        if not isinstance(frame, Mapping):
            continue
        frame_time = _safe_float(frame.get("time"))
        if frame_time is not None:
            all_frame_times[frame_idx] = frame_time

        for actor in frame.get("new_actors") or []:
            if not isinstance(actor, Mapping):
                continue
            aid = actor.get("actor_id")
            if not isinstance(aid, int):
                continue
            obj = object_name(actor)
            if "Ball_Default" in obj:
                active_ball = aid
                spawn_seq += 1
                apply_initial_trajectory(aid, actor.get("initial_trajectory"))
            elif "Car_Default" in obj:
                if aid not in car_ids:
                    spawn_seq += 1
                    car_spawn_seq[aid] = spawn_seq
                car_ids.add(aid)
                boost_by_actor.setdefault(aid, 33.0)
                apply_initial_trajectory(aid, actor.get("initial_trajectory"))
            apply_attribute(aid, actor.get("attribute"))

        for actor in frame.get("updated_actors") or []:
            if not isinstance(actor, Mapping):
                continue
            aid = actor.get("actor_id")
            if isinstance(aid, int):
                apply_attribute(aid, actor.get("attribute"))

        if frame_time is None:
            continue
        if active_ball is None or active_ball not in rb_by_actor:
            continue

        selected_cars: list[int] = []
        for team in range(num_teams):
            candidates = [
                aid
                for aid in car_ids
                if team_by_actor.get(aid) == team and aid in rb_by_actor
            ]
            candidates.sort(key=lambda aid: car_spawn_seq.get(aid, 0), reverse=True)
            picked = candidates[:cars_per_team]
            if len(picked) < cars_per_team:
                selected_cars = []
                break
            picked.sort(key=lambda aid: car_spawn_seq.get(aid, 0))
            selected_cars.extend(picked)
        if not selected_cars:
            continue

        ball = rb_by_actor[active_ball]
        row: list[float] = [*ball["pos"], *ball["vel"], *ball["ang"]]
        for aid in selected_cars:
            car = rb_by_actor[aid]
            row.extend(car["pos"])
            row.extend(car["vel"])
            row.extend(car["rot"])
            row.extend(car["ang"])
            row.append(boost_by_actor.get(aid, 33.0))
        if len(row) != expected_cols:
            continue
        arr = np.asarray(row, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            dropped_nonfinite += 1
            continue
        row_times.append(float(frame_time))
        row_frames.append(int(frame_idx))
        row_states.append(arr)

    if not row_times:
        raise ReplayRejected(
            "no_usable_states",
            "rrrocket JSON produced no usable Soccar states (missing ball/cars or times)",
        )

    times = np.asarray(row_times, dtype=np.float64)
    frames_arr = np.asarray(row_frames, dtype=np.int64)
    states = np.vstack(row_states).astype(np.float32, copy=False)

    order = np.argsort(times, kind="stable")
    times = times[order]
    frames_arr = frames_arr[order]
    states = states[order]
    # Collapse duplicate timestamps, keeping the latest frame deterministically.
    keep = np.ones(times.shape[0], dtype=bool)
    if times.shape[0] > 1:
        keep[:-1] = times[1:] != times[:-1]
    times = times[keep]
    frames_arr = frames_arr[keep]
    states = states[keep]

    goal_events = _detect_goal_events(
        doc, properties, all_frame_times, frames_arr, times, states
    )
    return ReplaySeries(
        times=times,
        states=states,
        frames=frames_arr,
        all_frame_times=all_frame_times,
        goal_events=goal_events,
        properties=dict(properties),
        game_type=game_type,
        team_size=team_size,
        dropped_nonfinite=dropped_nonfinite,
        total_network_frames=len(frames),
    )


def _sort_dedupe_raw(
    raw_times: np.ndarray, raw_states: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    times = np.asarray(raw_times, dtype=np.float64).reshape(-1)
    states = np.asarray(raw_states, dtype=np.float32)
    if states.ndim != 2 or states.shape[0] != times.shape[0]:
        raise ValueError(
            f"raw_states shape {states.shape} does not match raw_times {times.shape}"
        )
    if times.size == 0:
        raise ReplayRejected("empty_replay", "no raw frames to resample")
    finite = np.isfinite(times) & np.all(np.isfinite(states), axis=1)
    dropped = int(np.sum(~finite))
    times = times[finite]
    states = states[finite]
    if times.size == 0:
        raise ReplayRejected("no_usable_states", "no finite raw frames to resample")
    order = np.argsort(times, kind="stable")
    times = times[order]
    states = states[order]
    if times.size > 1:
        keep = np.ones(times.shape[0], dtype=bool)
        keep[:-1] = times[1:] != times[:-1]
        times = times[keep]
        states = states[keep]
    return times, states, dropped


def resample_states(
    raw_times: Sequence[float] | np.ndarray,
    raw_states: np.ndarray,
    cars_per_env: int,
    *,
    tick_skip: int = C.TICK_SKIP,
    pause_gap_s: float = PAUSE_GAP_S,
    jump_threshold: float = TELEPORT_JUMP_THRESHOLD,
    tick_rate: float = TICK_RATE,
) -> ResampledSeries:
    """Resample raw network frames to a uniform ``dt = tick_skip / 120`` grid.

    The grid spans ``[first_usable_time, last_usable_time]`` inclusive with
    ``time[k] = t0 + k * dt``.  Between surrounding network frames:

    * positions, velocities, angular velocities and boost are interpolated
      linearly;
    * quaternions are interpolated with shortest-arc normalized lerp (the
      second quaternion is negated when dot(q0, q1) < 0, then the blend is
      normalized; identity fallback for degenerate norms);
    * grid samples strictly inside a raw frame gap > ``pause_gap_s`` are held
      at the previous frame and flagged ``paused_mask`` (no interpolation
      across missing/goal-replay time);
    * grid samples strictly inside a raw frame-to-frame teleport (ball or car
      position jump > ``jump_threshold`` within a short interval) are held at
      the previous frame and flagged ``teleport_mask``.
    """
    if cars_per_env < 1:
        raise ValueError(f"cars_per_env must be >= 1, got {cars_per_env}")
    expected_cols = pr.floats_per_state_for_cars(cars_per_env)
    if int(tick_skip) <= 0:
        raise ValueError(f"tick_skip must be positive, got {tick_skip}")
    dt = float(tick_skip) / float(tick_rate)

    times, states, dropped = _sort_dedupe_raw(raw_times, raw_states)
    if states.shape[1] != expected_cols:
        raise ValueError(
            f"Expected states shape (N, {expected_cols}) for {cars_per_env} cars, got {states.shape}"
        )

    t0 = float(times[0])
    t_last = float(times[-1])
    span_total = t_last - t0
    if span_total < 0.0:
        raise ReplayRejected("invalid_times", "non-monotonic replay frame times")
    n = int(math.floor(span_total / dt + 1e-6)) + 1
    while n > 1 and t0 + (n - 1) * dt > t_last + 1e-6:
        n -= 1
    n = max(n, 1)
    grid = t0 + np.arange(n, dtype=np.float64) * dt

    raw_n = times.shape[0]
    idx = np.searchsorted(times, grid, side="right") - 1
    idx = np.clip(idx, 0, raw_n - 1)
    has_next = idx < (raw_n - 1)
    next_idx = np.minimum(idx + 1, raw_n - 1)
    span = times[next_idx] - times[idx]
    alpha = np.zeros(n, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha_raw = np.where(has_next & (span > 0.0), (grid - times[idx]) / span, 0.0)
    alpha_raw = np.clip(np.nan_to_num(alpha_raw, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    interior = has_next & (alpha_raw > 0.0) & (alpha_raw < 1.0)

    paused = interior & (span > float(pause_gap_s))
    teleport = np.zeros(n, dtype=bool)
    if raw_n > 1 and jump_threshold is not None and jump_threshold > 0:
        pos_diff = np.linalg.norm(
            states[1:, 0:3].astype(np.float64) - states[:-1, 0:3].astype(np.float64), axis=1
        )
        jump_mask = pos_diff > float(jump_threshold)
        for c in range(cars_per_env):
            base = BALL_FLOATS + c * CAR_FLOATS
            car_diff = np.linalg.norm(
                states[1:, base : base + 3].astype(np.float64)
                - states[:-1, base : base + 3].astype(np.float64),
                axis=1,
            )
            jump_mask |= car_diff > float(jump_threshold)
        trans_idx = np.clip(idx, 0, raw_n - 2)
        teleport = interior & (~paused) & jump_mask[trans_idx]

    hold = paused | teleport
    alpha = np.where(hold, 0.0, alpha_raw)

    base_states = states[idx].astype(np.float32, copy=False)
    next_states = states[next_idx].astype(np.float32, copy=False)
    out = base_states + alpha[:, None].astype(np.float32) * (next_states - base_states)

    # Quaternion shortest-arc normalized lerp per car.
    for c in range(cars_per_env):
        q_start = BALL_FLOATS + c * CAR_FLOATS + 6
        q0 = base_states[:, q_start : q_start + 4].astype(np.float64)
        q1 = next_states[:, q_start : q_start + 4].astype(np.float64)
        n0 = np.linalg.norm(q0, axis=1, keepdims=True)
        n1 = np.linalg.norm(q1, axis=1, keepdims=True)
        q0 = np.where(n0 > 1e-8, q0 / np.maximum(n0, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))
        q1 = np.where(n1 > 1e-8, q1 / np.maximum(n1, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))
        dot = np.sum(q0 * q1, axis=1)
        q1 = np.where(dot[:, None] < 0.0, -q1, q1)
        blended = (1.0 - alpha[:, None]) * q0 + alpha[:, None] * q1
        norm = np.linalg.norm(blended, axis=1, keepdims=True)
        valid = norm[:, 0] > 1e-8
        q_final = np.where(
            valid[:, None],
            blended / np.maximum(norm, 1e-12),
            np.where((alpha[:, None] <= 0.0), q0, q1),
        )
        # Degenerate blends fall back to identity.
        q_final = np.where(np.all(np.isfinite(q_final), axis=1, keepdims=True), q_final, np.array([1.0, 0.0, 0.0, 0.0]))
        out[:, q_start : q_start + 4] = q_final.astype(np.float32)

    out = np.asarray(out, dtype=np.float32)
    clean = pr.sanitize_states(out, cars_per_env, drop_nonfinite=True)
    if clean.shape[0] != out.shape[0]:
        # Extremely defensive: sanitize_states should only drop rows if input
        # was non-finite (already filtered above); keep arrays aligned anyway.
        finite_out = np.all(np.isfinite(out), axis=1)
        grid = grid[finite_out]
        paused = paused[finite_out]
        teleport = teleport[finite_out]
        if clean.shape[0] != grid.shape[0]:
            raise ReplayRejected("sanitize_failed", "sanitization removed unexpected rows")

    return ResampledSeries(
        time_s=grid,
        states=clean.astype(np.float32, copy=False),
        paused_mask=paused,
        teleport_mask=teleport,
        dt=dt,
        dropped_raw_nonfinite=dropped,
    )


def resample_series(
    series: ReplaySeries,
    cars_per_env: int,
    *,
    tick_skip: int = C.TICK_SKIP,
    pause_gap_s: float = PAUSE_GAP_S,
    jump_threshold: float = TELEPORT_JUMP_THRESHOLD,
    tick_rate: float = TICK_RATE,
) -> ResampledSeries:
    return resample_states(
        series.times,
        series.states,
        cars_per_env,
        tick_skip=tick_skip,
        pause_gap_s=pause_gap_s,
        jump_threshold=jump_threshold,
        tick_rate=tick_rate,
    )


# ---------------------------------------------------------------------------
# Phase / episode detection
# ---------------------------------------------------------------------------
def _ball_center_reset_mask(states: np.ndarray) -> np.ndarray:
    ball = states[:, 0:3].astype(np.float64)
    ball_speed = np.linalg.norm(states[:, 3:6].astype(np.float64), axis=1)
    xy = np.hypot(ball[:, 0], ball[:, 1])
    return (
        (xy <= GOAL_RESET_BALL_XY_MAX)
        & (ball[:, 2] <= GOAL_RESET_BALL_Z_MAX)
        & (ball_speed <= GOAL_RESET_BALL_SPEED_MAX)
    )


def _kickoff_condition(
    states: np.ndarray,
    anchor_car_positions: np.ndarray,
    cars_per_env: int,
) -> np.ndarray:
    rows = states.shape[0]
    if rows == 0:
        return np.zeros((0,), dtype=bool)
    ball = states[:, 0:3].astype(np.float64)
    ball_speed = np.linalg.norm(states[:, 3:6].astype(np.float64), axis=1)
    cond = (
        (np.hypot(ball[:, 0], ball[:, 1]) <= KICKOFF_BALL_XY_MAX)
        & (ball[:, 2] <= KICKOFF_BALL_Z_MAX)
        & (ball_speed <= KICKOFF_BALL_SPEED_MAX)
    )
    for c in range(cars_per_env):
        base = BALL_FLOATS + c * CAR_FLOATS
        car_pos = states[:, base : base + 3].astype(np.float64)
        car_speed = np.linalg.norm(states[:, base + 3 : base + 6].astype(np.float64), axis=1)
        anchor = anchor_car_positions[c].astype(np.float64)
        dist = np.linalg.norm(car_pos - anchor[None, :], axis=1)
        cond &= (car_speed <= KICKOFF_CAR_SPEED_MAX) & (dist <= KICKOFF_CAR_SPAWN_RADIUS)
    return cond


def classify_phases_and_episodes(
    series: ReplaySeries,
    resampled: ResampledSeries,
    cars_per_env: int,
    *,
    dt: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Assign per-state phase (active/kickoff/goal/paused) and episode offsets.

    Heuristics:
    * paused: grid samples inside raw frame time gaps > pause_gap_s (held state).
    * goal: from a goal event time (properties.Goals frame -> time, tick_marks
      fallback, ball-in-goal fallback) until the first subsequent grid state
      with the ball recentered/low-speed after the celebration (or until the
      next large gap/reset or end of replay); paused samples take precedence.
    * kickoff: starting at replay start, at each goal-reset row, after a paused
      gap, and after a teleport-centered reset, while the ball stays centered
      and low-speed and all cars stay low-speed near their spawn positions
      (max KICKOFF_MAX_DURATION_S).
    * active: all remaining samples.

    Episodes split at the initial row, each goal kickoff reset, the first
    non-paused row after each paused gap, and teleport-centered resets.
    """
    states = resampled.states
    times = resampled.time_s
    paused_mask = resampled.paused_mask
    teleport_mask = resampled.teleport_mask
    m = int(states.shape[0])
    if m <= 0:
        raise ReplayRejected("empty_replay", "no resampled states")
    step = float(resampled.dt if dt is None else dt)
    t0 = float(times[0])
    t_end = float(times[-1])

    phase = np.full(m, C.PHASE_ACTIVE, dtype=np.uint8)
    goal_mask = np.zeros(m, dtype=bool)
    kickoff_mask = np.zeros(m, dtype=bool)
    reset_candidates: set[int] = {0}
    goal_resets: list[int] = []

    center_mask = _ball_center_reset_mask(states)

    # Goal windows and their kickoff reset rows.
    goal_times = sorted(
        float(t) for t, _team in series.goal_events if t0 - 1e-6 <= float(t) <= t_end + 1e-6
    )
    for g_time in goal_times:
        g_idx = int(np.searchsorted(times, g_time, side="left"))
        if g_idx >= m:
            g_idx = m - 1
        reset_idx: int | None = None
        for j in range(g_idx + 1, m):
            if not paused_mask[j] and center_mask[j]:
                reset_idx = j
                break
        end_idx = reset_idx if reset_idx is not None else m
        if end_idx > g_idx:
            goal_mask[g_idx:end_idx] = True
        if reset_idx is not None:
            reset_candidates.add(reset_idx)
            goal_resets.append(reset_idx)

    # Paused gaps: each non-paused row right after a paused run is a reset
    # point (episode boundary, and possibly a new kickoff).
    i = 0
    while i < m:
        if paused_mask[i]:
            a = i
            while i < m and paused_mask[i]:
                i += 1
            b = i
            if b < m:
                reset_candidates.add(b)
        else:
            i += 1

    # Teleport resets without a large time gap: row after held teleport run
    # where the ball is recentered.
    i = 0
    while i < m:
        if teleport_mask[i]:
            while i < m and teleport_mask[i]:
                i += 1
            b = i
            if b < m and center_mask[b]:
                reset_candidates.add(b)
        else:
            i += 1

    # Kickoff windows starting from reset candidates.
    max_steps = int(math.ceil(KICKOFF_MAX_DURATION_S / max(step, 1e-9))) + 1
    for r in sorted(reset_candidates):
        if r < 0 or r >= m or paused_mask[r]:
            continue
        end_scan = min(m, r + max_steps)
        anchor = np.empty((cars_per_env, 3), dtype=np.float64)
        for c in range(cars_per_env):
            base = BALL_FLOATS + c * CAR_FLOATS
            anchor[c] = states[r, base : base + 3]
        cond = _kickoff_condition(states[r:end_scan], anchor, cars_per_env)
        cond &= ~paused_mask[r:end_scan]
        # Find the first row where the kickoff condition fails.
        false_positions = np.nonzero(~cond)[0]
        end_k = r + (int(false_positions[0]) if false_positions.size else cond.shape[0])
        if end_k > r:
            kickoff_mask[r:end_k] = True

    phase[kickoff_mask] = C.PHASE_KICKOFF
    phase[goal_mask] = C.PHASE_GOAL
    phase[paused_mask] = C.PHASE_PAUSED

    boundaries = [0]
    for r in sorted(reset_candidates):
        if 0 < r < m and r != boundaries[-1]:
            boundaries.append(r)
    if boundaries[-1] != m:
        boundaries.append(m)
    episode_offsets = np.asarray(boundaries, dtype=np.int64)
    info = {
        "goal_times": goal_times,
        "goal_resets": sorted(set(goal_resets)),
        "reset_candidates": sorted(reset_candidates),
        "paused_rows": int(np.count_nonzero(paused_mask)),
        "teleport_rows": int(np.count_nonzero(teleport_mask)),
    }
    return phase, episode_offsets, info


# ---------------------------------------------------------------------------
# Offline high-density aerial / mechanical categories
# ---------------------------------------------------------------------------
def _car_arrays(states: np.ndarray, cars_per_env: int) -> list[dict[str, np.ndarray]]:
    cars: list[dict[str, np.ndarray]] = []
    for c in range(cars_per_env):
        base = BALL_FLOATS + c * CAR_FLOATS
        pos = states[:, base : base + 3].astype(np.float64)
        vel = states[:, base + 3 : base + 6].astype(np.float64)
        quat = states[:, base + 6 : base + 10].astype(np.float64)
        ang = states[:, base + 10 : base + 13].astype(np.float64)
        qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        cars.append(
            {
                "pos": pos,
                "speed": np.linalg.norm(vel, axis=1),
                "ang_speed": np.linalg.norm(ang, axis=1),
                "up_z": up_z,
            }
        )
    return cars


def _compute_air_time_by_car(
    states: np.ndarray,
    times: np.ndarray,
    episode_offsets: np.ndarray,
    cars_per_env: int,
    airborne_z: float,
) -> np.ndarray:
    m = states.shape[0]
    air_time = np.zeros((m, cars_per_env), dtype=np.float64)
    for e in range(len(episode_offsets) - 1):
        s = int(episode_offsets[e])
        end = int(episode_offsets[e + 1])
        if end <= s:
            continue
        t_ep = times[s:end].astype(np.float64)
        for c in range(cars_per_env):
            base = BALL_FLOATS + c * CAR_FLOATS
            z = states[s:end, base + 2].astype(np.float64)
            airborne = z > airborne_z
            if not np.any(airborne):
                continue
            # Last time at/below ground threshold; -inf before episode start
            # falls back to episode start time.
            last_ground = np.maximum.accumulate(np.where(~airborne, t_ep, -np.inf))
            last_ground = np.where(np.isfinite(last_ground), last_ground, t_ep[0])
            air_time[s:end, c] = np.where(airborne, np.maximum(t_ep - last_ground, 0.0), 0.0)
    return air_time


def compute_category_masks(
    states: np.ndarray,
    time_s: Sequence[float] | np.ndarray,
    phase: np.ndarray | None,
    cars_per_env: int,
    episode_offsets: Sequence[int] | np.ndarray,
    *,
    thresholds: Mapping[str, float | int] | None = None,
) -> np.ndarray:
    """Compute the uint16 category bitmask per state (see module docstring)."""
    arr = np.asarray(states, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"states must be 2D, got shape {arr.shape}")
    expected_cols = pr.floats_per_state_for_cars(cars_per_env)
    if arr.shape[1] != expected_cols:
        raise ValueError(
            f"states shape {arr.shape}, expected (M, {expected_cols}) for {cars_per_env} cars"
        )
    m = arr.shape[0]
    times = np.asarray(time_s, dtype=np.float64).reshape(-1)
    if times.shape != (m,):
        raise ValueError(f"time_s shape {times.shape} does not match states count {m}")
    offsets = np.asarray(episode_offsets, dtype=np.int64)
    if offsets.ndim != 1 or offsets.size < 2 or int(offsets[0]) != 0 or int(offsets[-1]) != m:
        raise ValueError(
            f"episode_offsets must start at 0 and end at {m}, got {offsets[:4]}...{offsets[-2:]}"
        )
    _ = phase  # phases are intentionally not used here; weights mask them elsewhere

    T = dict(C.THRESHOLDS)
    if thresholds:
        T.update({k: thresholds[k] for k in thresholds})

    masks = np.zeros(m, dtype=np.uint16)

    ball = arr[:, 0:3].astype(np.float64)
    ball_vel = arr[:, 3:6].astype(np.float64)
    ball_z = ball[:, 2]
    ball_speed = np.linalg.norm(ball_vel, axis=1)

    cars = _car_arrays(arr, cars_per_env)
    dists = [np.linalg.norm(c["pos"] - ball, axis=1) for c in cars]
    car_z = [c["pos"][:, 2] for c in cars]
    car_x = [c["pos"][:, 0] for c in cars]
    car_y = [c["pos"][:, 1] for c in cars]

    # bit 0: ball_above_crossbar
    ball_high_bit = ball_z >= float(T["ball_above_crossbar_z"])
    masks[ball_high_bit] |= np.uint16(C.CATEGORY_BITS["ball_above_crossbar"])

    # bit 1: air_car_ball_contact
    air_contact = np.zeros(m, dtype=bool)
    for c in range(cars_per_env):
        air_contact |= (car_z[c] > float(T["car_airborne_z"])) & (
            dists[c] <= float(T["air_car_touch_dist"])
        )
    masks[air_contact] |= np.uint16(C.CATEGORY_BITS["air_car_ball_contact"])

    # bit 2: flip_after_aerial
    air_time = _compute_air_time_by_car(
        arr, times, offsets, cars_per_env, float(T["car_airborne_z"])
    )
    flip_mask = np.zeros(m, dtype=bool)
    ball_flip_ok = ball_z >= float(T["flip_reset_min_ball_z"])
    for c in range(cars_per_env):
        flip_mask |= (
            (car_z[c] > float(T["flip_reset_min_car_z"]))
            & ball_flip_ok
            & (dists[c] <= float(T["air_car_touch_dist"]))
            & (cars[c]["ang_speed"] >= float(T["flip_min_ang_vel"]))
            & (air_time[:, c] <= float(T["flip_max_air_time"]))
        )
    masks[flip_mask] |= np.uint16(C.CATEGORY_BITS["flip_after_aerial"])

    # bit 3: air_dribble_window (>= min_touches aerial touches within max_gap_s)
    aerial_touch = (ball_z >= float(T["air_dribble_min_ball_z"])) & air_contact
    min_touches = int(T["air_dribble_min_touches"])
    max_gap = float(T["air_dribble_max_gap_s"])
    air_dribble_mask = np.zeros(m, dtype=bool)
    for e in range(offsets.size - 1):
        s = int(offsets[e])
        end = int(offsets[e + 1])
        if end <= s:
            continue
        touch_rows = np.nonzero(aerial_touch[s:end])[0] + s
        if touch_rows.size < min_touches:
            continue
        t_touch = times[touch_rows]
        left = 0
        for right in range(touch_rows.size):
            while (t_touch[right] - t_touch[left]) > max_gap + 1e-9:
                left += 1
            if (right - left + 1) >= min_touches:
                air_dribble_mask[touch_rows[left] : touch_rows[right] + 1] = True
    masks[air_dribble_mask] |= np.uint16(C.CATEGORY_BITS["air_dribble_window"])

    # bit 4: backboard_window
    backboard = (np.abs(ball[:, 1]) >= float(T["backboard_min_abs_y"])) & (
        ball_z > float(T["backboard_min_z"])
    )
    masks[backboard] |= np.uint16(C.CATEGORY_BITS["backboard_window"])

    # bit 5: wall_air_window
    wall_air = np.zeros(m, dtype=bool)
    ball_very_high = ball_z >= float(T["aerial_dense_ball_z"])
    for c in range(cars_per_env):
        car_wall = (car_z[c] >= float(T["wall_min_z"])) & (
            (np.abs(car_x[c]) >= float(T["wall_side_x"]))
            | (np.abs(car_y[c]) >= float(T["wall_back_y"]))
        )
        wall_air |= car_wall & ball_very_high
    masks[wall_air] |= np.uint16(C.CATEGORY_BITS["wall_air_window"])

    # bit 6: hood_window
    hood = np.zeros(m, dtype=bool)
    for c in range(cars_per_env):
        hood |= (cars[c]["up_z"] <= float(T["hood_max_car_up_z"])) & (
            dists[c] <= float(T["hood_max_ball_dist"])
        )
    masks[hood] |= np.uint16(C.CATEGORY_BITS["hood_window"])

    # bit 7: aerial_dense union
    high_fast_ball = (ball_z >= float(T["aerial_dense_ball_z"])) & (
        ball_speed >= float(T["aerial_dense_min_ball_speed"])
    )
    high_car = np.zeros(m, dtype=bool)
    for c in range(cars_per_env):
        high_car |= car_z[c] >= float(T["aerial_dense_car_z"])
    aerial_dense = high_fast_ball | high_car | air_contact | flip_mask | air_dribble_mask
    masks[aerial_dense] |= np.uint16(C.CATEGORY_BITS["aerial_dense"])

    return masks.astype(np.uint16, copy=False)


def default_oversample(oversample_aerial: float = 2.5) -> dict[str, float]:
    overs = dict(C.DEFAULT_OVERSAMPLE)
    overs["aerial_dense"] = float(oversample_aerial)
    return overs


def build_replay_result(
    doc: Mapping[str, Any],
    *,
    replay_hash: int,
    mode: str,
    cars_per_env: int | None = None,
    tick_skip: int = C.TICK_SKIP,
    pause_gap_s: float = PAUSE_GAP_S,
    oversample_aerial: float = 2.5,
    min_duration_s: float = 1.0,
    thresholds: Mapping[str, float | int] | None = None,
) -> dict[str, Any]:
    """Full replay pipeline: rrrocket doc -> RLD1 arrays for one replay file."""
    if cars_per_env is None:
        cars_per_env = C.mode_to_cars(mode)
    series = rrrocket_extract_series(doc, cars_per_env, mode=mode)
    resampled = resample_series(
        series, cars_per_env, tick_skip=tick_skip, pause_gap_s=pause_gap_s
    )
    times = resampled.time_s
    m = int(times.shape[0])
    duration = float(times[-1] - times[0]) if m > 1 else 0.0
    min_states = 2
    if m < min_states or duration < float(min_duration_s):
        raise ReplayRejected(
            "too_short",
            f"replay too short after resampling (states={m}, duration={duration:.3f}s, "
            f"min_duration_s={min_duration_s})",
        )
    phase, episode_offsets, phase_info = classify_phases_and_episodes(
        series, resampled, cars_per_env
    )
    category_mask = compute_category_masks(
        resampled.states,
        times,
        phase,
        cars_per_env,
        episode_offsets,
        thresholds=thresholds,
    )
    oversample = default_oversample(oversample_aerial)
    sample_weight = C.compute_sample_weights(category_mask, phase, oversample)
    episode_count = int(episode_offsets.size - 1)
    replay_hash_arr = np.full(episode_count, np.uint64(replay_hash), dtype=np.uint64)

    counts = C.category_counts(category_mask)
    phase_counts = {
        C.PHASE_NAMES[i]: int(np.count_nonzero(phase == i))
        for i in range(len(C.PHASE_NAMES))
    }
    return {
        "status": "ok",
        "states": resampled.states.astype(np.float32, copy=False),
        "time_s": times.astype(np.float32),
        "phase": phase.astype(np.uint8, copy=False),
        "category_mask": category_mask.astype(np.uint16, copy=False),
        "sample_weight_base": sample_weight.astype(np.float32, copy=False),
        "episode_offsets": episode_offsets.astype(np.int64, copy=False),
        "replay_hash": replay_hash_arr,
        "num_states": m,
        "num_episodes": episode_count,
        "duration_s": duration,
        "category_counts": counts,
        "phase_counts": phase_counts,
        "goal_count": len(phase_info["goal_times"]),
        "replay_hash_u64": int(replay_hash),
        "phase_info": phase_info,
    }


__all__ = [
    "PAUSE_GAP_S",
    "ReplayRejected",
    "ReplaySeries",
    "ResampledSeries",
    "build_replay_result",
    "classify_phases_and_episodes",
    "check_mode_compat",
    "compute_category_masks",
    "default_oversample",
    "resample_series",
    "resample_states",
    "rrrocket_extract_series",
]
