"""Offline tests for tools/replay_dataset.py, tools/imit/replay_extract.py and RLD1/GLR1 output."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from imit import contracts as C  # noqa: E402
from imit import replay_extract as RE  # noqa: E402
import prepare_replays as pr  # noqa: E402
import replay_dataset as RD  # noqa: E402

BALL = C.BALL_FLOATS
CAR = C.CAR_FLOATS
REPLAY_DATASET_SCRIPT = TOOLS_DIR / "replay_dataset.py"
PREPARE_REPLAYS_SCRIPT = TOOLS_DIR / "prepare_replays.py"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _state_row(
    cars_per_env: int,
    *,
    ball_pos=(0.0, 0.0, 93.15),
    ball_vel=(0.0, 0.0, 0.0),
    ball_ang=(0.0, 0.0, 0.0),
    car_specs=None,
) -> np.ndarray:
    row = np.zeros(BALL + CAR * cars_per_env, dtype=np.float32)
    row[0:3] = ball_pos
    row[3:6] = ball_vel
    row[6:9] = ball_ang
    if car_specs is None:
        car_specs = []
        for c in range(cars_per_env):
            team = c & 1
            cy = -1200.0 if team == 0 else 1200.0
            car_specs.append(
                {
                    "pos": (0.0, cy, 17.0),
                    "vel": (0.0, 0.0, 0.0),
                    "quat": (1.0, 0.0, 0.0, 0.0),
                    "ang": (0.0, 0.0, 0.0),
                    "boost": 50.0,
                }
            )
    assert len(car_specs) == cars_per_env
    for c, spec in enumerate(car_specs):
        base = BALL + CAR * c
        row[base : base + 3] = spec.get("pos", (0.0, 0.0, 17.0))
        row[base + 3 : base + 6] = spec.get("vel", (0.0, 0.0, 0.0))
        row[base + 6 : base + 10] = spec.get("quat", (1.0, 0.0, 0.0, 0.0))
        row[base + 10 : base + 13] = spec.get("ang", (0.0, 0.0, 0.0))
        row[base + 13] = spec.get("boost", 50.0)
    return row


def _has_bit(mask: int, name: str) -> bool:
    return bool(int(mask) & int(C.CATEGORY_BITS[name]))


def _synthetic_timeline(t: float):
    """Deterministic timeline for a 1v1 synthetic replay doc.

    0.0-0.5 kickoff stationary; 0.5-1.5 active play; 1.5-2.0 goal; gap
    2.0-3.5 (paused/gap); 3.5-4.0 next kickoff countdown; 4.0-5.0 active.
    Cars are team0 (blue) first, then team1 (orange).
    """
    if t < 0.5 - 1e-9:
        ball = ((0.0, 0.0, 93.15), (0.0, 0.0, 0.0))
        cars = [
            ((256.0, -3840.0, 17.0), (0.0, 0.0, 0.0)),
            ((-256.0, 3840.0, 17.0), (0.0, 0.0, 0.0)),
        ]
    elif t < 1.5 - 1e-9:
        u = t - 0.5
        ball = ((0.0, 500.0 * u, 300.0), (0.0, 500.0, 0.0))
        cars = [
            ((100.0, 500.0 * u, 200.0), (0.0, 300.0, 0.0)),
            ((-100.0, -200.0, 17.0), (0.0, 0.0, 0.0)),
        ]
    elif t < 3.5 - 1e-9:
        # Goal celebration frames (2.0 is the last raw frame before the gap).
        ball = ((0.0, 5200.0, 200.0), (0.0, 0.0, 0.0))
        cars = [
            ((300.0, 0.0, 17.0), (0.0, 800.0, 0.0)),
            ((-300.0, 0.0, 17.0), (0.0, 800.0, 0.0)),
        ]
    elif t < 4.0 - 1e-9:
        ball = ((0.0, 0.0, 93.15), (0.0, 0.0, 0.0))
        cars = [
            ((-2048.0, -2560.0, 36.0), (0.0, 0.0, 0.0)),
            ((2048.0, 2560.0, 36.0), (0.0, 0.0, 0.0)),
        ]
    else:
        u = t - 4.0
        ball = ((0.0, -600.0 * u, 300.0), (0.0, -600.0, 0.0))
        cars = [
            ((-100.0, -600.0 * u, 200.0), (0.0, -300.0, 0.0)),
            ((100.0, 100.0, 17.0), (0.0, 0.0, 0.0)),
        ]
    return ball, cars


def _vec(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def make_synthetic_doc(
    *,
    team_size: int = 1,
    game_type: str = "TAGame.Replay_Soccar_TA",
    max_time: float | None = None,
) -> dict:
    objects = ["Core.Object", "Archetypes.Ball.Ball_Default", "Archetypes.Car.Car_Default"]
    times = [round(i * 0.05, 4) for i in range(41)]  # 0.0 .. 2.0
    times += [round(3.5 + i * 0.05, 4) for i in range(31)]  # 3.5 .. 5.0
    if max_time is not None:
        times = [t for t in times if t <= max_time + 1e-9]
    goal_frame = times.index(1.5) if 1.5 in times else max(len(times) - 1, 0)
    frames = []
    for idx, t in enumerate(times):
        ball, cars = _synthetic_timeline(t)
        frame: dict = {"time": float(t)}
        if idx == 0:
            frame["new_actors"] = [
                {
                    "actor_id": 0,
                    "object_id": 1,
                    "initial_trajectory": {
                        "location": _vec(ball[0]),
                        "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                    },
                },
                {
                    "actor_id": 1,
                    "object_id": 2,
                    "initial_trajectory": {"location": _vec(cars[1][0])},
                },
                {
                    "actor_id": 2,
                    "object_id": 2,
                    "initial_trajectory": {"location": _vec(cars[0][0])},
                },
            ]
        updated = [
            {
                "actor_id": 0,
                "attribute": {
                    "RigidBody": {
                        "location": _vec(ball[0]),
                        "linear_velocity": _vec(ball[1]),
                        "angular_velocity": _vec((0.0, 0.0, 0.0)),
                        "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                    }
                },
            }
        ]
        # Actor 1 is Orange (team 1), actor 2 is Blue (team 0): output must put
        # Blue first in car slot 0 even though actor 1 spawned first.
        blue_car, orange_car = cars[0], cars[1]
        active_blue = (0.5 - 1e-9 <= t < 1.5 - 1e-9) or (t >= 4.0 - 1e-9)
        for actor_id, team, car in ((1, 1, orange_car), (2, 0, blue_car)):
            ang = (3.0, 0.0, 0.0) if (team == 0 and active_blue) else (0.0, 0.0, 0.0)
            updated.append(
                {
                    "actor_id": actor_id,
                    "attribute": {
                        "TeamPaint": {"team": team},
                        "RigidBody": {
                            "location": _vec(car[0]),
                            "linear_velocity": _vec(car[1]),
                            "angular_velocity": _vec(ang),
                            "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                        },
                        "Byte": 200 if actor_id == 2 else 100,
                    },
                }
            )
        frame["updated_actors"] = updated
        frames.append(frame)
    return {
        "game_type": game_type,
        "objects": objects,
        "properties": {
            "TeamSize": int(team_size),
            "Team0Score": 1,
            "Team1Score": 0,
            "Goals": [
                {"frame": int(goal_frame), "PlayerName": "Blue", "PlayerTeam": 0},
            ],
        },
        "network_frames": {"frames": frames},
        "tick_marks": [{"description": "Team0Goal", "frame": int(goal_frame)}],
    }


def _run_tool(script: Path, args: list[str], env: dict[str, str] | None = None):
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
        env=full_env,
    )


def _write_json_doc(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc), encoding="utf-8")


def _doc_result(doc: dict, mode: str = "1v1", oversample_aerial: float = 2.5):
    import tempfile

    data = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    replay_hash = int.from_bytes(hashlib.sha256(data).digest()[:8], "little")
    return RE.build_replay_result(
        doc,
        replay_hash=replay_hash,
        mode=mode,
        oversample_aerial=oversample_aerial,
        tick_skip=8,
    )


# ---------------------------------------------------------------------------
# Resampling unit tests
# ---------------------------------------------------------------------------
def test_resample_non_uniform_times_exact_15hz_grid_and_linear_interpolation() -> None:
    cars = 2
    raw_times = np.array([0.0, 0.04, 0.13, 0.31, 0.6, 1.0], dtype=np.float64)
    rows = []
    for t in raw_times:
        r = np.zeros(BALL + CAR * cars, dtype=np.float32)
        # Ball: non-linear x = t^2 to verify interpolation uses bracketing
        # network frames, y = t, z constant; velocity = 10*t.
        r[0] = t * t
        r[1] = t
        r[2] = 300.0
        r[3] = 10.0 * t
        r[4] = 1.0
        r[5] = 0.0
        for c in range(cars):
            base = BALL + CAR * c
            r[base : base + 3] = (c * 100.0 + t, 0.0, 17.0)
            r[base + 3] = 2.0 * t
            r[base + 6 : base + 10] = (1.0, 0.0, 0.0, 0.0)
            r[base + 13] = 20.0 + 10.0 * t
        rows.append(r)
    raw_states = np.vstack(rows)
    res = RE.resample_states(raw_times, raw_states, cars, tick_skip=8)
    dt = 8.0 / 120.0
    assert res.dt == pytest.approx(dt)
    expected_n = int(math.floor((1.0 - 0.0) / dt + 1e-6)) + 1
    assert expected_n == 16
    assert res.time_s.shape == (expected_n,)
    assert np.allclose(res.time_s, np.arange(expected_n) * dt, atol=1e-9)
    assert res.states.shape == (expected_n, BALL + CAR * cars)

    # Every grid sample lying between raw frames uses linear interpolation of
    # the bracketing frames (not frame indices).
    for k, t in enumerate(res.time_s):
        j = int(np.searchsorted(raw_times, t, side="right")) - 1
        j = min(max(j, 0), len(raw_times) - 2)
        t0, t1 = raw_times[j], raw_times[j + 1]
        a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        expected_x = (1.0 - a) * (t0 * t0) + a * (t1 * t1)
        assert res.states[k, 0] == pytest.approx(expected_x, abs=1e-4)
        expected_vx = (1.0 - a) * (10.0 * t0) + a * (10.0 * t1)
        assert res.states[k, 3] == pytest.approx(expected_vx, abs=1e-4)
        expected_boost = (1.0 - a) * (20.0 + 10.0 * t0) + a * (20.0 + 10.0 * t1)
        assert res.states[k, BALL + 13] == pytest.approx(expected_boost, abs=1e-3)
        # Quaternions stay normalized.
        assert np.allclose(res.states[k, BALL + 6 : BALL + 10], [1, 0, 0, 0], atol=1e-6)


def test_resample_quaternion_shortest_arc_nlerp_and_normalization() -> None:
    cars = 2
    theta = 0.8
    q_start = np.array([1.0, 0.0, 0.0, 0.0])
    q_end = np.array([math.cos(theta / 2.0), 0.0, 0.0, math.sin(theta / 2.0)])
    q_end_neg = -q_end  # same orientation, opposite hemisphere
    raw_times = np.array([0.0, 0.8])
    r0 = _state_row(
        cars,
        ball_pos=(0.0, 0.0, 300.0),
        car_specs=[
            {"pos": (100.0, 0.0, 200.0), "quat": tuple(q_start)},
            {"pos": (-100.0, 0.0, 200.0), "quat": tuple(q_start)},
        ],
    )
    r1 = _state_row(
        cars,
        ball_pos=(0.0, 0.0, 300.0),
        car_specs=[
            {"pos": (100.0, 0.0, 200.0), "quat": tuple(q_end_neg)},
            {"pos": (-100.0, 0.0, 200.0), "quat": tuple(q_end)},
        ],
    )
    res = RE.resample_states(raw_times, np.vstack([r0, r1]), cars, tick_skip=8)
    # Grid time 0.4 = k=6 is exactly halfway between the two raw frames.
    mid = 6
    assert res.time_s[mid] == pytest.approx(0.4)
    q_mid0 = res.states[mid, BALL + 6 : BALL + 10]
    q_mid1 = res.states[mid, BALL + CAR + 6 : BALL + CAR + 10]
    expected = np.array([math.cos(theta / 4.0), 0.0, 0.0, math.sin(theta / 4.0)])
    assert np.linalg.norm(q_mid0) == pytest.approx(1.0, abs=1e-5)
    assert np.linalg.norm(q_mid1) == pytest.approx(1.0, abs=1e-5)
    # Shortest arc takes path through positive hemisphere for the negated q.
    assert q_mid0[0] > 0.9
    assert np.allclose(np.abs(q_mid0), np.abs(expected), atol=1e-4)
    assert np.allclose(np.abs(q_mid1), np.abs(expected), atol=1e-4)
    # Norms stay normalized across the whole grid.
    for k in range(res.states.shape[0]):
        for c in range(cars):
            qs = BALL + CAR * c + 6
            assert np.linalg.norm(res.states[k, qs : qs + 4]) == pytest.approx(1.0, abs=1e-4)


def test_resample_paused_gap_holds_previous_state_and_flags_paused() -> None:
    cars = 2
    raw_times = np.array([0.0, 0.1, 2.5, 2.6])
    rows = []
    for i, t in enumerate(raw_times):
        rows.append(
            _state_row(
                cars,
                ball_pos=(float(i * 100), 0.0, 93.15),
                car_specs=[{"pos": (float(i * 50), 0.0, 17.0)} for _ in range(cars)],
            )
        )
    res = RE.resample_states(raw_times, np.vstack(rows), cars, tick_skip=8, pause_gap_s=1.0)
    assert np.any(res.paused_mask)
    # Grid samples inside the 0.1 -> 2.5 gap hold the previous (index 1) state.
    paused_idx = np.nonzero(res.paused_mask)[0]
    assert paused_idx.size > 20
    for k in paused_idx:
        assert res.states[k, 0] == pytest.approx(100.0)
    # Samples after the gap use the new segment states.
    after = np.nonzero(res.time_s > 2.5 + 1e-6)[0]
    assert after.size > 0
    assert res.states[after[0], 0] >= 200.0


# ---------------------------------------------------------------------------
# rrrocket extraction / episodes / phase / reject reasons
# ---------------------------------------------------------------------------
def test_rrrocket_extract_series_car_order_times_boosts_and_phases() -> None:
    doc = make_synthetic_doc()
    series = RE.rrrocket_extract_series(doc, 2, mode="1v1")
    assert series.states.shape[1] == C.floats_per_state(2)
    assert series.times.shape[0] == len(doc["network_frames"]["frames"])
    assert series.team_size == 1
    assert series.game_type == "TAGame.Replay_Soccar_TA"
    # Blue/team0 first (actor 2, position 256,-3840 at t=0) then Orange (actor 1).
    assert np.allclose(series.states[0, BALL : BALL + 3], [256.0, -3840.0, 17.0])
    assert np.allclose(
        series.states[0, BALL + CAR : BALL + CAR + 3], [-256.0, 3840.0, 17.0]
    )
    # Boost conversion from Byte: actor2=200 -> 78.43; actor1=100 -> 39.22.
    assert series.states[0, BALL + 13] == pytest.approx(200 * 100.0 / 255.0, abs=1e-2)
    assert series.states[0, BALL + CAR + 13] == pytest.approx(100 * 100.0 / 255.0, abs=1e-2)
    assert len(series.goal_events) == 1
    assert series.goal_events[0][1] == 0
    assert series.goal_events[0][0] == pytest.approx(1.5)

    res = RE.resample_series(series, 2, tick_skip=8)
    phase, offsets, info = RE.classify_phases_and_episodes(series, res, 2)
    assert offsets[0] == 0 and offsets[-1] == res.states.shape[0]
    assert offsets.size == 3  # 2 episodes: before and after the goal reset
    assert list(offsets) == [0, 53, 76]
    counts = {C.PHASE_NAMES[i]: int(np.count_nonzero(phase == i)) for i in range(4)}
    assert counts["active"] == 31
    assert counts["kickoff"] == 15
    assert counts["goal"] == 8
    assert counts["paused"] == 22
    # Goal window begins at the goal time and stops before the reset kickoff.
    assert phase[23] == C.PHASE_GOAL
    assert phase[30] == C.PHASE_GOAL
    assert phase[31] == C.PHASE_PAUSED
    assert phase[52] == C.PHASE_PAUSED
    assert phase[53] == C.PHASE_KICKOFF
    assert phase[8] == C.PHASE_ACTIVE
    assert info["goal_times"] == [pytest.approx(1.5)]
    assert len(info["goal_resets"]) == 1


def test_rrrocket_extract_series_reject_reasons() -> None:
    doc = make_synthetic_doc()
    with pytest.raises(RE.ReplayRejected) as exc:
        RE.rrrocket_extract_series({**doc, "game_type": "TAGame.Replay_Hoops_TA"}, 2, mode="1v1")
    assert exc.value.reason == "unsupported_game_type"

    doc_bad_mode = copy.deepcopy(doc)
    doc_bad_mode["properties"]["TeamSize"] = 3
    with pytest.raises(RE.ReplayRejected) as exc:
        RE.rrrocket_extract_series(doc_bad_mode, 2, mode="1v1")
    assert exc.value.reason == "mode_mismatch"

    doc_empty = copy.deepcopy(doc)
    doc_empty["network_frames"]["frames"] = []
    with pytest.raises(RE.ReplayRejected) as exc:
        RE.rrrocket_extract_series(doc_empty, 2, mode="1v1")
    assert exc.value.reason == "empty_replay"

    doc_no_cars = copy.deepcopy(doc)
    for frame in doc_no_cars["network_frames"]["frames"]:
        frame.pop("new_actors", None)
        frame.pop("updated_actors", None)
    with pytest.raises(RE.ReplayRejected) as exc:
        RE.rrrocket_extract_series(doc_no_cars, 2, mode="1v1")
    assert exc.value.reason == "no_usable_states"

    # Short replay rejected by build_replay_result -> too_short.
    doc_short = make_synthetic_doc(max_time=0.15)
    with pytest.raises(RE.ReplayRejected) as exc:
        _doc_result(doc_short)
    assert exc.value.reason == "too_short"


def test_exception_reason_codes_in_process_task(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    res = RD.process_replay_task(
        {
            "path": str(bad_json),
            "mode": "1v1",
            "cars_per_env": 2,
            "tick_skip": 8,
            "pause_gap_s": 1.0,
            "oversample_aerial": 2.5,
            "min_duration_s": 1.0,
            "rrrocket_exe": None,
        }
    )
    assert res["status"] == "rejected"
    assert res["reason"] == "invalid_json"

    non_soccar = tmp_path / "non_soccar.json"
    _write_json_doc(non_soccar, make_synthetic_doc(game_type="TAGame.Replay_Snowday_TA"))
    res2 = RD.process_replay_task(
        {
            "path": str(non_soccar),
            "mode": "1v1",
            "cars_per_env": 2,
            "tick_skip": 8,
            "pause_gap_s": 1.0,
            "oversample_aerial": 2.5,
            "min_duration_s": 1.0,
            "rrrocket_exe": None,
        }
    )
    assert res2["status"] == "rejected"
    assert res2["reason"] == "unsupported_game_type"


# ---------------------------------------------------------------------------
# Category masks positive/negative cases
# ---------------------------------------------------------------------------
def _mask_for_row(row: np.ndarray, cars: int = 2) -> int:
    states = row.reshape(1, -1)
    times = np.array([0.0], dtype=np.float64)
    phase = np.array([C.PHASE_ACTIVE], dtype=np.uint8)
    mask = RE.compute_category_masks(states, times, phase, cars, np.array([0, 1], dtype=np.int64))
    return int(mask[0])


def test_category_masks_each_bit_positive_and_negative() -> None:
    T = C.THRESHOLDS
    cars = 2
    # bit 0: ball_above_crossbar
    pos0 = _state_row(cars, ball_pos=(0.0, 0.0, T["ball_above_crossbar_z"]))
    neg0 = _state_row(cars, ball_pos=(0.0, 0.0, T["ball_above_crossbar_z"] - 1.0))
    assert _has_bit(_mask_for_row(pos0), "ball_above_crossbar")
    assert not _has_bit(_mask_for_row(neg0), "ball_above_crossbar")

    # bit 1: air_car_ball_contact
    pos1 = _state_row(
        cars,
        ball_pos=(0.0, 0.0, 150.0),
        car_specs=[
            {"pos": (0.0, 0.0, T["car_airborne_z"] + 50.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    neg1_ground = _state_row(
        cars,
        ball_pos=(0.0, 0.0, 150.0),
        car_specs=[{"pos": (0.0, 0.0, T["car_airborne_z"] - 10.0)}, {"pos": (-1000.0, 0.0, 17.0)}],
    )
    neg1_far = _state_row(
        cars,
        ball_pos=(0.0, 0.0, 150.0),
        car_specs=[{"pos": (900.0, 0.0, 300.0)}, {"pos": (-1000.0, 0.0, 17.0)}],
    )
    assert _has_bit(_mask_for_row(pos1), "air_car_ball_contact")
    assert not _has_bit(_mask_for_row(neg1_ground), "air_car_ball_contact")
    assert not _has_bit(_mask_for_row(neg1_far), "air_car_ball_contact")

    # bit 2: flip_after_aerial
    pos2 = _state_row(
        cars,
        ball_pos=(0.0, 0.0, 300.0),
        car_specs=[
            {"pos": (50.0, 0.0, 200.0), "ang": (T["flip_min_ang_vel"] + 0.5, 0.0, 0.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    neg2_slow = _state_row(
        cars,
        ball_pos=(0.0, 0.0, 300.0),
        car_specs=[
            {"pos": (50.0, 0.0, 200.0), "ang": (T["flip_min_ang_vel"] - 0.5, 0.0, 0.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    assert _has_bit(_mask_for_row(pos2), "flip_after_aerial")
    assert not _has_bit(_mask_for_row(neg2_slow), "flip_after_aerial")

    # bit 3: air_dribble_window (3 aerial touches within 1.25s)
    dt = 1.0 / 15.0
    n = 23  # 1.5s
    times3 = np.arange(n, dtype=np.float64) * dt
    rows3 = []
    for i in range(n):
        touching = i in (0, 8, 16)  # t = 0, 0.53, 1.07 within 1.25s
        rows3.append(
            _state_row(
                cars,
                ball_pos=(0.0, 0.0, 300.0),
                car_specs=[
                    {
                        "pos": (50.0, 0.0, 200.0) if touching else (1500.0, 0.0, 17.0),
                    },
                    {"pos": (-1500.0, 0.0, 17.0)},
                ],
            )
        )
    mask3 = RE.compute_category_masks(
        np.vstack(rows3), times3, np.zeros(n, dtype=np.uint8), cars, np.array([0, n], dtype=np.int64)
    )
    assert np.any((mask3 & C.CATEGORY_BITS["air_dribble_window"]) != 0)
    for idx in (0, 8, 16):
        assert _has_bit(int(mask3[idx]), "air_dribble_window")

    rows_few = [rows3[0], rows3[8]] + [rows3[20]] * (n - 2)
    mask_few = RE.compute_category_masks(
        np.vstack(rows_few), times3, np.zeros(n, dtype=np.uint8), cars, np.array([0, n], dtype=np.int64)
    )
    assert not np.any((mask_few & C.CATEGORY_BITS["air_dribble_window"]) != 0)

    rows_spread = []
    spread_touches = (0, 11, 22)  # t=0, 0.73, 1.47 -> no 3 within 1.25s
    for i in range(n):
        rows_spread.append(
            _state_row(
                cars,
                ball_pos=(0.0, 0.0, 300.0),
                car_specs=[
                    {
                        "pos": (50.0, 0.0, 200.0) if i in spread_touches else (1500.0, 0.0, 17.0),
                    },
                    {"pos": (-1500.0, 0.0, 17.0)},
                ],
            )
        )
    mask_spread = RE.compute_category_masks(
        np.vstack(rows_spread), times3, np.zeros(n, dtype=np.uint8), cars, np.array([0, n], dtype=np.int64)
    )
    assert not np.any((mask_spread & C.CATEGORY_BITS["air_dribble_window"]) != 0)

    # bit 4: backboard_window
    pos4 = _state_row(cars, ball_pos=(0.0, T["backboard_min_abs_y"], T["backboard_min_z"] + 10.0))
    neg4_y = _state_row(cars, ball_pos=(0.0, T["backboard_min_abs_y"] - 10.0, T["backboard_min_z"] + 10.0))
    neg4_z = _state_row(cars, ball_pos=(0.0, T["backboard_min_abs_y"], T["backboard_min_z"] - 10.0))
    assert _has_bit(_mask_for_row(pos4), "backboard_window")
    assert not _has_bit(_mask_for_row(neg4_y), "backboard_window")
    assert not _has_bit(_mask_for_row(neg4_z), "backboard_window")

    # bit 5: wall_air_window
    pos5 = _state_row(
        cars,
        ball_pos=(0.0, 0.0, T["aerial_dense_ball_z"] + 50.0),
        car_specs=[
            {"pos": (T["wall_side_x"] + 20.0, 0.0, T["wall_min_z"] + 50.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    neg5_low_car = _state_row(
        cars,
        ball_pos=(0.0, 0.0, T["aerial_dense_ball_z"] + 50.0),
        car_specs=[
            {"pos": (T["wall_side_x"] + 20.0, 0.0, T["wall_min_z"] - 50.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    neg5_low_ball = _state_row(
        cars,
        ball_pos=(0.0, 0.0, T["aerial_dense_ball_z"] - 50.0),
        car_specs=[
            {"pos": (T["wall_side_x"] + 20.0, 0.0, T["wall_min_z"] + 50.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    assert _has_bit(_mask_for_row(pos5), "wall_air_window")
    assert not _has_bit(_mask_for_row(neg5_low_car), "wall_air_window")
    assert not _has_bit(_mask_for_row(neg5_low_ball), "wall_air_window")

    # bit 6: hood_window (inverted/tilted car near ball)
    pos6 = _state_row(
        cars,
        ball_pos=(100.0, 0.0, 200.0),
        car_specs=[
            {"pos": (0.0, 0.0, 200.0), "quat": (0.0, 1.0, 0.0, 0.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    neg6_upright = _state_row(
        cars,
        ball_pos=(100.0, 0.0, 200.0),
        car_specs=[
            {"pos": (0.0, 0.0, 200.0), "quat": (1.0, 0.0, 0.0, 0.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    neg6_far = _state_row(
        cars,
        ball_pos=(900.0, 0.0, 200.0),
        car_specs=[
            {"pos": (0.0, 0.0, 200.0), "quat": (0.0, 1.0, 0.0, 0.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    assert _has_bit(_mask_for_row(pos6), "hood_window")
    assert not _has_bit(_mask_for_row(neg6_upright), "hood_window")
    assert not _has_bit(_mask_for_row(neg6_far), "hood_window")

    # bit 7: aerial_dense
    pos7_car = _state_row(
        cars,
        ball_pos=(0.0, 0.0, 200.0),
        car_specs=[
            {"pos": (800.0, 0.0, T["aerial_dense_car_z"] + 20.0)},
            {"pos": (-1000.0, 0.0, 17.0)},
        ],
    )
    pos7_ball = _state_row(
        cars,
        ball_pos=(0.0, 0.0, T["aerial_dense_ball_z"] + 20.0),
        ball_vel=(T["aerial_dense_min_ball_speed"] + 50.0, 0.0, 0.0),
    )
    neg7 = _state_row(
        cars,
        ball_pos=(0.0, 0.0, T["aerial_dense_ball_z"] + 20.0),
        ball_vel=(0.0, 0.0, 0.0),
    )
    assert _has_bit(_mask_for_row(pos7_car), "aerial_dense")
    assert _has_bit(_mask_for_row(pos7_ball), "aerial_dense")
    assert not _has_bit(_mask_for_row(neg7), "aerial_dense")


def test_sample_weights_oversample_and_non_active_zero() -> None:
    cars = 2
    rows = [
        _state_row(
            cars,
            ball_pos=(0.0, 0.0, 500.0),
            ball_vel=(900.0, 0.0, 0.0),  # aerial_dense active
        ),
        _state_row(cars, ball_pos=(0.0, 0.0, 100.0)),  # plain active
        _state_row(cars, ball_pos=(0.0, 0.0, 100.0)),  # kickoff phase -> 0
    ]
    states = np.vstack(rows)
    times = np.array([0.0, 1.0 / 15.0, 2.0 / 15.0])
    phase = np.array([C.PHASE_ACTIVE, C.PHASE_ACTIVE, C.PHASE_KICKOFF], dtype=np.uint8)
    masks = RE.compute_category_masks(states, times, phase, cars, np.array([0, 3]))
    assert _has_bit(int(masks[0]), "aerial_dense")
    overs = RE.default_oversample(3.0)
    assert overs["aerial_dense"] == 3.0
    weights = C.compute_sample_weights(masks, phase, overs)
    assert weights[0] == pytest.approx(3.0)
    assert weights[1] == pytest.approx(1.0)
    assert weights[2] == pytest.approx(0.0)
    # Custom oversample overrides only aerial_dense; defaults preserved.
    assert overs["flip_after_aerial"] == C.DEFAULT_OVERSAMPLE["flip_after_aerial"]


# ---------------------------------------------------------------------------
# RLD1 round-trip, manifest, GLR1, determinism, resume
# ---------------------------------------------------------------------------
def test_build_result_rld1_round_trip(tmp_path: Path) -> None:
    doc = make_synthetic_doc()
    res = _doc_result(doc, oversample_aerial=3.5)
    assert res["num_states"] == 76
    assert res["num_episodes"] == 2
    assert res["episode_offsets"].dtype == np.int64
    assert res["replay_hash"].dtype == np.uint64
    assert res["replay_hash"].shape == (2,)
    assert int(res["replay_hash"][0]) == int(res["replay_hash"][1])
    assert res["sample_weight_base"].dtype == np.float32
    # Non-active phases have zero weight; aerial_dense active gets 3.5.
    assert np.all(res["sample_weight_base"][res["phase"] != C.PHASE_ACTIVE] == 0.0)
    assert np.max(res["sample_weight_base"]) == pytest.approx(3.5)
    # Categories present in active synthetic segment.
    assert res["category_counts"]["air_car_ball_contact"] > 0
    assert res["category_counts"]["flip_after_aerial"] > 0

    out = tmp_path / "one.rld1"
    info = C.write_rld1(
        out,
        states=res["states"],
        time_s=res["time_s"],
        phase=res["phase"],
        category_mask=res["category_mask"],
        sample_weight_base=res["sample_weight_base"],
        episode_offsets=res["episode_offsets"],
        replay_hash=res["replay_hash"],
        meta={"mode": "1v1", "cars_per_env": 2, "num_episodes": res["num_episodes"]},
    )
    arrays, meta = C.load_rld1(out)
    assert meta["cars_per_env"] == 2
    assert np.array_equal(arrays["states"], res["states"])
    assert np.array_equal(arrays["time_s"], res["time_s"])
    assert np.array_equal(arrays["phase"], res["phase"])
    assert np.array_equal(arrays["category_mask"], res["category_mask"])
    assert np.array_equal(arrays["sample_weight_base"], res["sample_weight_base"])
    assert np.array_equal(arrays["episode_offsets"], res["episode_offsets"])
    assert np.array_equal(arrays["replay_hash"], res["replay_hash"])
    assert info["sha256"] == C.sha256_file(out)


def test_cli_manifest_glr_shards_determinism_and_resume(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    docs = [make_synthetic_doc() for _ in range(3)]
    # Slightly vary second/third replays deterministically (time shift not
    # needed; change boost bytes via JSON copy) so hashes differ.
    docs[1]["properties"]["Team0Score"] = 2
    docs[2]["properties"]["Team1Score"] = 1
    for i, doc in enumerate(docs):
        _write_json_doc(in_dir / f"replay_{i:02d}.json", doc)

    out1 = tmp_path / "out1"
    args = [
        "--input",
        str(in_dir / "*.json"),
        "--mode",
        "1v1",
        "--out",
        str(out1),
        "--workers",
        "1",
        "--shard-size",
        "120",
        "--oversample-aerial",
        "2.75",
    ]
    # 120 states per shard with 76 states/replay => 2 shards ([r0,r1], [r2])
    r1 = _run_tool(REPLAY_DATASET_SCRIPT, args)
    assert r1.returncode == 0, r1.stderr
    manifest_path = out1 / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "RLD1-DATASET"
    assert manifest["version"] == 1
    assert manifest["tool"] == "tools/replay_dataset.py"
    assert manifest["tool_version"]
    assert manifest["mode"] == "1v1"
    assert manifest["cars_per_env"] == 2
    assert manifest["floats_per_state"] == C.floats_per_state(2)
    assert manifest["tick_skip"] == 8
    assert manifest["dt"] == pytest.approx(1.0 / 15.0)
    assert manifest["resample_hz"] == pytest.approx(15.0)
    assert manifest["category_names"] == list(C.CATEGORY_NAMES)
    assert manifest["thresholds"] == C.THRESHOLDS
    assert manifest["oversample"]["aerial_dense"] == pytest.approx(2.75)
    assert manifest["oversample_aerial"] == pytest.approx(2.75)
    assert manifest["seed"] == 42
    assert manifest["created_utc"].endswith("Z")
    stats = manifest["stats"]
    assert stats["replays_processed"] == 3
    assert stats["replays_rejected"] == 0
    assert stats["rejection_reasons"] == {}
    assert stats["total_states"] == 3 * 76
    assert stats["total_episodes"] == 3 * 2
    assert stats["category_counts"]["air_car_ball_contact"] > 0
    assert len(manifest["shards"]) == 2
    assert manifest["shards"][0]["file"] == "shards/shard_00000.rld1"
    assert manifest["shards"][1]["file"] == "shards/shard_00001.rld1"
    assert manifest["shards"][0]["num_states"] == 152
    assert manifest["shards"][1]["num_states"] == 76
    assert manifest["shards"][0]["num_episodes"] == 4
    assert manifest["shards"][1]["num_episodes"] == 2
    for shard in manifest["shards"]:
        sp = out1 / shard["file"]
        assert sp.is_file()
        assert sp.stat().st_size == shard["bytes"]
        assert C.sha256_file(sp) == shard["sha256"]
        arrays, meta = C.load_rld1(sp)
        assert arrays["states"].shape[0] == shard["num_states"]
        assert int(arrays["episode_offsets"][-1]) == shard["num_states"]
    expected_content = hashlib.sha256(
        "".join(f"{s['file']}:{s['sha256']}\n" for s in sorted(manifest["shards"], key=lambda x: x["file"])).encode()
    ).hexdigest()
    assert manifest["content_sha256"] == expected_content
    assert manifest["source_inputs"]["arguments"] == [str(in_dir / "*.json")]
    assert manifest["source_inputs"]["selected"] == 3
    assert len(manifest["source_inputs"]["resolved_files"]) == 3
    assert manifest["stats"]["phase_counts"]["active"] == 3 * 31

    # GLR1 export validated by prepare_replays.inspect_glr1 and --inspect CLI.
    assert len(manifest["glr_exports"]) == 1
    glr_entry = manifest["glr_exports"][0]
    glr_path = out1 / glr_entry["file"]
    assert glr_path == out1 / "glr" / "1v1_curated.bin"
    assert glr_path.is_file()
    assert glr_entry["total_states"] > 0
    assert glr_entry["sha256"] == C.sha256_file(glr_path)
    glr_stats = pr.inspect_glr1(glr_path)
    assert glr_stats["total_states"] == glr_entry["total_states"]
    assert glr_stats["cars_per_env"] == 2
    assert glr_stats["bucket_counts"] == glr_entry["bucket_counts"]
    insp = _run_tool(PREPARE_REPLAYS_SCRIPT, ["--inspect", str(glr_path)])
    assert insp.returncode == 0, insp.stderr
    assert "GLR1 Inspect:" in insp.stdout
    assert "cars_per_env=2" in insp.stdout
    assert not (out1 / ".fragments").exists()
    assert not (out1 / ".shard_log.jsonl").exists()
    # progress.jsonl exists and has meta + 3 entries.
    progress_lines = (out1 / "progress.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(progress_lines) == 4

    # Deterministic second run to a different out directory.
    out2 = tmp_path / "out2"
    args2 = [a if a != str(out1) else str(out2) for a in args]
    r2 = _run_tool(REPLAY_DATASET_SCRIPT, args2)
    assert r2.returncode == 0, r2.stderr
    manifest2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2["content_sha256"] == manifest["content_sha256"]
    assert manifest2["shards"] == manifest["shards"]
    assert manifest2["glr_exports"] == manifest["glr_exports"]
    assert (out1 / "shards" / "shard_00000.rld1").read_bytes() == (
        out2 / "shards" / "shard_00000.rld1"
    ).read_bytes()

    # Resume with same inputs is a no-op and keeps manifest unchanged.
    before_bytes = manifest_path.read_bytes()
    r3 = _run_tool(REPLAY_DATASET_SCRIPT, [*args, "--resume"])
    assert r3.returncode == 0, r3.stderr
    assert manifest_path.read_bytes() == before_bytes

    # With --limit 2 the shard split differs deterministically.
    out_lim = tmp_path / "out_lim"
    r_lim = _run_tool(
        REPLAY_DATASET_SCRIPT,
        [*args, "--out", str(out_lim), "--limit", "2", "--no-glr"],
    )
    assert r_lim.returncode == 0, r_lim.stderr
    man_lim = json.loads((out_lim / "manifest.json").read_text(encoding="utf-8"))
    assert man_lim["stats"]["replays_processed"] == 2
    assert man_lim["stats"]["glr_curated_states"] == 0
    assert man_lim["glr_exports"] == []
    assert [s["num_states"] for s in man_lim["shards"]] == [152]


def test_cli_resume_with_new_sorted_input_rebuilds_deterministically(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    docs = [make_synthetic_doc() for _ in range(3)]
    docs[1]["properties"]["Team0Score"] = 2
    docs[2]["properties"]["Team1Score"] = 1
    for i, doc in enumerate(docs):
        _write_json_doc(in_dir / f"replay_{i:02d}.json", doc)

    # Start with only the first two replays recorded, then add a third file
    # that sorts after and resume.
    in2_dir = tmp_path / "inputs2"
    in2_dir.mkdir()
    for i in range(2):
        _write_json_doc(in2_dir / f"replay_{i:02d}.json", docs[i])
    out = tmp_path / "out"
    base_args = [
        "--mode",
        "1v1",
        "--out",
        str(out),
        "--workers",
        "1",
        "--shard-size",
        "120",
    ]
    r1 = _run_tool(REPLAY_DATASET_SCRIPT, ["--input", str(in2_dir / "*.json"), *base_args])
    assert r1.returncode == 0, r1.stderr
    man1 = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man1["stats"]["replays_processed"] == 2
    hash1 = man1["content_sha256"]

    # Add third doc to the original input directory only after initial run:
    _write_json_doc(in_dir / "replay_02.json", docs[2])
    # Copy first two into in_dir with same names for input set of 3.
    _write_json_doc(in_dir / "replay_00.json", docs[0])
    _write_json_doc(in_dir / "replay_01.json", docs[1])
    # First run out used in2_dir; now resume with in_dir (new paths => general
    # rebuild) should process 3 replays deterministically.
    r2 = _run_tool(
        REPLAY_DATASET_SCRIPT,
        ["--input", str(in_dir / "*.json"), *base_args, "--resume"],
    )
    assert r2.returncode == 0, r2.stderr
    man2 = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man2["stats"]["replays_processed"] == 3
    assert man2["stats"]["total_states"] == 228
    assert man2["content_sha256"] != hash1

    # Fresh 3-replay run produces the exact same content hash and shard hashes.
    out_fresh = tmp_path / "out_fresh"
    r3 = _run_tool(
        REPLAY_DATASET_SCRIPT,
        ["--input", str(in_dir / "*.json"), *base_args, "--out", str(out_fresh)],
    )
    assert r3.returncode == 0, r3.stderr
    man3 = json.loads((out_fresh / "manifest.json").read_text(encoding="utf-8"))
    assert man3["content_sha256"] == man2["content_sha256"]
    assert man3["shards"] == man2["shards"]
    assert man3["glr_exports"] == man2["glr_exports"]


def test_cli_auto_resume_from_pending_fragment(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    doc0 = make_synthetic_doc()
    doc1 = make_synthetic_doc()
    doc1["properties"]["Team0Score"] = 2
    _write_json_doc(in_dir / "replay_00.json", doc0)
    _write_json_doc(in_dir / "replay_01.json", doc1)

    out = tmp_path / "out_partial"
    (out / ".fragments").mkdir(parents=True)
    (out / "shards").mkdir(parents=True)
    mode = "1v1"
    cars = 2
    shard_size = 120
    # Build first replay fragment exactly as an interrupted run would.
    result = _doc_result(doc0, oversample_aerial=2.5)
    file_bytes = (in_dir / "replay_00.json").read_bytes()
    replay_hash = int.from_bytes(hashlib.sha256(file_bytes).digest()[:8], "little")
    result["replay_hash_u64"] = replay_hash
    result["replay_hash"] = np.full_like(result["replay_hash"], np.uint64(replay_hash))
    frag_rel = f".fragments/000000_{replay_hash:016x}.rld1"
    C.write_rld1(
        out / frag_rel,
        states=result["states"],
        time_s=result["time_s"],
        phase=result["phase"],
        category_mask=result["category_mask"],
        sample_weight_base=result["sample_weight_base"],
        episode_offsets=result["episode_offsets"],
        replay_hash=result["replay_hash"],
        meta={
            "mode": mode,
            "cars_per_env": cars,
            "floats_per_state": C.floats_per_state(cars),
            "tick_skip": 8,
            "num_episodes": result["num_episodes"],
        },
    )
    cfg = {
        "mode": mode,
        "cars_per_env": cars,
        "floats_per_state": C.floats_per_state(cars),
        "tick_skip": 8,
        "pause_gap_s": 1.0,
        "oversample_aerial": 2.5,
        "shard_size": shard_size,
        "min_duration_s": 1.0,
        "format_version": 1,
    }
    st = (in_dir / "replay_00.json").stat()
    rec = {
        "status": "ok",
        "path": str((in_dir / "replay_00.json").resolve()),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "replay_hash": replay_hash,
        "num_states": result["num_states"],
        "num_episodes": result["num_episodes"],
        "phase_counts": result["phase_counts"],
        "category_counts": result["category_counts"],
        "fragment": frag_rel,
    }
    progress_lines = [
        json.dumps({"status": "meta", "config": cfg, "tool": "tools/replay_dataset.py"}),
        json.dumps(rec),
    ]
    (out / "progress.jsonl").write_text("\n".join(progress_lines) + "\n", encoding="utf-8")

    # Automatic resume (no --resume flag): partial progress.jsonl, no manifest.
    args = [
        "--input",
        str(in_dir / "*.json"),
        "--mode",
        mode,
        "--out",
        str(out),
        "--workers",
        "1",
        "--shard-size",
        str(shard_size),
    ]
    r = _run_tool(REPLAY_DATASET_SCRIPT, args)
    assert r.returncode == 0, r.stderr
    man_resumed = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man_resumed["stats"]["replays_processed"] == 2
    assert man_resumed["stats"]["total_states"] == 152

    out_fresh = tmp_path / "out_fresh"
    r2 = _run_tool(REPLAY_DATASET_SCRIPT, [*args, "--out", str(out_fresh)])
    assert r2.returncode == 0, r2.stderr
    man_fresh = json.loads((out_fresh / "manifest.json").read_text(encoding="utf-8"))
    assert man_resumed["content_sha256"] == man_fresh["content_sha256"]
    assert man_resumed["shards"] == man_fresh["shards"]
    assert man_resumed["glr_exports"] == man_fresh["glr_exports"]


def test_cli_auto_resume_from_committed_prefix_shard(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    doc0 = make_synthetic_doc()
    doc1 = make_synthetic_doc()
    doc1["properties"]["Team0Score"] = 2
    p0 = in_dir / "replay_00.json"
    p1 = in_dir / "replay_01.json"
    _write_json_doc(p0, doc0)
    _write_json_doc(p1, doc1)

    out = tmp_path / "out_partial"
    (out / "shards").mkdir(parents=True)
    mode = "1v1"
    cars = 2
    shard_size = 50  # 76 states/replay -> one shard per replay
    result = _doc_result(doc0, oversample_aerial=2.5)
    file_bytes = p0.read_bytes()
    replay_hash = int.from_bytes(hashlib.sha256(file_bytes).digest()[:8], "little")
    result["replay_hash_u64"] = replay_hash
    result["replay_hash"] = np.full_like(result["replay_hash"], np.uint64(replay_hash))
    shard_info = C.write_rld1(
        out / "shards" / "shard_00000.rld1",
        states=result["states"],
        time_s=result["time_s"],
        phase=result["phase"],
        category_mask=result["category_mask"],
        sample_weight_base=result["sample_weight_base"],
        episode_offsets=result["episode_offsets"],
        replay_hash=result["replay_hash"],
        meta={
            "format": "RLD1",
            "mode": mode,
            "cars_per_env": cars,
            "floats_per_state": C.floats_per_state(cars),
            "tick_skip": 8,
            "num_episodes": result["num_episodes"],
        },
    )
    shard_entry = {
        "file": "shards/shard_00000.rld1",
        "num_states": result["num_states"],
        "num_episodes": result["num_episodes"],
        "sha256": shard_info["sha256"],
        "bytes": shard_info["bytes"],
    }
    key0 = str(p0.resolve())
    mapping = {
        "path": key0,
        "shard": "shards/shard_00000.rld1",
        "shard_state_start": 0,
        "shard_state_end": result["num_states"],
        "shard_episode_start": 0,
        "shard_episode_end": result["num_episodes"],
    }
    cfg = {
        "mode": mode,
        "cars_per_env": cars,
        "floats_per_state": C.floats_per_state(cars),
        "tick_skip": 8,
        "pause_gap_s": 1.0,
        "oversample_aerial": 2.5,
        "shard_size": shard_size,
        "min_duration_s": 1.0,
        "format_version": 1,
    }
    st = p0.stat()
    rec = {
        "status": "ok",
        "path": key0,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "replay_hash": replay_hash,
        "num_states": result["num_states"],
        "num_episodes": result["num_episodes"],
        "phase_counts": result["phase_counts"],
        "category_counts": result["category_counts"],
        **{k: v for k, v in mapping.items() if k not in ("path", "shard")},
        "shard": "shards/shard_00000.rld1",
    }
    (out / "progress.jsonl").write_text(
        json.dumps({"status": "meta", "config": cfg})
        + "\n"
        + json.dumps(rec)
        + "\n",
        encoding="utf-8",
    )
    (out / ".shard_log.jsonl").write_text(
        json.dumps({"shard": shard_entry, "replays": [mapping]}) + "\n",
        encoding="utf-8",
    )
    args = [
        "--input",
        str(in_dir / "*.json"),
        "--mode",
        mode,
        "--out",
        str(out),
        "--workers",
        "1",
        "--shard-size",
        str(shard_size),
    ]
    r = _run_tool(REPLAY_DATASET_SCRIPT, args)
    assert r.returncode == 0, r.stderr
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["stats"]["replays_processed"] == 2
    assert [s["num_states"] for s in man["shards"]] == [76, 76]
    out_fresh = tmp_path / "out_fresh"
    r2 = _run_tool(REPLAY_DATASET_SCRIPT, [*args, "--out", str(out_fresh)])
    assert r2.returncode == 0, r2.stderr
    man_fresh = json.loads((out_fresh / "manifest.json").read_text(encoding="utf-8"))
    assert man["content_sha256"] == man_fresh["content_sha256"]
    assert man["shards"] == man_fresh["shards"]


def test_cli_rejected_replays_stats_and_bad_mode(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    good = make_synthetic_doc()
    _write_json_doc(in_dir / "a_good.json", good)
    _write_json_doc(in_dir / "b_wrong_mode.json", make_synthetic_doc(team_size=3))
    _write_json_doc(
        in_dir / "c_non_soccar.json", make_synthetic_doc(game_type="TAGame.Replay_Hoops_TA")
    )
    (in_dir / "d_corrupt.json").write_text("{broken", encoding="utf-8")
    out = tmp_path / "out"
    res = _run_tool(
        REPLAY_DATASET_SCRIPT,
        [
            "--input",
            str(in_dir),
            "--mode",
            "1v1",
            "--out",
            str(out),
            "--workers",
            "2",
        ],
    )
    assert res.returncode == 0, res.stderr
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    stats = man["stats"]
    assert stats["replays_processed"] == 1
    assert stats["replays_rejected"] == 3
    assert stats["rejection_reasons"]["mode_mismatch"] == 1
    assert stats["rejection_reasons"]["unsupported_game_type"] == 1
    assert stats["rejection_reasons"]["invalid_json"] == 1
    assert len(stats["rejected"]) == 3
    assert stats["total_states"] == 76
    assert len(man["shards"]) == 1


# ---------------------------------------------------------------------------
# Optional integration test with local real replays (skipped gracefully)
# ---------------------------------------------------------------------------
def test_real_replays_integration_if_available(tmp_path: Path) -> None:
    replay_dir = REPO_ROOT / "build" / "data" / "replays_1v1"
    default_rrrocket = Path(
        r"C:\Users\Choosen\AppData\Local\Temp\opencode\rrrocket"
        r"\rrrocket-0.11.9-x86_64-pc-windows-msvc\rrrocket.exe"
    )
    rrrocket = os.environ.get("RRROCKET")
    if not rrrocket and default_rrrocket.is_file():
        rrrocket = str(default_rrrocket)
    replays = sorted(replay_dir.glob("*.replay")) if replay_dir.is_dir() else []
    if not rrrocket or not Path(rrrocket).is_file() or len(replays) < 2:
        pytest.skip("local replays or rrrocket unavailable")

    out1 = tmp_path / "real_out1"
    out2 = tmp_path / "real_out2"
    env = {"RRROCKET": str(rrrocket)}
    base = [
        "--input",
        str(replay_dir / "*.replay"),
        "--mode",
        "1v1",
        "--limit",
        "2",
        "--workers",
        "1",
        "--shard-size",
        "100000",
    ]
    r1 = _run_tool(REPLAY_DATASET_SCRIPT, [*base, "--out", str(out1)], env=env)
    assert r1.returncode == 0, r1.stderr
    man1 = json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))
    assert man1["stats"]["replays_processed"] >= 1
    assert man1["stats"]["total_states"] > 0
    for shard in man1["shards"]:
        arrays, meta = C.load_rld1(out1 / shard["file"])
        assert arrays["states"].shape[0] > 0
        assert meta["cars_per_env"] == 2
    glr = man1["glr_exports"][0]
    glr_path = out1 / glr["file"]
    assert glr_path.is_file()
    stats = pr.inspect_glr1(glr_path)
    assert stats["total_states"] == glr["total_states"]

    r2 = _run_tool(REPLAY_DATASET_SCRIPT, [*base, "--out", str(out2)], env=env)
    assert r2.returncode == 0, r2.stderr
    man2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
    assert man1["content_sha256"] == man2["content_sha256"]
    assert man1["shards"] == man2["shards"]
