"""Black-box acceptance and regression tests for tools/prepare_replays.py and tools/supervisor.py."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
PREPARE_REPLAYS_SCRIPT = TOOLS_DIR / "prepare_replays.py"
SUPERVISOR_SCRIPT = TOOLS_DIR / "supervisor.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import prepare_replays  # noqa: E402
import supervisor  # noqa: E402

HEADER_STRUCT = struct.Struct("<4s4I5I5II")
HEADER_SIZE = 64
BALL_FLOATS = 9
CAR_FLOATS = 14
BUCKET_NAMES = ("ground", "aerial", "wall", "save", "pre_goal")


def _run_tool(script: Path, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )


def _unpack_glr1_header(raw: bytes) -> dict:
    assert len(raw) >= HEADER_SIZE
    unpacked = HEADER_STRUCT.unpack_from(raw, 0)
    return {
        "magic": unpacked[0],
        "version": unpacked[1],
        "cars_per_env": unpacked[2],
        "total_states": unpacked[3],
        "floats_per_state": unpacked[4],
        "bucket_offsets": list(unpacked[5:10]),
        "bucket_counts": list(unpacked[10:15]),
        "reserved": unpacked[15],
    }


def _make_state_row(
    cars_per_env: int,
    ball_pos: tuple[float, float, float],
    ball_vel: tuple[float, float, float],
    car_specs: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float], float]],
) -> np.ndarray:
    assert len(car_specs) == cars_per_env
    row = np.zeros(BALL_FLOATS + cars_per_env * CAR_FLOATS, dtype=np.float32)
    row[0:3] = ball_pos
    row[3:6] = ball_vel
    row[6:9] = (0.0, 0.0, 0.0)
    for c, (cpos, cvel, quat, boost) in enumerate(car_specs):
        base = BALL_FLOATS + c * CAR_FLOATS
        row[base : base + 3] = cpos
        row[base + 3 : base + 6] = cvel
        row[base + 6 : base + 10] = quat
        row[base + 10 : base + 13] = (0.0, 0.0, 0.0)
        row[base + 13] = boost
    return row


def _canonical_five_bucket_rows(cars_per_env: int) -> np.ndarray:
    """Create 5 valid states covering ground, aerial, wall, save, and pre_goal."""
    assert cars_per_env >= 2

    def pad_cars(
        primary: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float], float]]
    ) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float], float]]:
        specs = list(primary)
        while len(specs) < cars_per_env:
            c = len(specs)
            team = c & 1
            cy = -1200.0 if team == 0 else 1200.0
            specs.append(((500.0 * (c - 1), cy, 17.0), (100.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 40.0))
        return specs

    # 1. pre_goal (ball deep in +Y attack zone moving toward +Y goal, defender far out of save zone)
    pre_goal = _make_state_row(
        cars_per_env,
        ball_pos=(0.0, 4400.0, 200.0),
        ball_vel=(0.0, 1200.0, 0.0),
        car_specs=pad_cars([
            ((0.0, 4000.0, 17.0), (0.0, 1400.0, 0.0), (2.0, 0.0, 0.0, 0.0), 70.0),  # unnormalized quat -> normalized
            ((-2600.0, 1000.0, 17.0), (0.0, 200.0, 0.0), (1.0, 0.0, 0.0, 0.0), 30.0),
        ]),
    )

    # 2. save (ball heading fast toward +Y goal, Orange defender c=1 in save position)
    save = _make_state_row(
        cars_per_env,
        ball_pos=(0.0, 3000.0, 300.0),
        ball_vel=(0.0, 1500.0, 0.0),
        car_specs=pad_cars([
            ((0.0, 1500.0, 17.0), (0.0, 1000.0, 0.0), (1.0, 0.0, 0.0, 0.0), 50.0),
            ((0.0, 4100.0, 17.0), (0.0, -400.0, 0.0), (0.0, 0.0, 0.0, 3.0), 80.0),
        ]),
    )

    # 3. wall (ball & car on side wall)
    wall = _make_state_row(
        cars_per_env,
        ball_pos=(3800.0, 0.0, 500.0),
        ball_vel=(0.0, 300.0, 0.0),
        car_specs=pad_cars([
            ((4050.0, -200.0, 450.0), (0.0, 800.0, 0.0), (1.0, 1.0, 0.0, 0.0), 60.0),
            ((-1000.0, 1000.0, 17.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 40.0),
        ]),
    )

    # 4. aerial (ball and cars high in midfield)
    aerial = _make_state_row(
        cars_per_env,
        ball_pos=(0.0, 0.0, 950.0),
        ball_vel=(100.0, 200.0, 100.0),
        car_specs=pad_cars([
            ((200.0, -300.0, 650.0), (0.0, 600.0, 200.0), (1.0, 0.0, 0.0, 0.0), 90.0),
            ((-200.0, 300.0, 600.0), (0.0, -600.0, 200.0), (1.0, 0.0, 0.0, 0.0), 85.0),
        ]),
    )

    # 5. ground (low ball, cars on ground)
    ground = _make_state_row(
        cars_per_env,
        ball_pos=(100.0, -100.0, 93.15),
        ball_vel=(50.0, 150.0, 0.0),
        car_specs=pad_cars([
            ((0.0, -700.0, 17.0), (0.0, 500.0, 0.0), (1.0, 0.0, 0.0, 0.0), 45.0),
            ((0.0, 700.0, 17.0), (0.0, -500.0, 0.0), (0.0, 0.0, 0.0, 1.0), 45.0),
        ]),
    )

    return np.vstack([pre_goal, save, wall, aerial, ground]).astype(np.float32)


# ---------------------------------------------------------------------------
# tools/prepare_replays.py tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expected_cars"),
    [
        ("1v0", 1),
        ("1v1", 2),
        ("2v2", 4),
        ("3v3", 6),
    ],
)
def test_prepare_replays_synthetic_bin_all_modes(tmp_path: Path, mode: str, expected_cars: int) -> None:
    out_a = tmp_path / f"synth_{mode}_a.bin"
    out_b = tmp_path / f"synth_{mode}_b.bin"
    count = 50
    expected_fps = BALL_FLOATS + CAR_FLOATS * expected_cars

    res_a = _run_tool(
        PREPARE_REPLAYS_SCRIPT,
        ["--generate-synthetic", str(count), "--mode", mode, "--seed", "1234", "--output", str(out_a)],
    )
    assert res_a.returncode == 0, res_a.stderr
    res_b = _run_tool(
        PREPARE_REPLAYS_SCRIPT,
        ["--generate-synthetic", str(count), "--mode", mode, "--seed", "1234", "--output", str(out_b)],
    )
    assert res_b.returncode == 0, res_b.stderr

    raw_a = out_a.read_bytes()
    raw_b = out_b.read_bytes()
    assert raw_a == raw_b  # deterministic with --seed

    hdr = _unpack_glr1_header(raw_a)
    assert hdr["magic"] == b"GLR1"
    assert hdr["version"] == 1
    assert hdr["cars_per_env"] == expected_cars
    assert hdr["total_states"] == count
    assert hdr["floats_per_state"] == expected_fps
    assert hdr["reserved"] == 0

    assert sum(hdr["bucket_counts"]) == count
    assert all(cnt > 0 for cnt in hdr["bucket_counts"]), f"Empty bucket in {mode}: {hdr['bucket_counts']}"
    running = 0
    for off, cnt in zip(hdr["bucket_offsets"], hdr["bucket_counts"]):
        assert off == running
        running += cnt

    expected_bytes = HEADER_SIZE + count * expected_fps * 4
    assert len(raw_a) == expected_bytes

    payload = np.frombuffer(raw_a, dtype="<f4", offset=HEADER_SIZE).reshape(count, expected_fps)
    assert np.all(np.isfinite(payload))

    for c in range(expected_cars):
        q_start = BALL_FLOATS + c * CAR_FLOATS + 6
        norms = np.linalg.norm(payload[:, q_start : q_start + 4], axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)


def test_prepare_replays_inspect_cli(tmp_path: Path) -> None:
    bin_path = tmp_path / "inspect_test.bin"
    gen = _run_tool(
        PREPARE_REPLAYS_SCRIPT,
        ["--generate-synthetic", "25", "--mode", "2v2", "--seed", "77", "--output", str(bin_path)],
    )
    assert gen.returncode == 0, gen.stderr

    insp = _run_tool(PREPARE_REPLAYS_SCRIPT, ["--inspect", str(bin_path)])
    assert insp.returncode == 0, insp.stderr
    assert "GLR1 Inspect:" in insp.stdout
    assert "version=1" in insp.stdout
    assert "cars_per_env=4" in insp.stdout
    assert "total_states=25" in insp.stdout
    assert "floats_per_state=65" in insp.stdout
    assert "max_quat_norm_error=" in insp.stdout
    for bname in BUCKET_NAMES:
        assert bname in insp.stdout

    bad_path = tmp_path / "bad.bin"
    bad_path.write_bytes(b"BAD!" + b"\x00" * 60)
    bad_insp = _run_tool(PREPARE_REPLAYS_SCRIPT, ["--inspect", str(bad_path)])
    assert bad_insp.returncode != 0


def test_prepare_replays_npy_conversion_buckets_and_nan_rejection(tmp_path: Path) -> None:
    cars_per_env = 2
    valid_rows = _canonical_five_bucket_rows(cars_per_env)
    nan_row = valid_rows[0].copy()
    nan_row[1] = np.nan
    inf_row = valid_rows[1].copy()
    inf_row[BALL_FLOATS + 3] = np.inf
    combined = np.vstack([valid_rows, nan_row[None, :], inf_row[None, :]])

    npy_path = tmp_path / "states_1v1.npy"
    out_bin = tmp_path / "converted_1v1.bin"
    np.save(npy_path, combined)

    res = _run_tool(
        PREPARE_REPLAYS_SCRIPT,
        ["--input", str(npy_path), "--output", str(out_bin), "--mode", "1v1"],
    )
    assert res.returncode == 0, res.stderr
    assert "dropping 2 non-finite state row(s)" in res.stderr

    raw = out_bin.read_bytes()
    hdr = _unpack_glr1_header(raw)
    assert hdr["magic"] == b"GLR1"
    assert hdr["cars_per_env"] == 2
    assert hdr["total_states"] == 5
    assert hdr["bucket_counts"] == [1, 1, 1, 1, 1]
    assert hdr["bucket_offsets"] == [0, 1, 2, 3, 4]
    assert len(raw) == HEADER_SIZE + 5 * (BALL_FLOATS + 2 * CAR_FLOATS) * 4

    stats = prepare_replays.inspect_glr1(out_bin)
    assert stats["max_quat_norm_error"] < 1e-5


def test_prepare_replays_npz_ball_cars_conversion_and_nan_rejection(tmp_path: Path) -> None:
    cars_per_env = 4
    valid_rows = _canonical_five_bucket_rows(cars_per_env)
    nan_row = valid_rows[2].copy()
    nan_row[BALL_FLOATS + CAR_FLOATS + 2] = np.nan
    all_rows = np.vstack([valid_rows, nan_row[None, :]])

    ball = all_rows[:, :BALL_FLOATS]
    cars = all_rows[:, BALL_FLOATS:].reshape(all_rows.shape[0], cars_per_env, CAR_FLOATS)

    npz_path = tmp_path / "dataset_2v2.npz"
    out_bin = tmp_path / "converted_2v2.bin"
    np.savez(npz_path, ball=ball, cars=cars)

    res = _run_tool(
        PREPARE_REPLAYS_SCRIPT,
        ["--input", str(npz_path), "--output", str(out_bin), "--mode", "2v2"],
    )
    assert res.returncode == 0, res.stderr
    assert "dropping 1 non-finite state row(s)" in res.stderr

    hdr = _unpack_glr1_header(out_bin.read_bytes())
    assert hdr["magic"] == b"GLR1"
    assert hdr["version"] == 1
    assert hdr["cars_per_env"] == 4
    assert hdr["total_states"] == 5
    assert hdr["floats_per_state"] == 65
    assert hdr["bucket_counts"] == [1, 1, 1, 1, 1]


def test_prepare_replays_rrrocket_extract_states_teams_quat_and_boost() -> None:
    objects = ["Core.Object", "Archetypes.Ball.Ball_Default", "Archetypes.Car.Car_Default"]
    doc = {
        "game_type": "TAGame.Replay_Soccar_TA",
        "objects": objects,
        "network_frames": {
            "frames": [
                {
                    "time": 4.0,
                    "new_actors": [
                        {
                            "actor_id": 0,
                            "object_id": 1,
                            "initial_trajectory": {
                                "location": {"x": 0.0, "y": 0.0, "z": 93.0},
                                "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                            },
                        },
                        {
                            "actor_id": 1,
                            "object_id": 2,
                            "initial_trajectory": {
                                "location": {"x": -256.0, "y": -3840.0, "z": 17.0}
                            },
                        },
                        {
                            "actor_id": 2,
                            "object_id": 2,
                            "initial_trajectory": {
                                "location": {"x": 256.0, "y": 3840.0, "z": 17.0}
                            },
                        },
                    ],
                    "updated_actors": [
                        {
                            "actor_id": 0,
                            "attribute": {
                                "RigidBody": {
                                    "location": {"x": 10.0, "y": 20.0, "z": 100.0},
                                    "linear_velocity": {"x": 1.0, "y": 2.0, "z": 3.0},
                                    "angular_velocity": {"x": 0.1, "y": 0.2, "z": 0.3},
                                }
                            },
                        },
                        {
                            "actor_id": 1,
                            "attribute": {
                                "TeamPaint": {"team": 1},
                                "RigidBody": {
                                    "location": {"x": -256.0, "y": -3840.0, "z": 17.0},
                                    "linear_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                                    "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                                },
                                "Byte": 255,
                            },
                        },
                        {
                            "actor_id": 2,
                            "attribute": {
                                "TeamPaint": {"team": 0},
                                "RigidBody": {
                                    "location": {"x": 256.0, "y": 3840.0, "z": 17.0},
                                    "linear_velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                                    "rotation": {
                                        "x": 0.0,
                                        "y": 0.0,
                                        "z": 0.7071068,
                                        "w": 0.7071068,
                                    },
                                },
                                "Byte": 128,
                            },
                        },
                    ],
                },
                {
                    "time": 4.033,
                    "updated_actors": [
                        {
                            "actor_id": 0,
                            "attribute": {
                                "RigidBody": {"location": {"x": 11.0, "y": 21.0, "z": 101.0}}
                            },
                        },
                        {"actor_id": 1, "attribute": {"Byte": 0}},
                    ],
                },
            ]
        },
    }

    states = prepare_replays.rrrocket_extract_states(doc, 2)
    assert states.shape == (2, BALL_FLOATS + 2 * CAR_FLOATS)
    assert np.allclose(states[0, 0:3], [10.0, 20.0, 100.0])
    assert np.allclose(states[0, 3:6], [1.0, 2.0, 3.0])
    assert np.allclose(states[0, 6:9], [0.1, 0.2, 0.3])

    car0 = BALL_FLOATS
    car1 = BALL_FLOATS + CAR_FLOATS
    # Car slots are team-ordered: slot 0 = team 0 (actor 2), slot 1 = team 1 (actor 1).
    assert np.allclose(states[0, car0 : car0 + 3], [256.0, 3840.0, 17.0])
    assert np.allclose(states[0, car0 + 6 : car0 + 10], [0.7071068, 0.0, 0.0, 0.7071068], atol=1e-5)
    assert states[0, car0 + 13] == pytest.approx(128.0 * 100.0 / 255.0, abs=1e-3)
    assert np.allclose(states[0, car1 : car1 + 3], [-256.0, -3840.0, 17.0])
    assert np.allclose(states[0, car1 + 6 : car1 + 10], [1.0, 0.0, 0.0, 0.0])
    assert states[0, car1 + 13] == pytest.approx(100.0)

    # Frame 1 carries forward untouched RB fields and updates boost/location.
    assert np.allclose(states[1, 0:3], [11.0, 21.0, 101.0])
    assert np.allclose(states[1, 3:9], [1.0, 2.0, 3.0, 0.1, 0.2, 0.3])
    assert states[1, car1 + 13] == pytest.approx(0.0)
    assert np.allclose(states[1, car0 + 6 : car0 + 10], [0.7071068, 0.0, 0.0, 0.7071068], atol=1e-5)


# ---------------------------------------------------------------------------
# tools/supervisor.py tests
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def test_supervisor_guardrails_cooldown_max_deltas_step_cap_nan_and_bounds() -> None:
    cfg = supervisor.default_dynamic_config()
    cfg["ppo"]["lr"] = 3e-4
    cfg["ppo"]["ent_coef"] = 0.02
    cfg["self_play"]["chance"] = 0.0

    # 1. Cooldown enforcement
    _, applied_cd, rejected_cd, blocked = supervisor.apply_guardrails(
        cfg,
        {"ppo.lr": 2.5e-4},
        latest_update=15,
        last_edit_update=10,
        cooldown_updates=10,
    )
    assert blocked is True
    assert applied_cd == {}
    assert "cooldown_active" in rejected_cd["ppo.lr"]

    # 2. Max-2-delta cap + +-25% step cap + NaN/Inf/unknown rejection + zero-activation step
    proposed = {
        "ppo.lr": float("nan"),
        "ppo.ent_coef": float("inf"),
        "unknown.param": 1.0,
        "ppo.clip_range": 0.99,  # current 0.2 -> +25% = 0.25 (schema max is 0.5)
        "self_play.chance": 0.90,  # current 0.0 -> capped at ZERO_ACTIVATION_STEP (0.05)
        "reward_weights.save_boost": 0.5,  # exceeds max_deltas=2
        "mutator_weights.aerial": 0.5,  # exceeds max_deltas=2
    }
    new_cfg, applied, rejected, blocked2 = supervisor.apply_guardrails(
        cfg,
        proposed,
        latest_update=20,
        last_edit_update=10,
        cooldown_updates=10,
        max_deltas=2,
        max_rel_step=0.25,
    )
    assert blocked2 is False
    assert set(applied.keys()) == {"ppo.clip_range", "self_play.chance"}
    assert math.isclose(applied["ppo.clip_range"], 0.25, rel_tol=1e-6)
    assert math.isclose(applied["self_play.chance"], 0.05, rel_tol=1e-6)
    assert new_cfg["version"] == cfg["version"] + 1
    assert rejected["ppo.lr"] == "non_finite_or_invalid"
    assert rejected["ppo.ent_coef"] == "non_finite_or_invalid"
    assert rejected["unknown.param"] == "unknown_parameter"
    assert "max_deltas_exceeded" in rejected["reward_weights.save_boost"]
    assert "max_deltas_exceeded" in rejected["mutator_weights.aerial"]

    # 3. Negative +-25% step cap check
    _, applied_down, _, _ = supervisor.apply_guardrails(
        cfg,
        {"ppo.lr": 1e-6},
        latest_update=20,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=2,
        max_rel_step=0.25,
    )
    assert math.isclose(applied_down["ppo.lr"], 3e-4 * 0.75, rel_tol=1e-6)

    # 4. Strict parameter bounds clamping
    dirty_cfg = {
        "version": 0,
        "mutator_weights": {k: 0.0 for k in cfg["mutator_weights"]},
        "reward_weights": {
            "goal": -5.0,
            "concede_scale": -999.0,
            "team_spirit": 5.0,
            "opponent_scale": -1.0,
            "zero_sum": 1,
        },
        "ppo": {
            "lr": 10.0,
            "ent_coef": -1.0,
            "gamma": 1.5,
            "gae_lambda": 0.1,
            "clip_range": 2.0,
            "epochs": 99,
            "minibatch_size": 8,
            "vf_coef": float("nan"),
        },
        "self_play": {
            "chance": 3.0,
            "snapshot_interval": 10,
            "timeout_seconds": 0.1,
            "no_touch_timeout": 999.0,
        },
    }
    clamped = supervisor.clamp_config(dirty_cfg)
    assert clamped["version"] == 1
    assert clamped["mutator_weights"]["kickoff"] == 1.0  # all-zero fallback
    assert clamped["reward_weights"]["goal"] == 0.0
    assert clamped["reward_weights"]["concede_scale"] == -10.0
    assert clamped["reward_weights"]["team_spirit"] == 1.0
    assert clamped["reward_weights"]["opponent_scale"] == 0.0
    assert clamped["reward_weights"]["zero_sum"] is True
    assert clamped["ppo"]["lr"] == 1e-2
    assert clamped["ppo"]["ent_coef"] == 0.0
    assert clamped["ppo"]["gamma"] == 0.9999
    assert clamped["ppo"]["gae_lambda"] == 0.50
    assert clamped["ppo"]["clip_range"] == 0.5
    assert clamped["ppo"]["epochs"] == 16
    assert clamped["ppo"]["minibatch_size"] == 64
    assert clamped["ppo"]["vf_coef"] == 0.5  # invalid NaN kept at default
    assert clamped["self_play"]["chance"] == 1.0
    assert clamped["self_play"]["snapshot_interval"] == 1000
    assert clamped["self_play"]["timeout_seconds"] == 2.0
    assert clamped["self_play"]["no_touch_timeout"] == 120.0


@pytest.mark.parametrize("flag_args", [["--mode", "dry-run", "--once"], ["--dry-run", "--once"]])
def test_supervisor_dry_run_does_not_mutate_config_and_records_decisions(
    tmp_path: Path, flag_args: list[str]
) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    config_path = tmp_path / "config.json"
    log_path = tmp_path / "decision_log.md"
    save_dir = tmp_path / "ckpt"
    save_dir.mkdir()

    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)
    original_config_bytes = config_path.read_bytes()

    _write_jsonl(
        metrics_path,
        [
            {
                "update": 10,
                "elo": 1050.0,
                "approx_kl": 0.08,  # triggers lr reduction
                "entropy": 0.10,  # triggers ent_coef increase
                "explained_variance": 0.5,
                "nan_count": 0,
            }
        ],
    )

    res = _run_tool(
        SUPERVISOR_SCRIPT,
        [
            "--metrics",
            str(metrics_path),
            "--config",
            str(config_path),
            "--log",
            str(log_path),
            "--save-dir",
            str(save_dir),
            *flag_args,
        ],
    )
    assert res.returncode == 0, res.stderr
    decision = json.loads(res.stdout.strip().splitlines()[-1])
    assert decision["dry_run"] is True
    assert decision["action"] == "edit"
    assert "ppo.lr" in decision["applied_deltas"]
    assert "ppo.ent_coef" in decision["applied_deltas"]

    # config.json must remain byte-for-byte untouched; rollback_state.json not written
    assert config_path.read_bytes() == original_config_bytes
    assert not (save_dir / "rollback_state.json").exists()
    assert not (save_dir / "rollback_request.json").exists()

    log_text = log_path.read_text(encoding="utf-8")
    assert "[DRY-RUN] action=edit update=10" in log_text
    assert "Applied Deltas:" in log_text


def test_supervisor_auto_rollback_on_elo_drop(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    config_path = tmp_path / "config.json"
    log_path = tmp_path / "decision_log.md"
    save_dir = tmp_path / "save"
    save_dir.mkdir()

    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)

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
        "--cooldown-updates",
        "5",
        "--rollback-elo-drop",
        "15.0",
        "--once",
    ]

    # Step 1: update=10 triggers rule edit (lr reduced by 20%)
    rows = [
        {
            "update": 10,
            "elo": 1100.0,
            "approx_kl": 0.08,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
        }
    ]
    _write_jsonl(metrics_path, rows)
    r1 = _run_tool(SUPERVISOR_SCRIPT, base_args)
    assert r1.returncode == 0, r1.stderr
    d1 = json.loads(r1.stdout.strip().splitlines()[-1])
    assert d1["action"] == "edit"
    edited_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert edited_cfg["version"] == 2
    assert math.isclose(edited_cfg["ppo"]["lr"], initial_cfg["ppo"]["lr"] * 0.80, rel_tol=1e-6)

    # Step 2: ELO drops by 20 (>= 15.0) at update=11 -> triggers auto-rollback #1
    rows.append(
        {
            "update": 11,
            "elo": 1080.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
        }
    )
    _write_jsonl(metrics_path, rows)
    r2 = _run_tool(SUPERVISOR_SCRIPT, base_args)
    assert r2.returncode == 0, r2.stderr
    d2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert d2["action"] == "rollback"
    assert d2["rolled_back"] is True

    restored_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert restored_cfg == initial_cfg

    rb_req_path = save_dir / "rollback_request.json"
    assert rb_req_path.exists()
    rb_req = json.loads(rb_req_path.read_text(encoding="utf-8"))
    assert rb_req["target"] == "best"
    assert rb_req["request_id"] == 1
    assert "elo dropped" in rb_req["reason"]

    rb_state = json.loads((save_dir / "rollback_state.json").read_text(encoding="utf-8"))
    assert rb_state["next_request_id"] == 2
    assert rb_state["rollback_count"] == 1
    assert rb_state["pending_evaluation"] is False
    assert rb_state["prev_config"] is None
    assert rb_state["last_rollback_update"] == 11

    log_text = log_path.read_text(encoding="utf-8")
    assert "action=rollback update=11" in log_text
    assert "Rollback Reason:" in log_text

    # Step 3: Subsequent edit after cooldown (update=20) then second ELO drop (update=21) -> request_id == 2
    rows.append(
        {
            "update": 20,
            "elo": 1105.0,
            "approx_kl": 0.07,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
        }
    )
    _write_jsonl(metrics_path, rows)
    r3 = _run_tool(SUPERVISOR_SCRIPT, base_args)
    assert r3.returncode == 0, r3.stderr
    assert json.loads(r3.stdout.strip().splitlines()[-1])["action"] == "edit"

    rows.append(
        {
            "update": 21,
            "elo": 1085.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
        }
    )
    _write_jsonl(metrics_path, rows)
    r4 = _run_tool(SUPERVISOR_SCRIPT, base_args)
    assert r4.returncode == 0, r4.stderr
    d4 = json.loads(r4.stdout.strip().splitlines()[-1])
    assert d4["action"] == "rollback"
    rb_req2 = json.loads(rb_req_path.read_text(encoding="utf-8"))
    assert rb_req2["target"] == "best"
    assert rb_req2["request_id"] == 2
    rb_state2 = json.loads((save_dir / "rollback_state.json").read_text(encoding="utf-8"))
    assert rb_state2["next_request_id"] == 3
    assert rb_state2["rollback_count"] == 2


def test_supervisor_auto_rollback_on_nan_count(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    config_path = tmp_path / "config.json"
    log_path = tmp_path / "decision_log.md"
    save_dir = tmp_path / "save"
    save_dir.mkdir()

    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)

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

    # Step 1: Rule edit at update=10
    rows = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.09,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
        }
    ]
    _write_jsonl(metrics_path, rows)
    r1 = _run_tool(SUPERVISOR_SCRIPT, base_args)
    assert r1.returncode == 0, r1.stderr
    assert json.loads(r1.stdout.strip().splitlines()[-1])["action"] == "edit"
    assert json.loads(config_path.read_text(encoding="utf-8"))["version"] == 2

    # Step 2: nan_count > 0 at update=11 (even with higher ELO) triggers immediate rollback
    rows.append(
        {
            "update": 11,
            "elo": 1010.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 3,
        }
    )
    _write_jsonl(metrics_path, rows)
    r2 = _run_tool(SUPERVISOR_SCRIPT, base_args)
    assert r2.returncode == 0, r2.stderr
    d2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert d2["action"] == "rollback"
    assert d2["rolled_back"] is True

    assert json.loads(config_path.read_text(encoding="utf-8")) == initial_cfg

    rb_req = json.loads((save_dir / "rollback_request.json").read_text(encoding="utf-8"))
    assert rb_req["target"] == "best"
    assert rb_req["request_id"] == 1
    assert "nan_count > 0" in rb_req["reason"]

    rb_state = json.loads((save_dir / "rollback_state.json").read_text(encoding="utf-8"))
    assert rb_state["next_request_id"] == 2
    assert rb_state["rollback_count"] == 1
    assert rb_state["last_rollback_update"] == 11

    log_text = log_path.read_text(encoding="utf-8")
    assert "action=rollback update=11" in log_text
    assert "nan_count > 0" in log_text

    # Ensure no leftover .tmp files from atomic writes
    leftover_tmps = list(tmp_path.rglob("*.tmp"))
    assert leftover_tmps == []


# ---------------------------------------------------------------------------
# Phase 5A W4 tests: new config params, guard metrics, guard rollback, LLM prompt
# ---------------------------------------------------------------------------


def _make_supervisor_paths(base: Path) -> tuple[Path, Path, Path, Path]:
    base.mkdir(parents=True, exist_ok=True)
    metrics_path = base / "metrics.jsonl"
    config_path = base / "config.json"
    log_path = base / "decision_log.md"
    save_dir = base / "save"
    save_dir.mkdir(exist_ok=True)
    return metrics_path, config_path, log_path, save_dir


def _supervisor_args(
    metrics_path: Path,
    config_path: Path,
    log_path: Path,
    save_dir: Path,
    *extra: str,
) -> list[str]:
    return [
        "--metrics",
        str(metrics_path),
        "--config",
        str(config_path),
        "--log",
        str(log_path),
        "--save-dir",
        str(save_dir),
        "--cooldown-updates",
        "5",
        "--rollback-guard-drop",
        "0.15",
        *extra,
        "--once",
    ]


def test_supervisor_new_params_clamp_and_guardrails_rejection() -> None:
    cfg = supervisor.default_dynamic_config()
    for key in ("wall_air_dribble", "backboard_double_tap", "hood_flick_musty"):
        assert key in cfg["mutator_weights"]
        assert f"mutator_weights.{key}" in supervisor.PARAM_BOUNDS
        assert supervisor.PARAM_BOUNDS[f"mutator_weights.{key}"] == (0.0, 100.0, False)
    for key in ("policy_lr", "critic_lr", "shared_head_lr"):
        assert key in cfg["ppo"]
        assert supervisor.PARAM_BOUNDS[f"ppo.{key}"] == (1e-6, 1e-2, False)

    dirty = {
        "version": 2,
        "mutator_weights": {
            "kickoff": 0.0,
            "wall_air_dribble": -3.0,
            "backboard_double_tap": 250.0,
            "hood_flick_musty": 42.5,
        },
        "ppo": {
            "policy_lr": 99.0,
            "critic_lr": 1e-9,
            "shared_head_lr": float("nan"),
        },
    }
    clamped = supervisor.clamp_config(dirty)
    assert clamped["mutator_weights"]["wall_air_dribble"] == 0.0
    assert clamped["mutator_weights"]["backboard_double_tap"] == 100.0
    assert clamped["mutator_weights"]["hood_flick_musty"] == 42.5
    assert clamped["mutator_weights"]["kickoff"] == 0.0  # nonzero total, no fallback
    clamped_zero = supervisor.clamp_config(
        {"mutator_weights": {k: 0.0 for k in cfg["mutator_weights"]}}
    )
    assert clamped_zero["mutator_weights"]["kickoff"] == 1.0  # all-zero fallback
    assert clamped["ppo"]["policy_lr"] == 1e-2
    assert clamped["ppo"]["critic_lr"] == 1e-6
    assert clamped["ppo"]["shared_head_lr"] == cfg["ppo"]["shared_head_lr"]  # NaN -> default

    base_cfg = supervisor.default_dynamic_config()
    new_cfg, applied, rejected, blocked = supervisor.apply_guardrails(
        base_cfg,
        {
            "ppo.policy_lr": 6e-4,  # +-25% cap -> 3.75e-4
            "mutator_weights.wall_air_dribble": 100.0,  # zero current -> 0.05 cap
            "mutator_weights.unknown_new": 1.0,
            "structural.hidden_dim": 512,
            "mode": "2v2",
        },
        latest_update=20,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=2,
        max_rel_step=0.25,
    )
    assert blocked is False
    assert set(applied.keys()) == {"ppo.policy_lr", "mutator_weights.wall_air_dribble"}
    assert math.isclose(applied["ppo.policy_lr"], 3e-4 * 1.25, rel_tol=1e-6)
    assert math.isclose(applied["mutator_weights.wall_air_dribble"], 0.05, rel_tol=1e-6)
    assert rejected["mutator_weights.unknown_new"] == "unknown_parameter"
    assert rejected["structural.hidden_dim"] == "unknown_parameter"
    assert rejected["mode"] == "unknown_parameter"
    assert new_cfg["version"] == base_cfg["version"] + 1
    assert "structural" not in new_cfg
    assert "mode" not in new_cfg


def test_supervisor_guard_rollback_on_winrate_drop(tmp_path: Path) -> None:
    metrics_path, config_path, log_path, save_dir = _make_supervisor_paths(tmp_path)
    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)
    args = _supervisor_args(metrics_path, config_path, log_path, save_dir, "--mode", "rule")

    # Step 1: update=10 triggers rule edit and captures guard baseline from the row.
    rows = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.08,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.80,
            "guard_freestyle_score": 2.0,
            "guard_air_dribble_per_min": 0.5,
            "guard_episodes": 100,
        }
    ]
    _write_jsonl(metrics_path, rows)
    r1 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r1.returncode == 0, r1.stderr
    d1 = json.loads(r1.stdout.strip().splitlines()[-1])
    assert d1["action"] == "edit"
    state1 = json.loads((save_dir / "rollback_state.json").read_text(encoding="utf-8"))
    assert state1["pending_evaluation"] is True
    assert state1["pre_edit_guard_winrate"] == pytest.approx(0.80)
    assert state1["pre_edit_guard_freestyle_score"] == pytest.approx(2.0)
    assert state1["pre_edit_guard_metrics"]["guard_episodes"] == pytest.approx(100.0)
    assert state1["pre_edit_guard_metrics"]["guard_air_dribble_per_min"] == pytest.approx(0.5)

    # Step 2: update=11 guard_winrate drops 25% (0.80 -> 0.60) > 15% -> rollback.
    rows.append(
        {
            "update": 11,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.60,
            "guard_freestyle_score": 1.9,
            "guard_episodes": 100,
        }
    )
    _write_jsonl(metrics_path, rows)
    r2 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r2.returncode == 0, r2.stderr
    d2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert d2["action"] == "rollback"
    assert d2["rolled_back"] is True
    assert "guard_winrate dropped" in d2["rollback_reason"]
    assert "guard" in d2["rollback_reason"].lower()
    assert d2["guard_metrics"]["guard_winrate"] == pytest.approx(0.60)
    assert d2["guard_baseline"]["guard_winrate"] == pytest.approx(0.80)

    assert json.loads(config_path.read_text(encoding="utf-8")) == initial_cfg
    rb_req = json.loads((save_dir / "rollback_request.json").read_text(encoding="utf-8"))
    assert rb_req["target"] == "best"
    assert rb_req["request_id"] == 1
    assert "guard_winrate dropped" in rb_req["reason"]

    state2 = json.loads((save_dir / "rollback_state.json").read_text(encoding="utf-8"))
    assert state2["pending_evaluation"] is False
    assert state2["prev_config"] is None
    assert state2["pre_edit_guard_winrate"] is None
    assert state2["pre_edit_guard_freestyle_score"] is None
    assert state2["pre_edit_guard_metrics"] == {}
    assert state2["rollback_count"] == 1
    assert state2["next_request_id"] == 2
    assert state2["last_rollback_update"] == 11

    log_text = log_path.read_text(encoding="utf-8")
    assert "action=rollback update=11" in log_text
    assert "Rollback Reason:" in log_text
    assert "guard_winrate dropped" in log_text
    assert "Guard Metrics:" in log_text
    assert "Guard Baseline:" in log_text
    assert "0.8" in log_text


def test_supervisor_guard_rollback_on_freestyle_score_drop(tmp_path: Path) -> None:
    metrics_path, config_path, log_path, save_dir = _make_supervisor_paths(tmp_path)
    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)
    args = _supervisor_args(metrics_path, config_path, log_path, save_dir, "--mode", "rule")

    rows = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.08,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.80,
            "guard_freestyle_score": 2.00,
            "guard_episodes": 100,
        }
    ]
    _write_jsonl(metrics_path, rows)
    r1 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r1.returncode == 0, r1.stderr
    assert json.loads(r1.stdout.strip().splitlines()[-1])["action"] == "edit"

    # Winrate stable, freestyle score drops 25% (2.0 -> 1.5) > 15%.
    rows.append(
        {
            "update": 11,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.80,
            "guard_freestyle_score": 1.50,
            "guard_episodes": 100,
        }
    )
    _write_jsonl(metrics_path, rows)
    r2 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r2.returncode == 0, r2.stderr
    d2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert d2["action"] == "rollback"
    assert "guard_freestyle_score dropped" in d2["rollback_reason"]
    assert "freestyle" in d2["rollback_reason"]
    rb_req = json.loads((save_dir / "rollback_request.json").read_text(encoding="utf-8"))
    assert "guard_freestyle_score" in rb_req["reason"]
    assert json.loads(config_path.read_text(encoding="utf-8")) == initial_cfg

    log_text = log_path.read_text(encoding="utf-8")
    assert "guard_freestyle_score dropped" in log_text
    assert "Guard Metrics:" in log_text


def test_supervisor_guard_drop_below_threshold_does_not_rollback(tmp_path: Path) -> None:
    metrics_path, config_path, log_path, save_dir = _make_supervisor_paths(tmp_path)
    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)
    args = _supervisor_args(metrics_path, config_path, log_path, save_dir, "--mode", "rule")

    rows = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.08,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.80,
            "guard_freestyle_score": 2.00,
            "guard_episodes": 100,
        }
    ]
    _write_jsonl(metrics_path, rows)
    r1 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r1.returncode == 0, r1.stderr
    assert json.loads(r1.stdout.strip().splitlines()[-1])["action"] == "edit"
    edited_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert edited_cfg["version"] == initial_cfg["version"] + 1

    # 10% winrate drop and 7.5% freestyle drop: below 15%, no rollback.
    rows.append(
        {
            "update": 11,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.72,
            "guard_freestyle_score": 1.85,
            "guard_episodes": 100,
        }
    )
    _write_jsonl(metrics_path, rows)
    r2 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r2.returncode == 0, r2.stderr
    d2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert d2["action"] != "rollback"
    assert d2["rolled_back"] is False
    assert not (save_dir / "rollback_request.json").exists()
    assert json.loads(config_path.read_text(encoding="utf-8")) == edited_cfg
    state = json.loads((save_dir / "rollback_state.json").read_text(encoding="utf-8"))
    assert state["pending_evaluation"] is True
    assert state["rollback_count"] == 0

    # Direct strict-> threshold semantics (drop == threshold does not trigger).
    state_direct = {
        "pending_evaluation": True,
        "last_edit_update": 10,
        "pre_edit_guard_winrate": 1.0,
        "pre_edit_guard_freestyle_score": 2.0,
    }
    row_eq = {
        "update": 11,
        "guard_winrate": 0.8,
        "guard_freestyle_score": 2.0,
        "guard_episodes": 100,
    }
    should, _, _, _ = supervisor.check_rollback(
        [row_eq], state_direct, 15.0, 0.2
    )
    assert should is False
    row_gt = dict(row_eq, guard_winrate=0.79)
    should2, reason2, _, _ = supervisor.check_rollback(
        [row_gt], state_direct, rollback_guard_drop=0.2
    )
    assert should2 is True
    assert "guard_winrate dropped" in reason2


def test_supervisor_guard_absent_or_invalid_does_not_rollback(tmp_path: Path) -> None:
    # Case 1: no guard keys at all -> only ELO/nan rules apply.
    metrics_path, config_path, log_path, save_dir = _make_supervisor_paths(tmp_path / "absent")
    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)
    args = _supervisor_args(metrics_path, config_path, log_path, save_dir, "--mode", "rule")

    rows = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.08,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
        }
    ]
    _write_jsonl(metrics_path, rows)
    r1 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r1.returncode == 0, r1.stderr
    assert json.loads(r1.stdout.strip().splitlines()[-1])["action"] == "edit"

    rows.append(
        {
            "update": 11,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
        }
    )
    _write_jsonl(metrics_path, rows)
    r2 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r2.returncode == 0, r2.stderr
    d2 = json.loads(r2.stdout.strip().splitlines()[-1])
    assert d2["action"] != "rollback"
    assert not (save_dir / "rollback_request.json").exists()

    # Case 2: baseline 0 and latest missing/null -> no guard rollback (no div-by-zero).
    metrics2, config2, log2, save2 = _make_supervisor_paths(tmp_path / "zero")
    _write_json(config2, supervisor.default_dynamic_config())
    args2 = _supervisor_args(metrics2, config2, log2, save2, "--mode", "rule")

    rows2 = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.08,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.0,
            "guard_freestyle_score": 0.0,
            "guard_episodes": 100,
        }
    ]
    _write_jsonl(metrics2, rows2)
    r3 = _run_tool(SUPERVISOR_SCRIPT, args2)
    assert r3.returncode == 0, r3.stderr
    assert json.loads(r3.stdout.strip().splitlines()[-1])["action"] == "edit"

    rows2.append(
        {
            "update": 11,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.0,
            "guard_freestyle_score": 0.0,
            "guard_episodes": 100,
        }
    )
    _write_jsonl(metrics2, rows2)
    r4 = _run_tool(SUPERVISOR_SCRIPT, args2)
    assert r4.returncode == 0, r4.stderr
    assert json.loads(r4.stdout.strip().splitlines()[-1])["action"] != "rollback"
    assert not (save2 / "rollback_request.json").exists()

    # Case 3: valid baseline but latest guard values null/absent and episodes=0 -> no rollback.
    metrics3, config3, log3, save3 = _make_supervisor_paths(tmp_path / "null_latest")
    _write_json(config3, supervisor.default_dynamic_config())
    args3 = _supervisor_args(metrics3, config3, log3, save3, "--mode", "rule")
    rows3 = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.08,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.80,
            "guard_freestyle_score": 2.0,
            "guard_episodes": 100,
        }
    ]
    _write_jsonl(metrics3, rows3)
    r5 = _run_tool(SUPERVISOR_SCRIPT, args3)
    assert r5.returncode == 0, r5.stderr
    assert json.loads(r5.stdout.strip().splitlines()[-1])["action"] == "edit"
    rows3.append(
        {
            "update": 11,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": None,
            "guard_freestyle_score": None,
            "guard_episodes": 100,
        }
    )
    _write_jsonl(metrics3, rows3)
    r6 = _run_tool(SUPERVISOR_SCRIPT, args3)
    assert r6.returncode == 0, r6.stderr
    assert json.loads(r6.stdout.strip().splitlines()[-1])["action"] != "rollback"
    assert not (save3 / "rollback_request.json").exists()

    # Case 4: invalid guard row (guard_episodes == 0) -> ignored, no rollback.
    state_bad = {
        "pending_evaluation": True,
        "last_edit_update": 10,
        "pre_edit_guard_winrate": 0.80,
        "pre_edit_guard_freestyle_score": 2.0,
    }
    bad_rows = [
        {
            "update": 11,
            "guard_winrate": 0.1,
            "guard_freestyle_score": 0.1,
            "guard_episodes": 0,
        }
    ]
    should_bad, reason_bad, _, _ = supervisor.check_rollback(bad_rows, state_bad)
    assert should_bad is False
    assert reason_bad == ""


def test_supervisor_dry_run_guard_drop_logs_rollback_without_mutation(tmp_path: Path) -> None:
    metrics_path, config_path, log_path, save_dir = _make_supervisor_paths(tmp_path)
    initial_cfg = supervisor.default_dynamic_config()
    _write_json(config_path, initial_cfg)
    args = _supervisor_args(metrics_path, config_path, log_path, save_dir, "--mode", "rule")

    rows = [
        {
            "update": 10,
            "elo": 1000.0,
            "approx_kl": 0.08,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.80,
            "guard_freestyle_score": 2.0,
            "guard_episodes": 100,
        }
    ]
    _write_jsonl(metrics_path, rows)
    r1 = _run_tool(SUPERVISOR_SCRIPT, args)
    assert r1.returncode == 0, r1.stderr
    assert json.loads(r1.stdout.strip().splitlines()[-1])["action"] == "edit"

    rows.append(
        {
            "update": 11,
            "elo": 1000.0,
            "approx_kl": 0.01,
            "entropy": 0.5,
            "explained_variance": 0.5,
            "nan_count": 0,
            "guard_winrate": 0.55,
            "guard_freestyle_score": 1.8,
            "guard_episodes": 100,
        }
    )
    _write_jsonl(metrics_path, rows)

    config_before = config_path.read_bytes()
    state_path = save_dir / "rollback_state.json"
    state_before = state_path.read_bytes()
    dry_args = _run_tool(
        SUPERVISOR_SCRIPT,
        [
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
            "--rollback-guard-drop",
            "0.15",
            "--dry-run",
            "--once",
        ],
    )
    assert dry_args.returncode == 0, dry_args.stderr
    decision = json.loads(dry_args.stdout.strip().splitlines()[-1])
    assert decision["action"] == "rollback"
    assert decision["dry_run"] is True
    assert decision["rolled_back"] is True
    assert "guard_winrate dropped" in decision["rollback_reason"]
    assert "guard_baseline" in decision

    # Dry-run: config/rollback_state untouched, no rollback_request written.
    assert config_path.read_bytes() == config_before
    assert state_path.read_bytes() == state_before
    assert not (save_dir / "rollback_request.json").exists()

    log_text = log_path.read_text(encoding="utf-8")
    assert "[DRY-RUN] action=rollback update=11" in log_text
    assert "Rollback Reason:" in log_text
    assert "guard_winrate dropped" in log_text
    assert "Guard Metrics:" in log_text
    assert "Guard Baseline:" in log_text


def test_supervisor_llm_prompt_and_mock_response_guardrails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    ):
        assert name in prompt
    lowered = prompt.lower()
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

    response_content = json.dumps(
        {
            "deltas": {
                "ppo.policy_lr": 3.4e-4,
                "mutator_weights.hood_flick_musty": 1.0,
                "processor.structural.activation": "silu",
                "structural.hidden_dim": 512,
                "unknown.param": 2.0,
            },
            "reason": "mock tuning proposal",
        }
    )
    response_body = json.dumps(
        {"choices": [{"message": {"content": response_content}}]}
    ).encode("utf-8")

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return response_body

    captured: dict[str, object] = {}

    def _fake_urlopen(req, timeout=60):
        captured["url"] = getattr(req, "full_url", None)
        body = getattr(req, "data", b"{}")
        try:
            captured["payload"] = json.loads(body.decode("utf-8"))
        except Exception:
            captured["payload"] = {}
        return _FakeResponse()

    monkeypatch.setattr(supervisor.urllib.request, "urlopen", _fake_urlopen)
    sup_cfg = supervisor.SupervisorConfig(api_base="http://mock.invalid/v1", api_key="k")
    deltas, reason = supervisor.propose_llm_deltas(rows, cfg, sup_cfg)
    assert reason == "mock tuning proposal"
    assert deltas["ppo.policy_lr"] == pytest.approx(3.4e-4)
    assert captured["url"] == "http://mock.invalid/v1/chat/completions"
    payload = captured["payload"]
    assert isinstance(payload, dict)
    prompt_sent = payload["messages"][0]["content"]
    assert "guard_freestyle_score" in prompt_sent
    assert "spin_without_touch_pct" in prompt_sent

    new_cfg, applied, rejected, blocked = supervisor.apply_guardrails(
        cfg,
        deltas,
        latest_update=20,
        last_edit_update=None,
        cooldown_updates=10,
        max_deltas=2,
        max_rel_step=0.25,
    )
    assert blocked is False
    assert applied["ppo.policy_lr"] == pytest.approx(3.4e-4)
    assert applied["mutator_weights.hood_flick_musty"] == pytest.approx(0.05)
    assert rejected["processor.structural.activation"] == "unknown_parameter"
    assert rejected["structural.hidden_dim"] == "unknown_parameter"
    assert rejected["unknown.param"] == "unknown_parameter"
    assert new_cfg["version"] == cfg["version"] + 1
