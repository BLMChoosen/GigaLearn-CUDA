"""Tests for Phase 5B W3: replay obs contract, BC model/training/export/eval."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
IMIT_DIR = REPO_ROOT / "tools" / "imit"
if str(IMIT_DIR) not in sys.path:
    sys.path.insert(0, str(IMIT_DIR))

import bc_model  # noqa: E402
import contracts  # noqa: E402
import evaluate_bc  # noqa: E402
import obs_replay  # noqa: E402
import train_bc  # noqa: E402

K_INV_SQRT2 = 0.70710678118654752440
TRAIN_SCRIPT = REPO_ROOT / "tools" / "imit" / "train_bc.py"
EVAL_SCRIPT = REPO_ROOT / "tools" / "imit" / "evaluate_bc.py"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "stage1_bc_1v1.json"


# ---------------------------------------------------------------------------
# Synthetic RLD1 / PSL1 fixtures
# ---------------------------------------------------------------------------
def _make_state_row_1v1(
    ball_pos: tuple[float, float, float],
    ball_vel: tuple[float, float, float],
    ball_ang: tuple[float, float, float],
    blue: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float], float],
    orange: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float], float],
) -> np.ndarray:
    row = np.zeros(9 + 14 * 2, dtype=np.float32)
    row[0:3] = ball_pos
    row[3:6] = ball_vel
    row[6:9] = ball_ang
    for idx, (pos, vel, quat, ang, boost) in enumerate((blue, orange)):
        base = 9 + 14 * idx
        row[base : base + 3] = pos
        row[base + 3 : base + 6] = vel
        row[base + 6 : base + 10] = quat
        row[base + 10 : base + 13] = ang
        row[base + 13] = boost
    return row


def _make_state_row_generic(
    cars: int, car_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]
) -> np.ndarray:
    row = np.zeros(9 + 14 * cars, dtype=np.float32)
    row[0:3] = (512.0, -1024.0, 256.0)
    row[3:6] = (100.0, -50.0, 25.0)
    row[6:9] = (0.5, -0.25, 0.125)
    assert len(car_specs) == cars
    for c, (pos, vel, quat, ang, boost) in enumerate(car_specs):
        base = 9 + 14 * c
        row[base : base + 3] = pos
        row[base + 3 : base + 6] = vel
        row[base + 6 : base + 10] = quat
        row[base + 10 : base + 13] = ang
        row[base + 13] = boost
    return row


def _expected_state_a_blue() -> np.ndarray:
    exp = np.zeros(89, dtype=np.float64)
    exp[0:9] = [0.25, -0.5, 0.25, 0.5, 0.25, -0.1, 0.2, -0.4, 0.6]
    exp[9:17] = 0.0
    exp[17:51] = 1.0
    exp[17 + 3] = 0.0
    exp[51:70] = [
        0.0,
        -0.5,
        17.0 / 2044.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        1.0,
        1.0,
        0.0,
    ]
    exp[70:89] = [
        0.0,
        0.5,
        17.0 / 2044.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        1.0,
        1.0,
        0.0,
    ]
    return exp.astype(np.float32)


def _state_a_inputs():
    ball = (1024.0, -2560.0, 511.0), (1150.0, 575.0, -230.0), (1.1, -2.2, 3.3)
    blue = (
        (0.0, -2560.0, 17.0),
        (0.0, 1150.0, 0.0),
        (K_INV_SQRT2, 0.0, 0.0, K_INV_SQRT2),
        (0.0, 0.0, 0.0),
        50.0,
    )
    orange = (
        (0.0, 2560.0, 17.0),
        (0.0, -1150.0, 0.0),
        (K_INV_SQRT2, 0.0, 0.0, -K_INV_SQRT2),
        (0.0, 0.0, 0.0),
        50.0,
    )
    return ball, blue, orange


# ---------------------------------------------------------------------------
# Observation contract tests
# ---------------------------------------------------------------------------
def test_obs_golden_state_a_blue_orange_replay_and_single_agent() -> None:
    ball, blue, orange = _state_a_inputs()
    row = _make_state_row_1v1(*ball, blue, orange)
    states = row[None, :]
    offsets = np.array([0, 1], dtype=np.int64)
    pads = np.ones(34, dtype=bool)
    pads[3] = False

    obs_all = obs_replay.build_replay_obs(
        states, offsets, prev_action_idx=np.array([[0, 1]], dtype=np.uint8), pads_active=pads
    )
    assert obs_all.dtype == np.float32
    assert obs_all.shape == (2, 89)
    exp_blue = _expected_state_a_blue()
    np.testing.assert_allclose(obs_all[0], exp_blue, atol=1e-5, rtol=0)

    # Orange ego: ball header mirrored, pads reversed, self/opp blocks mirror-consistent.
    obs_orange = obs_all[1]
    assert obs_orange[17:51].sum() == pytest.approx(33.0)
    assert obs_orange[17 + 30] == 0.0
    np.testing.assert_allclose(obs_orange[51:70], obs_all[0][51:70], atol=1e-5)
    np.testing.assert_allclose(obs_orange[0:3], [-0.25, 0.5, 0.25], atol=1e-6)
    np.testing.assert_allclose(obs_orange[3:6], [-0.5, -0.25, -0.1], atol=1e-6)
    np.testing.assert_allclose(obs_orange[6:9], [-0.2, 0.4, 0.6], atol=1e-6)
    np.testing.assert_allclose(obs_orange[70:89], obs_all[0][70:89], atol=1e-5)

    # Single-agent helper matches the vectorized replay builder exactly.
    ball_obj, cars = obs_replay.state_row_to_objects(row, 2)
    for ego in (0, 1):
        single = obs_replay.build_agent_obs(
            ball_obj, cars, ego, prev_action=np.zeros(8, dtype=np.float32), pads_active=pads
        )
        assert single.shape == (89,)
        np.testing.assert_allclose(single, obs_all[ego], atol=1e-6, rtol=0)

    # Default replay pads are 34 zeros (all inactive), including Orange (no reversal surprise).
    obs_no_pads = obs_replay.build_replay_obs(states, offsets)
    assert np.all(obs_no_pads[:, 17:51] == 0.0)
    exp_zero_pads = exp_blue.copy()
    exp_zero_pads[17:51] = 0.0
    np.testing.assert_allclose(obs_no_pads[0], exp_zero_pads, atol=1e-5, rtol=0)
    # prev_action defaults to zeros at episode start.
    assert np.all(obs_no_pads[:, 9:17] == 0.0)


def test_obs_flags_airtime_cap_flip_logic_and_episode_reset() -> None:
    def row_with_z(blue_z: float, orange_z: float) -> np.ndarray:
        ball = ((0.0, 0.0, 100.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        blue = ((0.0, -500.0, blue_z), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 30.0)
        orange = ((0.0, 500.0, orange_z), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 30.0)
        return _make_state_row_1v1(*ball, blue, orange)

    # Episode 1: ground -> air 0.1s -> air 1.5s (>1.25) -> ground.
    # Episode 2: all airborne with a 3.0s time gap -> air time capped at 2.0s.
    states = np.stack(
        [
            row_with_z(17.0, 17.0),
            row_with_z(100.0, 17.0),
            row_with_z(150.0, 17.0),
            row_with_z(17.0, 17.0),
            row_with_z(100.0, 500.0),
            row_with_z(120.0, 500.0),
            row_with_z(130.0, 500.0),
            row_with_z(140.0, 500.0),
        ]
    )
    offsets = np.array([0, 4, 8], dtype=np.int64)
    time_s = np.array([0.0, 0.1, 1.5, 1.6, 0.0, 3.0, 3.1, 3.2], dtype=np.float32)
    flags = obs_replay.derive_car_flags(states, offsets, time_s=time_s)
    assert flags["is_on_ground"].shape == (8, 2)
    assert not flags["has_flipped"].any()
    assert not flags["has_double_jumped"].any()
    assert not flags["is_demoed"].any()

    np.testing.assert_array_equal(flags["is_on_ground"][:4, 0], [True, False, False, True])
    np.testing.assert_allclose(flags["air_time_since_jump"][:4, 0], [0.0, 0.1, 1.5, 0.0], atol=1e-6)
    np.testing.assert_array_equal(flags["has_flip_or_jump"][:4, 0], [True, True, False, True])

    # Car 1 grounded in episode 1, airborne in episode 2 (reset at episode boundary).
    np.testing.assert_array_equal(flags["is_on_ground"][:4, 1], [True, True, True, True])
    np.testing.assert_array_equal(flags["is_on_ground"][4:, 1], [False, False, False, False])
    np.testing.assert_allclose(flags["air_time_since_jump"][4:, 1], [0.0, 2.0, 2.0, 2.0], atol=1e-6)
    np.testing.assert_array_equal(flags["has_flip_or_jump"][4:, 1], [True, False, False, False])
    np.testing.assert_array_equal(flags["has_flip_or_jump"][4:, 0], [True, False, False, False])

    # Obs mirrors flags in [51+16] / [51+17] for ego and ally/opp blocks.
    obs = obs_replay.build_replay_obs(states, offsets, time_s=time_s)
    assert obs.shape == (16, 89)
    blue_rows = obs[0::2]
    orange_rows = obs[1::2]
    np.testing.assert_array_equal(blue_rows[:4, 51 + 16], [1.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(blue_rows[:4, 51 + 17], [1.0, 1.0, 0.0, 1.0])
    np.testing.assert_array_equal(blue_rows[4:, 51 + 16], [0.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(blue_rows[4:, 51 + 17], [1.0, 0.0, 0.0, 0.0])
    # Orange's opponent block (Blue car) carries Blue's flags.
    np.testing.assert_array_equal(orange_rows[:4, 70 + 16], [1.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(orange_rows[:4, 70 + 17], [1.0, 1.0, 0.0, 1.0])
    assert np.all(np.isfinite(obs))


def test_obs_2v2_block_ordering_and_padding() -> None:
    quat = (1.0, 0.0, 0.0, 0.0)
    zeros = (0.0, 0.0, 0.0)
    specs = [
        ((0.0, -100.0, 17.0), zeros, quat, zeros, 10.0),  # blue 0
        ((0.0, -200.0, 17.0), zeros, quat, zeros, 20.0),  # blue 1
        ((0.0, 100.0, 17.0), zeros, quat, zeros, 30.0),  # orange 0
        ((0.0, 200.0, 17.0), zeros, quat, zeros, 40.0),  # orange 1
    ]
    row = _make_state_row_generic(4, specs)
    row[0:3] = (1024.0, -2560.0, 511.0)
    obs = obs_replay.build_replay_obs(row[None, :], np.array([0, 1], dtype=np.int64))
    assert obs.shape == (4, 127)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))

    # Ball header: Blue rows +x/+y, Orange rows mirrored.
    for agent in range(4):
        block = obs[agent]
        if agent < 2:
            np.testing.assert_allclose(block[0:3], [0.25, -0.5, 0.25], atol=1e-6)
        else:
            np.testing.assert_allclose(block[0:3], [-0.25, 0.5, 0.25], atol=1e-6)

    # Blocks: self [51:70], ally [70:89], opp0 [89:108], opp1 [108:127].
    expected_order = {
        0: (10.0, 20.0, 30.0, 40.0),  # self, ally, opp0, opp1
        1: (20.0, 10.0, 30.0, 40.0),
        2: (30.0, 40.0, 10.0, 20.0),
        3: (40.0, 30.0, 10.0, 20.0),
    }
    for agent, boosts in expected_order.items():
        got = [obs[agent, 51 + 15], obs[agent, 70 + 15], obs[agent, 89 + 15], obs[agent, 108 + 15]]
        np.testing.assert_allclose(got, [b / 100.0 for b in boosts], atol=1e-6)
    assert int(contracts.obs_dim_for_cars(4)) == 127

    # Sparse 2v2 packet: missing ally and second opponent slots are zero-padded.
    ball = obs_replay.BallState(pos=(0.0, 0.0, 93.15), vel=zeros, ang_vel=zeros)
    b0 = obs_replay.PlayerState(team=0, pos=(0.0, -100.0, 17.0), quat=quat, vel=zeros, ang_vel=zeros, boost=10.0)
    o0 = obs_replay.PlayerState(team=1, pos=(0.0, 100.0, 17.0), quat=quat, vel=zeros, ang_vel=zeros, boost=30.0)
    pads = np.ones(34, dtype=bool)
    sparse = obs_replay.build_agent_obs(ball, [b0, o0], 0, None, pads, cars_per_env=4)
    assert sparse.shape == (127,)
    assert sparse[70 + 15] == 0.0
    assert sparse[89 + 15] == pytest.approx(0.3)
    assert np.all(sparse[108:127] == 0.0)
    solo = obs_replay.build_agent_obs(ball, [b0, o0], 0, None, pads, cars_per_env=1)
    assert solo.shape == (70,)


def test_obs_prev_action_episode_boundaries_and_validity() -> None:
    ball, blue, orange = _state_a_inputs()
    row = _make_state_row_1v1(*ball, blue, orange)
    states = np.repeat(row[None, :], 5, axis=0)
    offsets = np.array([0, 2, 5], dtype=np.int64)
    top1 = np.array([[3, 255], [5, 6], [7, 8], [9, 10], [11, 12]], dtype=np.uint8)
    valid = np.ones((5, 2), dtype=np.uint8)
    valid[2, 0] = 0
    obs = obs_replay.build_replay_obs(
        states, offsets, prev_action_idx=top1, prev_action_valid=valid
    )
    table = contracts.ACTION_TABLE

    def prev(agent: int, state: int) -> np.ndarray:
        return obs[state * 2 + agent, 9:17]

    # State 0 is episode start -> zeros.
    np.testing.assert_array_equal(prev(0, 0), np.zeros(8, dtype=np.float32))
    np.testing.assert_array_equal(prev(1, 0), np.zeros(8, dtype=np.float32))
    # State 1 uses state 0 top1; raw action not mirrored for Orange.
    np.testing.assert_allclose(prev(0, 1), table[3], atol=0)
    # top1[0, 1] == 255 is invalid -> zeros.
    np.testing.assert_array_equal(prev(1, 1), np.zeros(8, dtype=np.float32))
    # State 2 starts episode 2 -> zeros regardless of previous state.
    np.testing.assert_array_equal(prev(0, 2), np.zeros(8, dtype=np.float32))
    np.testing.assert_array_equal(prev(1, 2), np.zeros(8, dtype=np.float32))
    # State 3: agent 0 previous row invalid -> zeros; agent 1 uses state 2 label 8.
    np.testing.assert_array_equal(prev(0, 3), np.zeros(8, dtype=np.float32))
    np.testing.assert_allclose(prev(1, 3), table[8], atol=0)
    np.testing.assert_allclose(prev(0, 4), table[9], atol=0)
    np.testing.assert_allclose(prev(1, 4), table[10], atol=0)
    # Without prev_action_idx all previous actions are zeros.
    obs_zero = obs_replay.build_replay_obs(states, offsets)
    assert np.all(obs_zero[:, 9:17] == 0.0)


def test_obs_agents_subset_and_input_validation() -> None:
    ball, blue, orange = _state_a_inputs()
    row = _make_state_row_1v1(*ball, blue, orange)
    states = np.repeat(row[None, :], 3, axis=0)
    offsets = np.array([0, 3], dtype=np.int64)
    full = obs_replay.build_replay_obs(states, offsets)
    only_orange = obs_replay.build_replay_obs(states, offsets, agents=[1])
    assert only_orange.shape == (3, 89)
    np.testing.assert_array_equal(only_orange, full[1::2])

    bad = states.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        obs_replay.build_replay_obs(bad, offsets)
    with pytest.raises(ValueError):
        obs_replay.build_replay_obs(states, np.array([0, 2], dtype=np.int64))
    with pytest.raises(ValueError):
        obs_replay.build_replay_obs(states, offsets, agents=[2])
    assert obs_replay.canonical_teams(6).tolist() == [0, 0, 0, 1, 1, 1]


# ---------------------------------------------------------------------------
# Architecture / export tests
# ---------------------------------------------------------------------------
def test_architecture_state_dict_keys_exact() -> None:
    cases = [
        # (dims, layer_norm, residual, expected keys with shapes)
        (
            [8, 8],
            False,
            False,
            {
                "policy.0.weight": (8, 89),
                "policy.0.bias": (8,),
                "policy.2.weight": (8, 8),
                "policy.2.bias": (8,),
                "policy.4.weight": (90, 8),
                "policy.4.bias": (90,),
            },
        ),
        (
            [8, 8],
            True,
            False,
            {
                "policy.0.weight": (8, 89),
                "policy.0.bias": (8,),
                "policy.1.weight": (8,),
                "policy.1.bias": (8,),
                "policy.3.weight": (8, 8),
                "policy.3.bias": (8,),
                "policy.4.weight": (8,),
                "policy.4.bias": (8,),
                "policy.6.weight": (90, 8),
                "policy.6.bias": (90,),
            },
        ),
        (
            [8, 8],
            True,
            True,
            {
                "policy.0.weight": (8, 89),
                "policy.0.bias": (8,),
                "policy.1.weight": (8,),
                "policy.1.bias": (8,),
                "policy.3.linear.weight": (8, 8),
                "policy.3.linear.bias": (8,),
                "policy.3.layer_norm.weight": (8,),
                "policy.3.layer_norm.bias": (8,),
                "policy.4.weight": (90, 8),
                "policy.4.bias": (90,),
            },
        ),
        (
            [8, 8],
            False,
            True,
            {
                "policy.0.weight": (8, 89),
                "policy.0.bias": (8,),
                "policy.2.linear.weight": (8, 8),
                "policy.2.linear.bias": (8,),
                "policy.3.weight": (90, 8),
                "policy.3.bias": (90,),
            },
        ),
        (
            [8, 8, 4],
            True,
            True,
            {
                "policy.0.weight": (8, 89),
                "policy.0.bias": (8,),
                "policy.1.weight": (8,),
                "policy.1.bias": (8,),
                "policy.3.linear.weight": (8, 8),
                "policy.3.linear.bias": (8,),
                "policy.3.layer_norm.weight": (8,),
                "policy.3.layer_norm.bias": (8,),
                "policy.4.weight": (4, 8),
                "policy.4.bias": (4,),
                "policy.5.weight": (4,),
                "policy.5.bias": (4,),
                "policy.7.weight": (90, 4),
                "policy.7.bias": (90,),
            },
        ),
    ]
    for dims, ln, res, expected in cases:
        model = bc_model.BCPolicy(
            obs_dim=89,
            policy_layer_sizes=dims,
            activation="silu",
            layer_norm=ln,
            residual=res,
            mode="1v1",
            seed=1,
        )
        exported = model.export_state_dict("policy")
        assert set(exported) == set(expected)
        for key, shape in expected.items():
            assert exported[key].shape == shape, (dims, ln, res, key)
            assert exported[key].dtype == np.float32
        # state_dict keys are the same tails under seq.
        raw_keys = set(model.state_dict().keys())
        assert raw_keys == {"seq." + k[len("policy.") :] for k in expected}


def test_architecture_forward_activations_and_reject_unknown() -> None:
    for activation in bc_model.ACTIVATIONS:
        model = bc_model.BCPolicy(
            obs_dim=5,
            policy_layer_sizes=[6, 6],
            activation=activation,
            layer_norm=True,
            residual=True,
            mode=None,
            seed=3,
        )
        x = torch.randn(4, 5)
        out = model(x)
        assert out.shape == (4, 90)
        assert bool(torch.isfinite(out).all())

    with pytest.raises(ValueError, match="Unknown activation"):
        bc_model.BCPolicy(obs_dim=5, policy_layer_sizes=[4], activation="swish", mode=None)
    with pytest.raises(ValueError, match="obs_dim"):
        bc_model.BCPolicy(obs_dim=127, policy_layer_sizes=[4], mode="1v1")
    with pytest.raises(ValueError, match="Unknown BC config"):
        bc_model.validate_bc_config({"unknown_key": 1})
    with pytest.raises(ValueError, match="activation"):
        bc_model.validate_bc_config({"activation": "swish"})
    with pytest.raises(ValueError, match="obs_dim"):
        bc_model.validate_bc_config({"obs_dim": 127})
    with pytest.raises(ValueError, match="Unknown config eval"):
        bc_model.validate_bc_config({"eval": {"bogus": 1}})
    with pytest.raises(ValueError, match="oversample category"):
        bc_model.validate_bc_config({"oversample": {"not_a_category": 2.0}})

    cfg = bc_model.validate_bc_config(contracts.read_json(DEFAULT_CONFIG_PATH))
    assert cfg["mode"] == "1v1"
    assert cfg["obs_dim"] == 89
    assert cfg["policy_layer_sizes"] == [1024, 1024, 512, 512]
    assert cfg["activation"] == "silu"
    assert cfg["layer_norm"] is True
    assert cfg["residual"] is True
    assert cfg["oversample"] == contracts.DEFAULT_OVERSAMPLE


def test_residual_block_zero_weights_identity() -> None:
    block = bc_model.ResidualBlock(8, add_layer_norm=True, activation="silu")
    with torch.no_grad():
        block.linear.weight.zero_()
        block.linear.bias.zero_()
    x = torch.randn(4, 8)
    y = block(x)
    torch.testing.assert_close(y, x, rtol=0.0, atol=0.0)

    block_no_ln = bc_model.ResidualBlock(8, add_layer_norm=False, activation="relu")
    with torch.no_grad():
        block_no_ln.linear.weight.zero_()
        block_no_ln.linear.bias.zero_()
    torch.testing.assert_close(block_no_ln(x), x, rtol=0.0, atol=0.0)
    assert "layer_norm.weight" not in block_no_ln.state_dict()
    assert "linear.weight" in block_no_ln.state_dict()


def _numpy_activation(name: str, x: np.ndarray) -> np.ndarray:
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "leaky_relu":
        return np.where(x >= 0.0, x, 0.01 * x)
    if name == "tanh":
        return np.tanh(x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if name == "silu":
        return x / (1.0 + np.exp(-x))
    if name == "gelu":
        erf = np.vectorize(math.erf)(x / math.sqrt(2.0))
        return 0.5 * x * (1.0 + erf)
    raise AssertionError(name)


def _numpy_layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _numpy_linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x @ weight.T + bias


def _numpy_policy_forward(
    state: dict[str, np.ndarray], meta: dict, obs: np.ndarray
) -> np.ndarray:
    """Independent NumPy reference for the exported Sequential layout."""
    prefix = "policy."
    dims = [int(v) for v in meta["policy_layer_sizes"]]
    activation = meta["activation"]
    layer_norm = bool(meta["layer_norm"])
    residual = bool(meta["residual"])
    x = np.asarray(obs, dtype=np.float64)
    last = int(meta["obs_dim"])
    seq_idx = 0
    for layer_idx, width in enumerate(dims):
        use_skip = residual and layer_idx > 0 and last == width
        if use_skip:
            base = f"{prefix}{seq_idx}"
            w = state[f"{base}.linear.weight"].astype(np.float64)
            b = state[f"{base}.linear.bias"].astype(np.float64)
            h = x @ w.T + b
            if layer_norm:
                lnw = state[f"{base}.layer_norm.weight"].astype(np.float64)
                lnb = state[f"{base}.layer_norm.bias"].astype(np.float64)
                h = _numpy_layer_norm(h, lnw, lnb)
            h = _numpy_activation(activation, h)
            x = x + h
            seq_idx += 1
        else:
            w = state[f"{prefix}{seq_idx}.weight"].astype(np.float64)
            b = state[f"{prefix}{seq_idx}.bias"].astype(np.float64)
            h = x @ w.T + b
            seq_idx += 1
            if layer_norm:
                lnw = state[f"{prefix}{seq_idx}.weight"].astype(np.float64)
                lnb = state[f"{prefix}{seq_idx}.bias"].astype(np.float64)
                h = _numpy_layer_norm(h, lnw, lnb)
                seq_idx += 1
            h = _numpy_activation(activation, h)
            x = h
            seq_idx += 1
        last = width
    w = state[f"{prefix}{seq_idx}.weight"].astype(np.float64)
    b = state[f"{prefix}{seq_idx}.bias"].astype(np.float64)
    return x @ w.T + b


@pytest.mark.parametrize(
    "activation,layer_norm,residual,dims",
    [
        ("silu", True, True, [7, 7, 5]),
        ("gelu", False, False, [6, 4]),
        ("leaky_relu", True, False, [5]),
    ],
)
def test_export_import_policy_npz_and_numpy_reference(
    tmp_path: Path, activation: str, layer_norm: bool, residual: bool, dims: list[int]
) -> None:
    model = bc_model.BCPolicy(
        obs_dim=89,
        policy_layer_sizes=dims,
        activation=activation,
        layer_norm=layer_norm,
        residual=residual,
        mode="1v1",
        seed=11,
    )
    meta = dict(model.config_dict())
    meta.update(
        {
            "shared_head": False,
            "shared_head_layers": [],
            "add_output_layer": True,
            "normalize_obs": False,
            "epochs": 1,
            "steps": 3,
            "dataset": "synthetic",
            "pseudo": "synthetic_psl",
            "val_metrics": {"accuracy": 0.5},
            "oversample": dict(contracts.DEFAULT_OVERSAMPLE),
        }
    )
    out_dir = tmp_path / "exported"
    result = bc_model.export_bc_npz(model, meta, out_dir)
    npz_path = out_dir / "policy.npz"
    meta_path = out_dir / "metadata.json"
    assert npz_path.is_file() and meta_path.is_file()
    assert result["sha256"] == contracts.sha256_file(npz_path)

    state, loaded_meta = contracts.read_policy_npz(npz_path)
    exported = model.export_state_dict("policy")
    assert set(state) == set(exported)
    for key in exported:
        np.testing.assert_array_equal(state[key], exported[key])
    assert loaded_meta["obs_dim"] == 89
    assert loaded_meta["num_actions"] == 90
    assert loaded_meta["policy_layer_sizes"] == dims
    assert loaded_meta["activation"] == activation
    assert loaded_meta["layer_norm"] is layer_norm
    assert loaded_meta["residual"] is residual
    assert loaded_meta["shared_head"] is False
    assert loaded_meta["shared_head_layers"] == []
    assert loaded_meta["add_output_layer"] is True
    assert loaded_meta["mode"] == "1v1"
    assert loaded_meta["normalize_obs"] is False
    assert loaded_meta["epochs"] == 1 and loaded_meta["steps"] == 3
    assert loaded_meta["oversample"] == contracts.DEFAULT_OVERSAMPLE
    assert json.loads(meta_path.read_text(encoding="utf-8")) == loaded_meta

    reloaded, meta2 = bc_model.load_from_policy_npz(npz_path)
    assert meta2["policy_layer_sizes"] == dims
    x = np.random.default_rng(5).normal(size=(4, 89)).astype(np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x)).numpy()
        reloaded_out = reloaded(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(reloaded_out, torch_out, atol=1e-6, rtol=1e-6)

    # Independent NumPy forward matches torch within <= 1e-5.
    np_out = _numpy_policy_forward(state, loaded_meta, x)
    np.testing.assert_allclose(np_out, torch_out, atol=1e-5, rtol=1e-5, err_msg=activation)

    # Loader rejects unsupported shared_head policies.
    bad_npz = tmp_path / "bad_shared.npz"
    contracts.write_policy_npz(bad_npz, state, {**loaded_meta, "shared_head": True})
    with pytest.raises(ValueError, match="shared_head"):
        bc_model.load_from_policy_npz(bad_npz)


# ---------------------------------------------------------------------------
# Loss / metrics / helpers tests
# ---------------------------------------------------------------------------
def test_weighted_bc_loss_and_label_smoothing() -> None:
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=torch.float32)
    target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    # Use a 90-wide target/logit pair to match real action space.
    logits90 = torch.zeros((4, 90), dtype=torch.float32)
    logits90[0, 5] = 3.0
    logits90[1, 7] = 2.0
    logits90[2, 9] = 1.0
    logits90[3, 11] = 4.0
    targets = torch.zeros((4, 90), dtype=torch.float32)
    targets[torch.arange(4), torch.tensor([5, 7, 9, 11])] = 1.0
    weights = torch.tensor([1.0, 2.0, 0.0, 1.0], dtype=torch.float32)
    loss = bc_model.weighted_bc_loss(logits90, targets, weights, label_smoothing=0.0)
    logp = torch.log_softmax(logits90, dim=-1)
    ce = -(targets * logp).sum(dim=-1)
    expected = (ce * weights).sum() / weights.sum()
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)
    loss_sm = bc_model.weighted_bc_loss(
        logits90, targets, weights, label_smoothing=0.2
    )
    assert float(loss_sm) > float(loss)
    smoothed_targets = targets * 0.8 + 0.2 / 90.0
    ce_sm = -(smoothed_targets * logp).sum(dim=-1)
    expected_sm = (ce_sm * weights).sum() / weights.sum()
    torch.testing.assert_close(loss_sm, expected_sm, rtol=1e-6, atol=1e-6)
    # Mismatched target shape is rejected.
    with pytest.raises(ValueError):
        bc_model.weighted_bc_loss(logits, target[:, :2])


def test_metrics_accumulator_overall_category_and_nonfinite() -> None:
    acc = bc_model.MetricsAccumulator(label_smoothing=0.0, top_n=3)
    logits = torch.full((3, 90), -5.0)
    logits[0, 2] = 5.0
    logits[1, 4] = 5.0
    logits[2, 6] = 5.0
    targets = torch.zeros((3, 90))
    targets[0, 2] = 1.0
    targets[1, 4] = 1.0
    targets[2, 6] = 1.0
    top1 = np.array([2, 4, 6], dtype=np.int64)
    weights = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    cat = np.array(
        [
            contracts.CATEGORY_BITS["ball_above_crossbar"],
            contracts.CATEGORY_BITS["ball_above_crossbar"]
            | contracts.CATEGORY_BITS["aerial_dense"],
            0,
        ],
        dtype=np.uint16,
    )
    acc.update(
        logits,
        targets,
        top1,
        weights,
        cat,
        np.array([0.9, 0.5, 0.7], dtype=np.float32),
        np.array([0.1, 1.0, 2.0], dtype=np.float32),
    )
    m = acc.finalize()
    assert m["valid_rows"] == 3
    assert m["nonfinite_rows"] == 0
    assert m["finite"] is True
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["top1_accuracy"] == pytest.approx(1.0)
    assert m["top3_accuracy"] == pytest.approx(1.0)
    assert m["ce"] > 0.0 and m["nll"] > 0.0
    assert m["weighted"]["rows"] == 3
    assert m["unweighted"]["accuracy"] == pytest.approx(1.0)
    assert m["accuracy"] == pytest.approx(m["weighted"]["accuracy"])
    assert set(m["per_category"]) == set(contracts.CATEGORY_NAMES)
    crossbar = m["per_category"]["ball_above_crossbar"]
    assert crossbar["rows"] == 2
    assert crossbar["accuracy"] == pytest.approx(1.0)
    assert crossbar["ce"] > 0.0
    assert m["per_category"]["hood_window"]["rows"] == 0
    assert m["per_category"]["hood_window"]["accuracy"] == 0.0
    assert sum(m["predicted_action_histogram"]) == 3
    assert m["predicted_action_histogram"][2] == 1
    assert m["predicted_action_top"][0]["action"] == 2  # tie broken by lowest action id
    assert m["label_action_histogram"][6] == 1
    assert m["confidence_stats"]["n"] == 3
    assert m["confidence_stats"]["mean"] == pytest.approx(0.7)
    assert m["confidence_stats"]["min"] == pytest.approx(0.5)
    assert m["confidence_stats"]["max"] == pytest.approx(0.9)
    assert m["entropy_stats"]["mean"] == pytest.approx((0.1 + 1.0 + 2.0) / 3.0)
    assert m["predicted_entropy_stats"]["n"] == 3
    assert bc_model.all_numeric_finite(m)
    assert bc_model.recursive_nonfinite_paths(m) == []

    # A non-finite logit row is counted and excluded from aggregates.
    logits_bad = logits.clone()
    logits_bad[1, 0] = float("nan")
    acc2 = bc_model.MetricsAccumulator()
    acc2.update(logits_bad, targets, top1, weights)
    m2 = acc2.finalize()
    assert m2["num_rows"] == 3
    assert m2["valid_rows"] == 2
    assert m2["nonfinite_rows"] == 1
    assert m2["finite"] is False
    assert bc_model.all_numeric_finite({k: v for k, v in m2.items() if k != "finite"})


def test_config_weights_and_normalize_targets_helpers() -> None:
    cat = np.array(
        [0, contracts.CATEGORY_BITS["ball_above_crossbar"], contracts.CATEGORY_BITS["aerial_dense"], 0],
        dtype=np.uint16,
    )
    phase = np.full(4, contracts.PHASE_ACTIVE, dtype=np.uint8)
    base = contracts.compute_sample_weights(cat, phase, None)
    np.testing.assert_allclose(base, [1.0, 1.5, 2.5, 1.0], atol=1e-6)
    w_def = bc_model.compute_bc_state_weights(
        base, cat, phase, contracts.DEFAULT_OVERSAMPLE
    )
    np.testing.assert_allclose(w_def, base, atol=1e-6)
    custom = dict(contracts.DEFAULT_OVERSAMPLE)
    custom["aerial_dense"] = 5.0
    w_custom = bc_model.compute_bc_state_weights(base, cat, phase, custom)
    np.testing.assert_allclose(w_custom, [1.0, 1.5, 5.0, 1.0], atol=1e-6)
    phase_inactive = phase.copy()
    phase_inactive[2] = contracts.PHASE_KICKOFF
    w_inactive = bc_model.compute_bc_state_weights(base, cat, phase_inactive, custom)
    assert w_inactive[2] == 0.0
    # Unmaterialized base (all ones) applies configured factors directly.
    w_unmat = bc_model.compute_bc_state_weights(
        np.ones(4, dtype=np.float32), cat, phase, contracts.DEFAULT_OVERSAMPLE
    )
    np.testing.assert_allclose(w_unmat, [1.0, 1.5, 2.5, 1.0], atol=1e-6)

    # Pseudo target normalisation + hard fallback.
    probs = np.zeros((3, 90), dtype=np.float16)
    probs[0, 4] = 0.75
    probs[0, 5] = 0.25
    probs[1, :] = 0.0  # invalid soft distribution -> fallback to one-hot top1
    probs[2, 0] = np.nan
    top1 = np.array([4, 7, 9], dtype=np.uint8)
    targets, usable, fallback = bc_model.normalize_pseudo_targets(probs, top1)
    assert fallback == 2
    np.testing.assert_array_equal(usable, [True, True, True])
    np.testing.assert_allclose(targets[0], probs[0].astype(np.float32), atol=1e-6)
    assert targets[1, 7] == 1.0 and targets[1].sum() == pytest.approx(1.0)
    assert targets[2, 9] == 1.0 and targets[2].sum() == pytest.approx(1.0)
    valid = np.array([1, 0, 1], dtype=np.uint8)
    _, usable2, _ = bc_model.normalize_pseudo_targets(probs, top1, valid)
    np.testing.assert_array_equal(usable2, [True, False, True])


# ---------------------------------------------------------------------------
# Synthetic dataset fixtures + CLI integration tests
# ---------------------------------------------------------------------------
def _write_synthetic_dataset(root: Path) -> tuple[Path, Path]:
    rld_root = root / "rld1"
    psl_root = root / "psl"
    (rld_root / "shards").mkdir(parents=True, exist_ok=True)
    (psl_root / "shards").mkdir(parents=True, exist_ok=True)
    cars = 2
    n_shards = 2
    n_episodes = 4
    states_per_ep = 8
    states_per_shard = n_episodes * states_per_ep
    rld_shards_meta = []
    psl_shards_meta = []
    for shard in range(n_shards):
        rng = np.random.default_rng(1000 + shard)
        states = np.zeros((states_per_shard, contracts.floats_per_state(cars)), dtype=np.float32)
        phase = np.full((states_per_shard,), contracts.PHASE_ACTIVE, dtype=np.uint8)
        # Non-active phases must be excluded from training/eval.
        phase[3] = contracts.PHASE_KICKOFF
        phase[11] = contracts.PHASE_GOAL
        for i in range(states_per_shard):
            ball_z = 200.0 + 80.0 * (i % 5)
            states[i, 0:3] = [float(rng.uniform(-1500, 1500)), float(rng.uniform(-2500, 2500)), ball_z]
            states[i, 3:6] = rng.normal(0.0, 400.0, size=3)
            states[i, 6:9] = rng.normal(0.0, 1.0, size=3)
            for c in range(cars):
                base = 9 + 14 * c
                team = 0 if c == 0 else 1
                states[i, base : base + 3] = [
                    float(rng.uniform(-2000, 2000)),
                    float(rng.uniform(-4000, -500) if team == 0 else rng.uniform(500, 4000)),
                    17.0 if (i + c) % 3 == 0 else 120.0 + 40.0 * ((i + c) % 4),
                ]
                states[i, base + 3 : base + 6] = rng.normal(0.0, 500.0, size=3)
                q = rng.normal(size=4)
                states[i, base + 6 : base + 10] = q / np.linalg.norm(q)
                states[i, base + 10 : base + 13] = rng.normal(0.0, 1.0, size=3)
                states[i, base + 13] = float(rng.uniform(0.0, 100.0))
        time_s = np.tile(np.arange(states_per_ep, dtype=np.float32) / 15.0, n_episodes)
        episode_offsets = np.arange(0, states_per_shard + 1, states_per_ep, dtype=np.int64)
        category_mask = np.zeros((states_per_shard,), dtype=np.uint16)
        for i in range(states_per_shard):
            mask = 0
            if i % 3 == 0:
                mask |= 1 << 0
            if i % 4 == 0:
                mask |= 1 << 2
            if i % 5 == 0:
                mask |= 1 << 7
            if i % 7 == 0:
                mask |= 1 << 4
            category_mask[i] = mask
        sample_weight_base = contracts.compute_sample_weights(
            category_mask, phase, contracts.DEFAULT_OVERSAMPLE
        )
        replay_hash = np.array(
            [0xA000 + shard * 100 + e for e in range(n_episodes)], dtype=np.uint64
        )
        rld_path = rld_root / "shards" / f"shard_{shard:05d}.rld1"
        rld_info = contracts.write_rld1(
            rld_path,
            states=states,
            time_s=time_s,
            phase=phase,
            category_mask=category_mask,
            sample_weight_base=sample_weight_base,
            episode_offsets=episode_offsets,
            replay_hash=replay_hash,
            meta={
                "mode": "1v1",
                "cars_per_env": cars,
                "num_episodes": n_episodes,
                "tick_skip": 8,
                "source": "synthetic_test",
            },
        )

        n_rows = states_per_shard * cars
        rows = np.arange(n_rows, dtype=np.int64)
        top1 = ((rows + shard * 7) % 90).astype(np.uint8)
        probs = np.zeros((n_rows, 90), dtype=np.float32)
        for r in range(n_rows):
            a = int(top1[r])
            probs[r, a] = 0.80
            probs[r, (a + 1) % 90] = 0.15
            probs[r, (a + 2) % 90] = 0.05
        # Make one row invalid and one row fall back to hard top1 (zero probs).
        invalid_row = 5 * cars + 0
        fallback_row = 6 * cars + 1
        valid = np.ones((n_rows,), dtype=np.uint8)
        valid[invalid_row] = 0
        if shard == 0:
            probs[fallback_row, :] = 0.0
        probs = probs.astype(np.float16)
        confidence = (0.8 + 0.01 * (rows % 10)).astype(np.float32)
        p = probs.astype(np.float32)
        p_safe = np.where(p > 0, p, 1.0)
        entropy = (-(p * np.log(p_safe)).sum(axis=1)).astype(np.float32)
        psl_path = psl_root / "shards" / f"shard_{shard:05d}.psl1"
        psl_info = contracts.write_psl1(
            psl_path,
            probs=probs,
            top1=top1,
            confidence=confidence,
            entropy=entropy,
            valid=valid,
            meta={
                "cars_per_env": cars,
                "num_states": states_per_shard,
                "num_episodes": n_episodes,
                "source": "synthetic_test",
            },
        )
        rld_shards_meta.append(
            {
                "file": f"shards/shard_{shard:05d}.rld1",
                "sha256": rld_info["sha256"],
                "num_states": states_per_shard,
                "num_episodes": n_episodes,
            }
        )
        psl_shards_meta.append(
            {
                "file": f"shards/shard_{shard:05d}.psl1",
                "sha256": psl_info["sha256"],
                "num_states": states_per_shard,
            }
        )

    contracts.write_json_atomic(
        rld_root / "manifest.json",
        {
            "format": "RLD1",
            "version": 1,
            "mode": "1v1",
            "cars_per_env": cars,
            "num_states": n_shards * states_per_shard,
            "num_episodes": n_shards * n_episodes,
            "shards": rld_shards_meta,
        },
    )
    contracts.write_json_atomic(
        psl_root / "manifest.json",
        {
            "format": "PSL1",
            "version": 1,
            "cars_per_env": cars,
            "shards": psl_shards_meta,
        },
    )
    return rld_root, psl_root


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("imit_bc_fixture")
    return _write_synthetic_dataset(base)


def _run_cli(script: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_sampler_deterministic_and_weighted(
    synthetic_dataset: tuple[Path, Path],
) -> None:
    rld_root, psl_root = synthetic_dataset
    pairs, _, _ = bc_model.discover_shard_pairs(rld_root, psl_root)
    kwargs = dict(
        epoch=0,
        seed=7,
        val_fraction=0.1,
        cars_per_env=2,
        obs_dim=89,
        oversample=contracts.DEFAULT_OVERSAMPLE,
        batch_size=8,
        max_samples=None,
        min_confidence=0.0,
    )
    b1 = list(bc_model.iter_train_batches(pairs, **kwargs))
    b2 = list(bc_model.iter_train_batches(pairs, **kwargs))
    assert len(b1) == len(b2) > 0
    for x, y in zip(b1, b2):
        for key in x:
            assert torch.equal(x[key], y[key]), key
    b3 = list(bc_model.iter_train_batches(pairs, **{**kwargs, "seed": 8}))
    assert any(
        not torch.equal(x["obs"], y["obs"]) for x, y in zip(b1, b3)
    ), "different seeds should change sampler order"
    # Verified filters: only active valid rows remain, no NaNs in obs/targets.
    total = sum(int(b["obs"].shape[0]) for b in b1)
    split_summary = bc_model.count_shard_rows(
        pairs[0],
        val_fraction=0.1,
        cars_per_env=2,
        train_min_confidence=0.0,
        oversample=contracts.DEFAULT_OVERSAMPLE,
    )
    # Shard 0: 3 train episodes x 8 states = 24 states, minus 2 inactive phases
    # (kickoff index 3, goal index 11) = 22 states x 2 agents = 44 rows, minus
    # 1 invalid PSL row (state 5 agent 0) = 43 rows.
    assert split_summary["train"] == 43
    assert total == 86
    for batch in b1:
        assert bool(torch.isfinite(batch["obs"]).all())
        assert bool(torch.isfinite(batch["targets"]).all())
        assert float(batch["weights"].min()) > 0.0


@pytest.fixture(scope="module")
def trained_bc_run(
    synthetic_dataset: tuple[Path, Path], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    rld_root, psl_root = synthetic_dataset
    out = tmp_path_factory.mktemp("bc_cli_run") / "bc"
    res = _run_cli(
        TRAIN_SCRIPT,
        [
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--dataset",
            str(rld_root),
            "--pseudo",
            str(psl_root),
            "--out",
            str(out),
            "--steps",
            "3",
            "--hidden-dims",
            "16,16",
            "--batch-size",
            "32",
            "--device",
            "cpu",
            "--amp",
            "bf16",
            "--seed",
            "7",
        ],
    )
    assert res.returncode == 0, res.stderr
    return out


def test_training_cli_smoke_determinism_and_resume(
    synthetic_dataset: tuple[Path, Path],
    trained_bc_run: Path,
    tmp_path: Path,
) -> None:
    rld_root, psl_root = synthetic_dataset
    out1 = trained_bc_run
    out2 = tmp_path / "bc_run2"
    for fname in ("policy.npz", "metadata.json", "bc_state.pt", "manifest.json", "report.json"):
        assert (out1 / fname).is_file(), fname

    state1, meta1 = contracts.read_policy_npz(out1 / "policy.npz")
    expected_keys = {
        "policy.0.weight": (16, 89),
        "policy.0.bias": (16,),
        "policy.1.weight": (16,),
        "policy.1.bias": (16,),
        "policy.3.linear.weight": (16, 16),
        "policy.3.linear.bias": (16,),
        "policy.3.layer_norm.weight": (16,),
        "policy.3.layer_norm.bias": (16,),
        "policy.4.weight": (90, 16),
        "policy.4.bias": (90,),
    }
    assert set(state1) == set(expected_keys)
    for key, shape in expected_keys.items():
        assert state1[key].shape == shape
        assert np.all(np.isfinite(state1[key]))
    assert meta1["obs_dim"] == 89
    assert meta1["num_actions"] == 90
    assert meta1["policy_layer_sizes"] == [16, 16]
    assert meta1["activation"] == "silu"
    assert meta1["layer_norm"] is True and meta1["residual"] is True
    assert meta1["shared_head"] is False and meta1["shared_head_layers"] == []
    assert meta1["add_output_layer"] is True
    assert meta1["mode"] == "1v1" and meta1["normalize_obs"] is False
    assert meta1["steps"] == 3
    assert meta1["epochs"] == 1
    assert meta1["dataset"] == str(rld_root.resolve())
    assert meta1["pseudo"] == str(psl_root.resolve())
    assert meta1["amp"] == "none"  # bf16 requested on CPU -> disabled
    assert meta1["amp_requested"] == "bf16"
    assert "val_metrics" in meta1 and "oversample" in meta1
    assert meta1["val_metrics"]["valid_rows"] > 0
    assert meta1["val_metrics"]["finite"] is True
    assert meta1["oversample"] == contracts.DEFAULT_OVERSAMPLE

    manifest = contracts.read_json(out1 / "manifest.json")
    report = contracts.read_json(out1 / "report.json")
    assert manifest["files"]["policy.npz"]["sha256"] == contracts.sha256_file(
        out1 / "policy.npz"
    )
    assert manifest["files"]["bc_state.pt"]["sha256"] == contracts.sha256_file(
        out1 / "bc_state.pt"
    )
    assert manifest["files"]["metadata.json"]["sha256"] == contracts.sha256_file(
        out1 / "metadata.json"
    )
    assert report["finite"] is True
    assert report["steps"] == 3
    assert report["val_metrics"]["valid_rows"] > 0
    assert report["val_metrics"]["finite"] is True
    assert 0.0 <= report["val_metrics"]["accuracy"] <= 1.0
    assert contract_finite(report["val_metrics"])
    for name in contracts.CATEGORY_NAMES:
        assert name in report["val_metrics"]["per_category"]
    assert report["runtime_sec"] >= 0.0
    assert report["val_loader"]["rows_evaluated"] == report["val_metrics"]["valid_rows"]

    # Deterministic rerun with same seed produces identical exported weights.
    rc2 = train_bc.main(
        [
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--dataset",
            str(rld_root),
            "--pseudo",
            str(psl_root),
            "--out",
            str(out2),
            "--steps",
            "3",
            "--hidden-dims",
            "16,16",
            "--batch-size",
            "32",
            "--device",
            "cpu",
            "--amp",
            "bf16",
            "--seed",
            "7",
        ]
    )
    assert rc2 == 0
    state2, meta2 = contracts.read_policy_npz(out2 / "policy.npz")
    assert set(state2) == set(state1)
    for key in state1:
        np.testing.assert_allclose(state1[key], state2[key], rtol=0.0, atol=1e-6)
    assert contracts.sha256_file(out1 / "policy.npz") == contracts.sha256_file(
        out2 / "policy.npz"
    )
    assert meta1 == meta2
    report2 = contracts.read_json(out2 / "report.json")
    assert report2["val_metrics"]["accuracy"] == pytest.approx(
        report["val_metrics"]["accuracy"], abs=1e-9
    )
    assert report2["val_metrics"]["ce"] == pytest.approx(
        report["val_metrics"]["ce"], abs=1e-6
    )

    # Resume from run1 state (epoch 0 completed) for one more epoch -> continues.
    out_resume = tmp_path / "bc_resume"
    rc3 = train_bc.main(
        [
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--out",
            str(out_resume),
            "--resume",
            str(out1),
            "--epochs",
            "2",
            "--steps",
            "5",
            "--hidden-dims",
            "16,16",
            "--batch-size",
            "32",
            "--device",
            "cpu",
            "--amp",
            "none",
            "--seed",
            "7",
        ]
    )
    assert rc3 == 0
    state3, meta3 = contracts.read_policy_npz(out_resume / "policy.npz")
    assert meta3["steps"] == 5
    assert meta3["epochs"] == 2
    assert any(not np.array_equal(state1[k], state3[k]) for k in state1)
    assert contracts.read_json(out_resume / "report.json")["finite"] is True
    assert contracts.read_json(out_resume / "manifest.json")["training"]["steps"] == 5


def test_training_cli_overrides_no_residual_no_ln_min_conf_and_max_samples(
    synthetic_dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    rld_root, psl_root = synthetic_dataset
    out = tmp_path / "bc_overrides"
    rc = train_bc.main(
        [
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--dataset",
            str(rld_root),
            "--pseudo",
            str(psl_root),
            "--out",
            str(out),
            "--steps",
            "1",
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--hidden-dims",
            "8,8",
            "--activation",
            "gelu",
            "--no-residual",
            "--no-layer-norm",
            "--max-samples",
            "25",
            "--device",
            "cpu",
            "--amp",
            "none",
            "--seed",
            "5",
        ]
    )
    assert rc == 0
    state, meta = contracts.read_policy_npz(out / "policy.npz")
    assert meta["policy_layer_sizes"] == [8, 8]
    assert meta["activation"] == "gelu"
    assert meta["layer_norm"] is False
    assert meta["residual"] is False
    assert meta["steps"] == 1 and meta["epochs"] == 1
    assert meta["train_rows"] == 25  # capped by --max-samples
    assert meta["val_rows"] == 25
    # Plain Linear -> Activation layout without LayerNorm/residual blocks.
    assert set(state) == {
        "policy.0.weight",
        "policy.0.bias",
        "policy.2.weight",
        "policy.2.bias",
        "policy.4.weight",
        "policy.4.bias",
    }
    assert state["policy.0.weight"].shape == (8, 89)
    assert state["policy.2.weight"].shape == (8, 8)
    assert state["policy.4.weight"].shape == (90, 8)
    report = contracts.read_json(out / "report.json")
    assert report["finite"] is True
    assert report["train_rows"] == 25 and report["val_rows"] == 25

    # --min-confidence filters training rows only (val still uses min_confidence=0).
    out_conf = tmp_path / "bc_min_conf"
    rc2 = train_bc.main(
        [
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--dataset",
            str(rld_root),
            "--pseudo",
            str(psl_root),
            "--out",
            str(out_conf),
            "--steps",
            "1",
            "--batch-size",
            "8",
            "--hidden-dims",
            "8",
            "--min-confidence",
            "0.85",
            "--device",
            "cpu",
            "--amp",
            "none",
            "--seed",
            "5",
        ]
    )
    assert rc2 == 0
    report_conf = contracts.read_json(out_conf / "report.json")
    assert 0 < report_conf["train_rows"] < 86
    assert report_conf["val_rows"] == 32
    assert report_conf["finite"] is True


def contract_finite(obj: object) -> bool:
    return bc_model.all_numeric_finite(obj)


def test_evaluate_cli_and_sim_report_merge(
    synthetic_dataset: tuple[Path, Path], trained_bc_run: Path, tmp_path: Path
) -> None:
    rld_root, psl_root = synthetic_dataset
    train_out = trained_bc_run

    eval_out = tmp_path / "eval_report.json"
    res_eval = _run_cli(
        EVAL_SCRIPT,
        [
            "--checkpoint",
            str(train_out),
            "--out",
            str(eval_out),
            "--batch-size",
            "16",
            "--device",
            "cpu",
        ],
    )
    assert res_eval.returncode == 0, res_eval.stderr
    report = contracts.read_json(eval_out)
    assert report["tool"] == "evaluate_bc"
    assert report["finite"] is True
    assert report["offline_finite"] is True
    assert report["split"] == "val"
    assert report["checkpoint"]["metadata"]["policy_layer_sizes"] == [16, 16]
    assert report["checkpoint"]["policy_npz_sha256"] == contracts.sha256_file(
        train_out / "policy.npz"
    )
    assert report["model"]["param_count"] > 0
    assert report["model"]["mode"] == "1v1"
    assert "manifest_sha256" in report["dataset_hashes"]
    assert len(report["dataset_hashes"]["shards"]) == 2
    assert "manifest_sha256" in report["psl_hashes"]
    metrics = report["metrics"]
    assert contract_finite(metrics)
    assert metrics["valid_rows"] > 0
    assert metrics["finite"] is True
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["top3_accuracy"] <= 1.0
    assert metrics["ce"] > 0.0
    assert set(metrics["per_category"]) == set(contracts.CATEGORY_NAMES)
    assert sum(metrics["predicted_action_histogram"]) == metrics["valid_rows"]
    assert len(metrics["predicted_action_top"]) == 10
    for key in ("confidence_stats", "entropy_stats", "predicted_entropy_stats"):
        assert metrics[key]["n"] == metrics["valid_rows"]
        assert contract_finite(metrics[key])
    assert report["simulator"] is None
    assert report["simulator_finite"] is None

    # Evaluation metrics should match the validation metrics saved by training
    # (same deterministic val split and weights).
    train_report = contracts.read_json(train_out / "report.json")
    assert metrics["valid_rows"] == train_report["val_metrics"]["valid_rows"]
    assert metrics["accuracy"] == pytest.approx(
        train_report["val_metrics"]["accuracy"], abs=1e-6
    )
    assert metrics["ce"] == pytest.approx(train_report["val_metrics"]["ce"], abs=1e-5)

    # Explicit dataset/pseudo args + --max-samples cap.
    eval_cap_out = tmp_path / "eval_cap.json"
    rc_cap = evaluate_bc.main(
        [
            "--checkpoint",
            str(train_out / "policy.npz"),
            "--dataset",
            str(rld_root),
            "--pseudo",
            str(psl_root),
            "--out",
            str(eval_cap_out),
            "--batch-size",
            "4",
            "--device",
            "cpu",
            "--max-samples",
            "5",
        ]
    )
    assert rc_cap == 0
    cap_report = contracts.read_json(eval_cap_out)
    assert cap_report["metrics"]["valid_rows"] <= 5
    assert cap_report["rows"]["valid_rows"] == cap_report["metrics"]["valid_rows"]
    assert cap_report["finite"] is True

    # Simulator eval report merge (pass-through + finite checks).
    sim_path = tmp_path / "sim_eval.json"
    sim_payload = {
        "guard_winrate": 0.55,
        "guard_freestyle_score": 0.42,
        "guard_episodes": 100,
        "touches_per_min": 12.5,
        "nested": {"nan_count": 0, "vram_mb": 4096.0},
    }
    sim_path.write_text(json.dumps(sim_payload), encoding="utf-8")
    merged_out = tmp_path / "eval_merged.json"
    rc_merged = evaluate_bc.main(
        [
            "--checkpoint",
            str(train_out),
            "--out",
            str(merged_out),
            "--batch-size",
            "16",
            "--device",
            "cpu",
            "--sim-report",
            str(sim_path),
        ]
    )
    assert rc_merged == 0
    merged = contracts.read_json(merged_out)
    assert merged["simulator"] == sim_payload
    assert merged["simulator_finite"] is True
    assert merged["simulator_nonfinite_paths"] == []
    assert merged["simulator_sha256"] == contracts.sha256_file(sim_path)
    assert merged["finite"] is True

    # Non-finite simulator values are flagged; report remains strict JSON (nulls).
    sim_bad = tmp_path / "sim_bad.json"
    sim_bad.write_text(
        '{"guard_freestyle_score": NaN, "guard_winrate": 0.5, "ok": 1.0}',
        encoding="utf-8",
    )
    merged_bad_out = tmp_path / "eval_merged_bad.json"
    rc_bad = evaluate_bc.main(
        [
            "--checkpoint",
            str(train_out),
            "--out",
            str(merged_bad_out),
            "--batch-size",
            "16",
            "--device",
            "cpu",
            "--sim-report",
            str(sim_bad),
        ]
    )
    assert rc_bad == 0
    text = merged_bad_out.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    merged_bad = json.loads(text)
    assert merged_bad["simulator"]["guard_freestyle_score"] is None
    assert merged_bad["simulator"]["guard_winrate"] == 0.5
    assert merged_bad["simulator_finite"] is False
    assert merged_bad["offline_finite"] is True
    assert merged_bad["finite"] is False
    assert "guard_freestyle_score" in merged_bad["simulator_nonfinite_paths"][0]
