"""Tests for Phase 5B W2.2-W2.5: inverse-dynamics model, train_id CLI, label_replays CLI.

CPU-only, synthetic tiny fixtures, no external dataset, no GPU dependency.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
IMIT_DIR = REPO_ROOT / "tools" / "imit"
TRAIN_ID_SCRIPT = IMIT_DIR / "train_id.py"
LABEL_REPLAYS_SCRIPT = IMIT_DIR / "label_replays.py"

if str(IMIT_DIR) not in sys.path:
    sys.path.insert(0, str(IMIT_DIR))

import contracts  # noqa: E402
import id_model  # noqa: E402
import label_replays  # noqa: E402
import train_id  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _run_cli(script: Path, args: list[str]) -> "object":
    import subprocess

    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _make_random_states(
    n: int, cars_per_env: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f_dim = contracts.floats_per_state(cars_per_env)
    states = np.zeros((n, f_dim), dtype=np.float32)
    states[:, 0:3] = rng.uniform(
        [-2000, -3000, 90], [2000, 3000, 900], size=(n, 3)
    ).astype(np.float32)
    states[:, 3:6] = rng.uniform(-800, 800, size=(n, 3)).astype(np.float32)
    states[:, 6:9] = rng.uniform(-2, 2, size=(n, 3)).astype(np.float32)
    for c in range(cars_per_env):
        base = 9 + 14 * c
        states[:, base : base + 3] = rng.uniform(
            [-3000, -4000, 17], [3000, 4000, 700], size=(n, 3)
        ).astype(np.float32)
        states[:, base + 3 : base + 6] = rng.uniform(
            -1000, 1000, size=(n, 3)
        ).astype(np.float32)
        q = rng.normal(size=(n, 4)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        states[:, base + 6 : base + 10] = q
        states[:, base + 10 : base + 13] = rng.uniform(
            -3, 3, size=(n, 3)
        ).astype(np.float32)
        states[:, base + 13] = rng.uniform(0, 100, size=n).astype(np.float32)
    next_states = states.copy()
    next_states[:, 3:6] += rng.uniform(-200, 200, size=(n, 3)).astype(np.float32)
    agent_idx = (np.arange(n) % cars_per_env).astype(np.uint8)
    return states, next_states, agent_idx


def _make_synthetic_idg1(
    root: Path, rows_per_shard: int = 160, cars_per_env: int = 2
) -> dict:
    """Two IDG1 shards with a learnable delta -> action-class mapping.

    Mutators 5 (aerial-like), 0 and 1 are present with ~1/3 rows each so the
    deterministic split is stratified by mutator.  Action class ``k`` in
    0..5 writes a distinct delta pattern into ball velocity and the focus car.
    """
    rng = np.random.default_rng(7)
    f_dim = contracts.floats_per_state(cars_per_env)
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir(parents=True, exist_ok=True)
    pattern = np.array(
        [[200.0 * (k + 1), 100.0 * (k - 2), 50.0 * (k + 1)] for k in range(6)],
        dtype=np.float32,
    )
    shard_entries = []
    total_rows = 0
    for si in range(2):
        n = rows_per_shard
        states, next_states, agent_idx = _make_random_states(
            n, cars_per_env, seed=100 + si
        )
        labels = rng.integers(0, 6, size=n).astype(np.uint8)
        u = rng.random(n)
        mutator_id = np.where(u < 0.34, 5, np.where(u < 0.67, 0, 1)).astype(np.uint8)
        for i in range(n):
            k = int(labels[i])
            a = int(agent_idx[i])
            next_states[i, 3:6] += pattern[k]
            car_base = 9 + 14 * a
            next_states[i, car_base : car_base + 3] += pattern[k] * 0.5
            next_states[i, car_base + 13] -= 1.0 + k
        rel = f"shards/shard_{si:05d}.idg1"
        res = contracts.write_idg1(
            root / rel,
            states=states,
            next_states=next_states,
            actions=labels,
            mutator_id=mutator_id,
            agent_idx=agent_idx,
            meta={
                "mode": "1v1",
                "cars_per_env": cars_per_env,
                "floats_per_state": f_dim,
                "shard_index": si,
            },
        )
        shard_entries.append(
            {
                "file": rel,
                "rows": n,
                "bytes": int(res["bytes"]),
                "sha256": str(res["sha256"]),
            }
        )
        total_rows += n
    manifest = {
        "format": "IDG1-DATASET",
        "version": 1,
        "mode": "1v1",
        "cars_per_env": cars_per_env,
        "floats_per_state": f_dim,
        "total_rows": total_rows,
        "shards": shard_entries,
    }
    contracts.write_json_atomic(root / "manifest.json", manifest)
    return manifest


def _make_synthetic_rld1(root: Path) -> dict:
    """Two RLD1 shards, cars_per_env=2, 2+1 episodes, active/kickoff/goal/paused.

    Shard 0 (14 states): ep1 indices 0..7 with phases
    ``[active, active, active, active, kickoff, active, active, goal]``;
    ep2 indices 8..13 with phases
    ``[active, active, active, paused, active, active]``.
    Valid transition states (active->active inside episode): 0,1,2,5,8,9,12.

    Shard 1 (5 states, one episode all active) with state 2 non-finite; valid
    transition states: 0 and 3.  Total valid states = 9 -> 18 valid rows.
    """
    cars = 2
    f_dim = contracts.floats_per_state(cars)
    root.mkdir(parents=True, exist_ok=True)
    (root / "shards").mkdir(parents=True, exist_ok=True)

    def make_states(n: int, seed: int) -> np.ndarray:
        st, _, _ = _make_random_states(n, cars, seed=seed)
        # identity quats for deterministic geometry
        for c in range(cars):
            base = 9 + 14 * c
            st[:, base + 6 : base + 10] = np.array(
                [1.0, 0.0, 0.0, 0.0], dtype=np.float32
            )
        return st

    st0 = make_states(14, seed=101)
    phase0 = np.array(
        [0, 0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 3, 0, 0], dtype=np.uint8
    )
    off0 = np.array([0, 8, 14], dtype=np.int64)
    mask0 = np.array(
        [0, 8, 0, 0, 0, 4, 0, 8, 0, 0, 0, 0, 0, 16], dtype=np.uint16
    )
    weight0 = contracts.compute_sample_weights(mask0, phase0)
    res0 = contracts.write_rld1(
        root / "shards" / "shard_00000.rld1",
        states=st0,
        time_s=np.arange(14, dtype=np.float32) / 15.0,
        phase=phase0,
        category_mask=mask0,
        sample_weight_base=weight0,
        episode_offsets=off0,
        replay_hash=np.array([0xAAAA, 0xBBBB], dtype=np.uint64),
        meta={"mode": "1v1", "cars_per_env": cars, "num_episodes": 2, "shard_index": 0},
    )

    st1 = make_states(5, seed=202)
    st1[2, 3] = np.nan  # non-finite state poisons transitions 1->2 and 2->3
    phase1 = np.zeros(5, dtype=np.uint8)
    off1 = np.array([0, 5], dtype=np.int64)
    mask1 = np.zeros(5, dtype=np.uint16)
    weight1 = contracts.compute_sample_weights(mask1, phase1)
    res1 = contracts.write_rld1(
        root / "shards" / "shard_00001.rld1",
        states=st1,
        time_s=np.arange(5, dtype=np.float32) / 15.0,
        phase=phase1,
        category_mask=mask1,
        sample_weight_base=weight1,
        episode_offsets=off1,
        replay_hash=np.array([0xCCCC], dtype=np.uint64),
        meta={"mode": "1v1", "cars_per_env": cars, "num_episodes": 1, "shard_index": 1},
    )

    manifest = {
        "format": "RLD1-DATASET",
        "version": 1,
        "mode": "1v1",
        "cars_per_env": cars,
        "total_states": 19,
        "num_episodes": 3,
        "shards": [
            {
                "file": "shards/shard_00000.rld1",
                "states": 14,
                "bytes": int(res0["bytes"]),
                "sha256": str(res0["sha256"]),
            },
            {
                "file": "shards/shard_00001.rld1",
                "states": 5,
                "bytes": int(res1["bytes"]),
                "sha256": str(res1["sha256"]),
            },
        ],
    }
    contracts.write_json_atomic(root / "manifest.json", manifest)
    return {
        "manifest": manifest,
        "st0": st0,
        "st1": st1,
        "f_dim": f_dim,
    }


def _train_cli_args(data_dir: Path, out_dir: Path, extra: list[str] | None = None) -> list[str]:
    args = [
        "--data",
        str(data_dir),
        "--out",
        str(out_dir),
        "--device",
        "cpu",
        "--epochs",
        "2",
        "--max-samples",
        "128",
        "--hidden-dims",
        "32,32",
        "--batch-size",
        "64",
        "--seed",
        "42",
        "--val-frac",
        "0.1",
        "--amp",
        "bf16",
    ]
    if extra:
        args.extend(extra)
    return args


def _label_cli_args(
    rld_dir: Path, ckpt_dir: Path, out_dir: Path, min_conf: str = "0.0"
) -> list[str]:
    return [
        "--dataset",
        str(rld_dir),
        "--id-checkpoint",
        str(ckpt_dir),
        "--out",
        str(out_dir),
        "--batch-size",
        "8",
        "--min-confidence",
        min_conf,
        "--device",
        "cpu",
    ]


@pytest.fixture(scope="module")
def trained_env(tmp_path_factory: pytest.TempPathFactory) -> dict:
    base = tmp_path_factory.mktemp("imit_id")
    data_dir = base / "idg1_1v1"
    _make_synthetic_idg1(data_dir)
    ckpt_dir = base / "id_ckpt"
    args = _train_cli_args(data_dir, ckpt_dir)
    res = _run_cli(TRAIN_ID_SCRIPT, args)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    return {
        "base": base,
        "data_dir": data_dir,
        "ckpt_dir": ckpt_dir,
        "train_args": args,
        "stdout": res.stdout,
    }


# ---------------------------------------------------------------------------
# Feature builder tests
# ---------------------------------------------------------------------------
def test_pair_features_shapes_finite_and_deterministic() -> None:
    for cars in (1, 2, 4, 6):
        states, next_states, agent_idx = _make_random_states(
            9, cars, seed=31 + cars
        )
        feats = id_model.pair_features(states, next_states, agent_idx)
        expected_dim = 3 * (9 + 17 * cars) + 8
        assert id_model.feature_dim(cars) == expected_dim
        assert feats.shape == (9, expected_dim)
        assert feats.dtype == np.float32
        assert np.all(np.isfinite(feats))
        feats2 = id_model.pair_features(states, next_states, agent_idx)
        assert np.array_equal(feats, feats2)  # deterministic

        # All-agents grouped builder matches per-agent pair_features exactly.
        grouped = id_model.pair_features_all_agents(states, next_states, cars)
        assert grouped.shape == (9 * cars, expected_dim)
        for i in range(3):
            for a in range(cars):
                single = id_model.pair_features(
                    states[i : i + 1],
                    next_states[i : i + 1],
                    np.array([a], dtype=np.int64),
                )
                assert np.array_equal(grouped[i * cars + a], single[0])

    # Invalid agent index is rejected.
    states, next_states, _ = _make_random_states(3, 2, seed=1)
    with pytest.raises(ValueError):
        id_model.pair_features(states, next_states, np.array([0, 2, 1]))


def test_pair_features_scaling_layout_and_sanitization() -> None:
    cars = 2
    f_dim = contracts.floats_per_state(cars)
    s0 = np.zeros((1, f_dim), dtype=np.float32)
    s0[0, 0:3] = [4096.0, 5120.0, 2044.0]  # ball pos -> 1
    s0[0, 3:6] = [2300.0, -2300.0, 0.0]  # ball vel
    s0[0, 6:9] = [6.0, 0.0, -3.0]  # ball angvel
    for c in range(cars):
        base = 9 + 14 * c
        s0[0, base : base + 3] = [4096.0, 5120.0, 2044.0]
        s0[0, base + 3 : base + 6] = [2300.0, 0.0, 0.0]
        s0[0, base + 6 : base + 10] = [1.0, 0.0, 0.0, 0.0]  # identity quat
        s0[0, base + 10 : base + 13] = [5.5, 0.0, 0.0]
        s0[0, base + 13] = 100.0
    s1 = s0.copy()
    s1[0, 0:3] += [4096.0, 0.0, 0.0]  # ball x: 1 -> 2

    scaled = id_model.scale_state(s0, cars)
    assert scaled.shape == (1, 9 + 17 * cars)
    assert np.allclose(scaled[0, 0:3], [1.0, 1.0, 1.0])
    assert np.allclose(scaled[0, 3:6], [1.0, -1.0, 0.0])
    assert np.allclose(scaled[0, 6:9], [1.0, 0.0, -0.5])
    base0 = 9
    assert np.allclose(scaled[0, base0 : base0 + 3], [1.0, 1.0, 1.0])
    assert np.allclose(scaled[0, base0 + 3 : base0 + 6], [1.0, 0.0, 0.0])
    assert np.allclose(scaled[0, base0 + 6 : base0 + 9], [1.0, 0.0, 0.0])  # fwd
    assert np.allclose(scaled[0, base0 + 9 : base0 + 12], [0.0, 0.0, 1.0])  # up
    assert np.allclose(scaled[0, base0 + 12 : base0 + 15], [1.0, 0.0, 0.0])
    assert scaled[0, base0 + 15] == pytest.approx(1.0)
    assert scaled[0, base0 + 16] == pytest.approx(1.0)  # blue/even
    base1 = 9 + 17
    assert scaled[0, base1 + 16] == pytest.approx(-1.0)  # orange/odd

    # 90 degree yaw quaternion rotates forward +X -> +Y, up stays +Z.
    q = np.array([[np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]], dtype=np.float32)
    fwd, up = id_model.quat_to_forward_up(q)
    assert np.allclose(fwd[0], [0.0, 1.0, 0.0], atol=1e-6)
    assert np.allclose(up[0], [0.0, 0.0, 1.0], atol=1e-6)
    # Zero quaternion falls back to identity deterministically.
    fwd0, up0 = id_model.quat_to_forward_up(np.zeros((1, 4), dtype=np.float32))
    assert np.allclose(fwd0[0], [1.0, 0.0, 0.0])
    assert np.allclose(up0[0], [0.0, 0.0, 1.0])

    feats = id_model.pair_features(
        s0, s1, np.array([1], dtype=np.int64)
    )
    assert feats.shape == (1, id_model.feature_dim(cars))
    s_dim = 9 + 17 * cars
    # s_t layout, s_{t+1} layout, and delta = next - current.
    assert np.allclose(feats[0, :s_dim], scaled[0])
    assert np.allclose(feats[0, s_dim : 2 * s_dim], id_model.scale_state(s1, cars)[0])
    assert np.allclose(
        feats[0, 2 * s_dim : 3 * s_dim],
        id_model.scale_state(s1, cars)[0] - scaled[0],
    )
    assert np.array_equal(
        feats[0, 3 * s_dim : 3 * s_dim + 8],
        np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    # Non-finite raw states are sanitized: output stays finite.
    bad = s0.copy()
    bad[0, 0] = np.nan
    bad[0, 5] = np.inf
    bad[0, 9 + 6 : 9 + 10] = np.nan
    bad_feats = id_model.pair_features(bad, s1, np.array([0]))
    assert np.all(np.isfinite(bad_feats))

    # build_pair_feature_matrix matches chunked pair_features.
    states, next_states, agent_idx = _make_random_states(13, 2, seed=77)
    full = id_model.build_pair_feature_matrix(
        states, next_states, agent_idx, chunk_rows=4
    )
    direct = id_model.pair_features(states, next_states, agent_idx)
    assert np.array_equal(full, direct)


# ---------------------------------------------------------------------------
# Model / metrics tests
# ---------------------------------------------------------------------------
def test_inverse_dynamics_net_variants_and_metrics() -> None:
    default_model = id_model.InverseDynamicsNet(input_dim=8)
    assert default_model.get_config() == {
        "input_dim": 8,
        "hidden_dims": [512, 512, 256],
        "num_actions": 90,
        "activation": "silu",
        "layer_norm": True,
        "residual": True,
    }
    assert len(default_model.hidden) == 3

    torch.manual_seed(0)
    x = torch.randn(7, 12)
    for activation in ("silu", "gelu", "relu", "tanh"):
        for residual, layer_norm in ((True, True), (False, False), (True, False)):
            model = id_model.InverseDynamicsNet(
                input_dim=12,
                hidden_dims=[16, 16, 8],
                activation=activation,
                layer_norm=layer_norm,
                residual=residual,
            )
            model.eval()
            logits = model(x)
            assert logits.shape == (7, 90)
            assert torch.isfinite(logits).all()
            probs = model.predict_proba(x)
            assert probs.shape == (7, 90)
            assert torch.isfinite(probs).all()
            assert (probs >= 0).all()
            assert torch.allclose(
                probs.sum(dim=-1), torch.ones(7), atol=1e-5
            )
            # Residual blocks only on same-width hidden layers beyond the first.
            assert isinstance(model.hidden[0], id_model._FeedForwardBlock)
            assert isinstance(model.hidden[1], id_model._ResidualBlock) is residual
            assert isinstance(model.hidden[2], id_model._FeedForwardBlock)
            if layer_norm:
                assert model.hidden[0].layer_norm is not None
                assert model.hidden[1].layer_norm is not None
                assert model.hidden[2].layer_norm is not None
            else:
                assert model.hidden[0].layer_norm is None
                assert model.hidden[1].layer_norm is None
                assert model.hidden[2].layer_norm is None

    # Residual skipped when widths differ between consecutive hidden layers.
    m_diff = id_model.InverseDynamicsNet(
        input_dim=6, hidden_dims=[16, 8, 8], residual=True
    )
    assert isinstance(m_diff.hidden[0], id_model._FeedForwardBlock)
    assert isinstance(m_diff.hidden[1], id_model._FeedForwardBlock)
    assert isinstance(m_diff.hidden[2], id_model._ResidualBlock)

    with pytest.raises(ValueError):
        id_model.InverseDynamicsNet(input_dim=6, hidden_dims=[8], activation="bogus")
    with pytest.raises(ValueError):
        id_model.InverseDynamicsNet(input_dim=0)
    with pytest.raises(ValueError):
        id_model.InverseDynamicsNet(input_dim=6, num_actions=89)

    # -- compute_metrics --
    rng = np.random.default_rng(3)
    logits_np = rng.normal(size=(64, 90)).astype(np.float32)
    labels_np = rng.integers(0, 90, size=64).astype(np.int64)
    metrics = id_model.compute_metrics(logits_np, labels_np)
    assert set(metrics) == {"loss", "nll", "top1", "top3", "top5", "entropy", "ece", "n"}
    assert metrics["n"] == 64
    for key in ("loss", "nll", "top1", "top3", "top5", "entropy", "ece"):
        assert np.isfinite(metrics[key])
    assert metrics["loss"] == pytest.approx(metrics["nll"])
    assert 0.0 <= metrics["top1"] <= metrics["top3"] <= metrics["top5"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["entropy"] > 0.0

    # Equivalent torch tensor inputs produce identical metrics.
    metrics_t = id_model.compute_metrics(
        torch.from_numpy(logits_np), torch.from_numpy(labels_np)
    )
    for key in ("loss", "top1", "top3", "top5", "entropy", "ece"):
        assert metrics_t[key] == pytest.approx(metrics[key], abs=1e-12)

    # Perfect predictions: top1=1, NLL~0, ECE~0, entropy~0.
    perfect_logits = np.full((5, 90), -10.0, dtype=np.float32)
    perfect_labels = np.array([0, 17, 45, 89, 3], dtype=np.int64)
    perfect_logits[np.arange(5), perfect_labels] = 10.0
    perfect = id_model.compute_metrics(perfect_logits, perfect_labels)
    assert perfect["top1"] == 1.0
    assert perfect["top3"] == 1.0
    assert perfect["top5"] == 1.0
    assert perfect["nll"] < 1e-6
    assert perfect["ece"] < 0.01

    # Single-class labels and uniform logits are handled gracefully.
    uniform_logits = np.zeros((4, 90), dtype=np.float64)
    same_class = np.zeros((4,), dtype=np.int64)
    single = id_model.compute_metrics(uniform_logits, same_class)
    assert single["n"] == 4
    assert single["top1"] == pytest.approx(1.0)
    assert single["top5"] == pytest.approx(1.0)
    assert single["entropy"] == pytest.approx(np.log(90.0), abs=1e-9)
    assert single["ece"] == pytest.approx(1.0 - 1.0 / 90.0, abs=1e-9)
    for key in ("loss", "nll", "top1", "top3", "top5", "entropy", "ece"):
        assert np.isfinite(single[key])
    # Same-class labels that never win argmax still yield finite metrics.
    single_miss = id_model.compute_metrics(uniform_logits, np.full((4,), 7, dtype=np.int64))
    assert single_miss["top1"] == 0.0
    assert single_miss["ece"] == pytest.approx(1.0 / 90.0, abs=1e-9)

    # Single sample.
    one = id_model.compute_metrics(logits_np[:1], labels_np[:1])
    assert one["n"] == 1
    for key in ("loss", "nll", "top1", "top3", "top5", "entropy", "ece"):
        assert np.isfinite(one[key])

    # Empty input -> finite zeros with n=0.
    empty = id_model.compute_metrics(
        np.empty((0, 90), dtype=np.float32), np.empty((0,), dtype=np.int64)
    )
    assert empty["n"] == 0
    for key in ("loss", "nll", "top1", "top3", "top5", "entropy", "ece"):
        assert empty[key] == 0.0 and np.isfinite(empty[key])


def test_gate_fields_and_aerial_identification() -> None:
    val = {"top1": 0.5, "top3": 0.8, "n": 10}
    aerial = {"top1": 0.7, "top3": 0.9, "nll": 1.2, "n": 5}
    gate = id_model.build_gate_fields(val, aerial)
    assert gate["gate_global_top1_min"] == 0.65
    assert gate["gate_aerial_top1_min"] == 0.60
    assert gate["gate_top3_min"] == 0.85
    assert gate["gate_passed"] is False
    assert gate["aerial_top1"] == pytest.approx(0.7)
    assert gate["gate_aerial_passed"] is True

    gate_top3 = id_model.build_gate_fields({"top1": 0.5, "top3": 0.86}, None)
    assert gate_top3["gate_passed"] is True
    assert gate_top3["aerial_top1"] is None
    assert gate_top3["gate_aerial_passed"] is None

    gate_top1 = id_model.build_gate_fields({"top1": 0.66, "top3": 0.7}, None)
    assert gate_top1["gate_passed"] is True

    # Aerial heuristic: mutator id OR (ball z >= 250 AND focus car z >= 120).
    cars = 2
    f_dim = contracts.floats_per_state(cars)
    states = np.zeros((3, f_dim), dtype=np.float32)
    states[0, 2] = 300.0  # ball z
    states[0, 9 + 2] = 200.0  # car 0 z
    states[1, 2] = 100.0
    states[1, 9 + 2] = 50.0
    states[2, 2] = 300.0
    states[2, 9 + 14 + 2] = 200.0  # car 1 z high, focus agent 1
    mask = id_model.identify_aerial_rows(
        states,
        mutator_id=np.array([0, 0, 0], dtype=np.uint8),
        agent_idx=np.array([0, 0, 1], dtype=np.uint8),
    )
    assert mask.tolist() == [True, False, True]
    mask_mut = id_model.identify_aerial_rows(
        states, mutator_id=np.array([5, 0, 0], dtype=np.uint8)
    )
    # Default agent_idx=0: row 2 has focus car 0 on the ground -> False.
    assert mask_mut.tolist() == [True, False, False]


# ---------------------------------------------------------------------------
# Checkpoint round-trip test
# ---------------------------------------------------------------------------
def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(5)
    model = id_model.InverseDynamicsNet(
        input_dim=10, hidden_dims=[16, 16], activation="gelu", residual=True
    )
    model.eval()
    meta = {"dataset_sha256": "deadbeef", "rows": 42, "feature_version": id_model.FEATURE_VERSION}
    out = tmp_path / "ckpt"
    save_info = id_model.save_id_checkpoint(out, model, meta)
    assert (out / "id_model.pt").is_file()
    assert (out / "manifest.json").is_file()
    manifest = contracts.read_json(out / "manifest.json")
    assert manifest["format"] == id_model.ID_CHECKPOINT_FORMAT
    assert manifest["version"] == 1
    assert manifest["model_file"] == "id_model.pt"
    assert manifest["model_sha256"] == contracts.sha256_file(out / "id_model.pt")
    assert manifest["model_sha256"] == save_info["model_sha256"]
    assert manifest["input_dim"] == 10
    assert manifest["num_actions"] == 90
    assert manifest["feature_version"] == id_model.FEATURE_VERSION
    assert manifest["dataset_sha256"] == "deadbeef"
    assert manifest["metadata"]["rows"] == 42
    assert manifest["model_config"] == model.get_config()
    assert manifest["rows"] == 42
    assert [p.name for p in out.iterdir() if p.name.endswith(".tmp")] == []

    x = torch.randn(6, 10)
    with torch.no_grad():
        ref_logits = model(x)
        ref_probs = model.predict_proba(x)

    loaded, info = id_model.load_id_checkpoint(out, device="cpu")
    assert loaded.training is False
    assert info["input_dim"] == 10
    assert info["num_actions"] == 90
    assert info["feature_version"] == id_model.FEATURE_VERSION
    assert info["dataset_sha256"] == "deadbeef"
    assert info["model_sha256"] == manifest["model_sha256"]
    assert info["model_config"] == model.get_config()
    assert info["metadata"]["rows"] == 42
    assert info["manifest"]["model_sha256"] == manifest["model_sha256"]
    with torch.no_grad():
        got_logits = loaded(x)
        got_probs = loaded.predict_proba(x)
    assert torch.allclose(got_logits, ref_logits, atol=1e-6, rtol=1e-6)
    assert torch.allclose(got_probs, ref_probs, atol=1e-6, rtol=1e-6)

    # Loading via direct .pt path works too.
    loaded2, info2 = id_model.load_id_checkpoint(out / "id_model.pt", device="cpu")
    assert info2["input_dim"] == 10
    with torch.no_grad():
        assert torch.allclose(loaded2(x), ref_logits, atol=1e-6, rtol=1e-6)

    with pytest.raises(FileNotFoundError):
        id_model.load_id_checkpoint(tmp_path / "missing")


# ---------------------------------------------------------------------------
# Dataset loader + deterministic split tests
# ---------------------------------------------------------------------------
def test_load_idg1_dataset_and_split(tmp_path: Path) -> None:
    data_dir = tmp_path / "idg1"
    manifest = _make_synthetic_idg1(data_dir)
    dataset, meta = id_model.load_idg1_dataset(data_dir)
    assert dataset["rows"] == 320
    assert dataset["cars_per_env"] == 2
    assert dataset["feature_dim"] == id_model.feature_dim(2) == 137
    assert dataset["states"].shape == (320, contracts.floats_per_state(2))
    assert dataset["next_states"].shape == dataset["states"].shape
    assert dataset["actions"].shape == (320,)
    assert dataset["mutator_id"].shape == (320,)
    assert dataset["agent_idx"].shape == (320,)
    assert dataset["actions"].dtype == np.uint8
    assert len(meta["dataset_sha256"]) == 64
    assert meta["dataset_sha256"] != contracts.sha256_file(data_dir / "manifest.json")
    assert meta["manifest_sha256"] == contracts.sha256_file(data_dir / "manifest.json")
    assert int(meta["manifest"]["total_rows"]) == 320
    expected_sha = id_model.dataset_content_sha256(
        [
            ("shards/shard_00000.idg1", data_dir / "shards/shard_00000.idg1"),
            ("shards/shard_00001.idg1", data_dir / "shards/shard_00001.idg1"),
        ]
    )
    assert meta["dataset_sha256"] == expected_sha
    assert len(dataset["shards"]) == 2
    assert set(np.unique(dataset["mutator_id"]).tolist()) == {0, 1, 5}
    # Shards are concatenated in manifest order.
    arrays0, _ = contracts.load_idg1(data_dir / "shards/shard_00000.idg1")
    assert np.array_equal(dataset["states"][:160], arrays0["states"])
    assert np.array_equal(dataset["states"][160:], contracts.load_idg1(data_dir / "shards/shard_00001.idg1")[0]["states"])

    # max_rows takes a deterministic prefix.
    small, small_meta = id_model.load_idg1_dataset(data_dir, max_rows=50)
    assert small["rows"] == 50
    assert np.array_equal(small["states"], dataset["states"][:50])
    assert np.array_equal(small["actions"], dataset["actions"][:50])
    assert small_meta["dataset_sha256"] == meta["dataset_sha256"]
    assert small_meta["rows"] == 50

    # Mutator-stratified deterministic split.
    train_idx, val_idx = id_model.split_idg1_dataset(dataset, val_frac=0.1, seed=42)
    train2, val2 = id_model.split_idg1_dataset(dataset, val_frac=0.1, seed=42)
    assert np.array_equal(train_idx, train2) and np.array_equal(val_idx, val2)
    assert train_idx.size + val_idx.size == 320
    assert np.intersect1d(train_idx, val_idx).size == 0
    assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), np.arange(320))
    assert 0 < val_idx.size < 320
    assert 0.05 * 320 <= val_idx.size <= 0.2 * 320
    val_mut = set(np.unique(dataset["mutator_id"][val_idx]).tolist())
    train_mut = set(np.unique(dataset["mutator_id"][train_idx]).tolist())
    assert val_mut == {0, 1, 5}
    assert train_mut == {0, 1, 5}

    # Row-hash fallback for a single-mutator dataset; val_frac=0 -> no val.
    single_mut = np.zeros(50, dtype=np.uint8)
    tr, va = id_model.split_indices(single_mut, val_frac=0.1, seed=7)
    tr2, va2 = id_model.split_indices(single_mut, val_frac=0.1, seed=7)
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)
    assert tr.size + va.size == 50
    assert np.intersect1d(tr, va).size == 0
    assert 1 <= va.size <= 10
    tr0, va0 = id_model.split_indices(single_mut, val_frac=0.0, seed=7)
    assert tr0.size == 50 and va0.size == 0
    with pytest.raises(ValueError):
        id_model.split_indices(single_mut, val_frac=1.0, seed=7)
    # Tiny dataset with one val fraction still keeps at least one train row.
    tr_tiny, va_tiny = id_model.split_indices(np.zeros(1, dtype=np.uint8), val_frac=0.5, seed=0)
    assert tr_tiny.size + va_tiny.size == 1


# ---------------------------------------------------------------------------
# train_id CLI tests
# ---------------------------------------------------------------------------
def test_train_id_cli_tiny_determinism_reload_and_resume(trained_env: dict) -> None:
    data_dir: Path = trained_env["data_dir"]
    ckpt_dir: Path = trained_env["ckpt_dir"]
    base: Path = trained_env["base"]
    stdout: str = trained_env["stdout"]
    assert "[train_id]" in stdout
    assert "gate_passed=" in stdout

    for name in ("id_model.pt", "manifest.json", "metrics.json", "best"):
        assert (ckpt_dir / name).exists(), f"missing {name}"
    assert (ckpt_dir / "best" / "id_model.pt").is_file()
    assert (ckpt_dir / "best" / "manifest.json").is_file()

    metrics = contracts.read_json(ckpt_dir / "metrics.json")
    manifest = contracts.read_json(ckpt_dir / "manifest.json")
    base_manifest = contracts.read_json(data_dir / "manifest.json")
    # dataset_sha256 matches loader computation.
    dataset, ds_meta = id_model.load_idg1_dataset(data_dir, max_rows=128)
    assert metrics["dataset_sha256"] == ds_meta["dataset_sha256"]
    assert metrics["rows"] == 128
    assert metrics["train_rows"] + metrics["val_rows"] == 128
    assert metrics["val_rows"] > 0
    assert metrics["feature_dim"] == 137
    assert metrics["cars_per_env"] == 2
    assert metrics["epochs"] == 2
    assert metrics["device"] == "cpu"
    assert metrics["amp"] == "bf16"
    assert metrics["amp_effective"] == "none"
    assert metrics["amp_active"] is False
    assert metrics["hidden_dims"] == [32, 32]
    assert metrics["activation"] == "silu"
    assert metrics["layer_norm"] is True
    assert metrics["residual"] is True
    assert metrics["seed"] == 42
    assert np.isfinite(metrics["runtime_s"]) and metrics["runtime_s"] >= 0.0
    assert metrics["dataset_manifest_sha256"] == contracts.sha256_file(data_dir / "manifest.json")

    for split_name in ("train", "val", "val_aerial"):
        split = metrics[split_name]
        assert set(split) >= {"loss", "nll", "top1", "top3", "top5", "entropy", "ece", "n"}
        for key in ("loss", "nll", "top1", "top3", "top5", "entropy", "ece"):
            assert np.isfinite(split[key]), f"{split_name}.{key} non-finite"
        assert 0.0 <= split["top1"] <= split["top3"] <= split["top5"] <= 1.0
        assert 0.0 <= split["ece"] <= 1.0
    assert metrics["val"]["n"] == metrics["val_rows"]
    assert metrics["train"]["n"] == metrics["train_rows"]
    # All three mutators present in val.
    assert set(metrics["val_by_mutator"].keys()) == {"0", "1", "5"}
    assert metrics["val_aerial"]["n"] > 0

    # Gate fields (provisional).
    assert metrics["gate_global_top1_min"] == 0.65
    assert metrics["gate_aerial_top1_min"] == 0.60
    assert metrics["gate_top3_min"] == 0.85
    assert isinstance(metrics["gate_passed"], bool)
    assert metrics["gate_passed"] == (
        metrics["val"]["top1"] >= 0.65 or metrics["val"]["top3"] >= 0.85
    )
    assert metrics["aerial_top1"] is not None
    assert 0.0 <= metrics["aerial_top1"] <= 1.0
    assert metrics["gate"]["gate_passed"] == metrics["gate_passed"]
    assert len(metrics["history"]) == 2
    assert metrics["best_epoch"] in (1, 2)
    assert metrics["checkpoint"]["model_sha256"] == contracts.sha256_file(ckpt_dir / "id_model.pt")
    assert metrics["best_checkpoint"]["model_sha256"] == contracts.sha256_file(ckpt_dir / "best" / "id_model.pt")

    # Checkpoint manifest structure.
    assert manifest["format"] == id_model.ID_CHECKPOINT_FORMAT
    assert manifest["model_sha256"] == contracts.sha256_file(ckpt_dir / "id_model.pt")
    assert manifest["input_dim"] == 137
    assert manifest["num_actions"] == 90
    assert manifest["feature_version"] == id_model.FEATURE_VERSION
    assert manifest["dataset_sha256"] == metrics["dataset_sha256"]
    assert manifest["metadata"]["epochs"] == 2
    assert manifest["metadata"]["val_metrics"]["top1"] == metrics["val"]["top1"]
    assert base_manifest["cars_per_env"] == 2

    # Reload checkpoint and reproduce the held-out val metrics exactly.
    model, load_info = id_model.load_id_checkpoint(ckpt_dir, device="cpu")
    assert model.training is False
    assert load_info["model_sha256"] == manifest["model_sha256"]
    assert load_info["dataset_sha256"] == metrics["dataset_sha256"]
    train_idx, val_idx = id_model.split_idg1_dataset(dataset, val_frac=0.1, seed=42)
    X_val = id_model.build_pair_feature_matrix(
        dataset["states"][val_idx],
        dataset["next_states"][val_idx],
        dataset["agent_idx"][val_idx],
    )
    logits_val = id_model.predict_logits(model, X_val, device="cpu")
    recomputed = id_model.compute_metrics(logits_val, dataset["actions"][val_idx])
    assert recomputed["n"] == metrics["val"]["n"]
    assert recomputed["top1"] == pytest.approx(metrics["val"]["top1"], abs=1e-6)
    assert recomputed["top3"] == pytest.approx(metrics["val"]["top3"], abs=1e-6)
    assert recomputed["nll"] == pytest.approx(metrics["val"]["nll"], abs=1e-5)
    assert recomputed["ece"] == pytest.approx(metrics["val"]["ece"], abs=1e-6)

    # Reloaded logits/softmax match direct forward on a fixed input (allclose).
    x_probe = torch.from_numpy(X_val[:8])
    with torch.no_grad():
        logits_a = model(x_probe)
        probs_a = model.predict_proba(x_probe)
    model_b, _ = id_model.load_id_checkpoint(ckpt_dir / "id_model.pt", device="cpu")
    with torch.no_grad():
        logits_b = model_b(x_probe)
        probs_b = model_b.predict_proba(x_probe)
    assert torch.allclose(logits_a, logits_b, atol=1e-6, rtol=1e-6)
    assert torch.allclose(probs_a, probs_b, atol=1e-6, rtol=1e-6)

    # Determinism: same seed + args -> identical metric values and weights.
    out2 = base / "id_ckpt_det"
    rc2 = train_id.main(_train_cli_args(data_dir, out2))
    assert rc2 == 0
    metrics2 = contracts.read_json(out2 / "metrics.json")
    for split_name in ("train", "val", "val_aerial"):
        for key in ("top1", "top3", "top5", "nll", "entropy", "ece", "loss", "n"):
            assert metrics2[split_name][key] == pytest.approx(
                metrics[split_name][key], abs=1e-6
            ), f"non-deterministic {split_name}.{key}"
    for key in (
        "val_rows",
        "train_rows",
        "rows",
        "feature_dim",
        "dataset_sha256",
        "gate_passed",
        "aerial_top1",
        "best_epoch",
    ):
        assert metrics2[key] == metrics[key]
    sd1 = torch.load(ckpt_dir / "id_model.pt", map_location="cpu", weights_only=False)["state_dict"]
    sd2 = torch.load(out2 / "id_model.pt", map_location="cpu", weights_only=False)["state_dict"]
    assert set(sd1) == set(sd2)
    for key in sd1:
        assert torch.allclose(sd1[key], sd2[key], atol=1e-7, rtol=0), f"weight mismatch {key}"

    # --resume loads weights/config from existing checkpoint and continues.
    resume_args = _train_cli_args(
        data_dir, out2, extra=["--resume", "--epochs", "1", "--hidden-dims", "32,32"]
    )
    rc3 = train_id.main(resume_args)
    assert rc3 == 0
    metrics3 = contracts.read_json(out2 / "metrics.json")
    assert metrics3["resumed"] is True
    assert metrics3["epochs"] == 1
    assert metrics3["hidden_dims"] == [32, 32]
    assert len(metrics3["history"]) == 1
    for key in ("top1", "top3", "nll", "ece"):
        assert np.isfinite(metrics3["val"][key])

    # --resume without an existing checkpoint fails clearly.
    missing_out = base / "id_ckpt_missing"
    rc = train_id.main(
        [
            "--data",
            str(data_dir),
            "--out",
            str(missing_out),
            "--resume",
            "--device",
            "cpu",
            "--max-samples",
            "16",
            "--epochs",
            "1",
            "--hidden-dims",
            "32,32",
        ]
    )
    assert rc == 1


# ---------------------------------------------------------------------------
# label_replays CLI tests
# ---------------------------------------------------------------------------
def test_label_replays_cli_end_to_end(tmp_path: Path, trained_env: dict) -> None:
    ckpt_dir: Path = trained_env["ckpt_dir"]
    ckpt_manifest = contracts.read_json(ckpt_dir / "manifest.json")
    ckpt_sha = contracts.sha256_file(ckpt_dir / "id_model.pt")
    assert ckpt_sha == ckpt_manifest["model_sha256"]

    rld_dir = tmp_path / "rld1_1v1"
    synth = _make_synthetic_rld1(rld_dir)
    out1 = tmp_path / "psl_out1"
    res = _run_cli(LABEL_REPLAYS_SCRIPT, _label_cli_args(rld_dir, ckpt_dir, out1))
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "[label_replays]" in res.stdout

    manifest = contracts.read_json(out1 / "manifest.json")
    assert manifest["format"] == "PSL1-DATASET"
    assert manifest["version"] == 1
    assert manifest["mode"] == "1v1"
    assert manifest["cars_per_env"] == 2
    assert manifest["rows_per_state"] == 2
    assert manifest["total_states"] == 19
    assert manifest["total_rows"] == 38
    assert manifest["valid_rows"] == 18
    assert manifest["valid_fraction"] == pytest.approx(18 / 38)
    assert manifest["min_confidence"] == 0.0
    assert manifest["row_layout"] == "state_major_agent_idx"
    assert 0.0 < manifest["mean_confidence_valid"] <= 1.0
    assert manifest["mean_entropy_valid"] >= 0.0
    assert np.isfinite(manifest["mean_confidence_valid"])
    assert np.isfinite(manifest["mean_entropy_valid"])
    assert "created_utc" in manifest
    assert len(manifest["shards"]) == 2

    rld_manifest = synth["manifest"]
    assert [s["file"] for s in manifest["shards"]] == [
        "shards/psl_00000.psl1",
        "shards/psl_00001.psl1",
    ]
    assert [s["rld1_shard"] for s in manifest["shards"]] == [
        s["file"] for s in rld_manifest["shards"]
    ]
    psl_paths = contracts.iter_shard_paths(out1, "psl1")
    assert [p.name for p in psl_paths] == ["psl_00000.psl1", "psl_00001.psl1"]
    expected_rld_sha = id_model.content_sha256_from_digests(
        [
            (s["file"], contracts.sha256_file(rld_dir / s["file"]))
            for s in rld_manifest["shards"]
        ]
    )
    assert manifest["rld1_content_sha256"] == expected_rld_sha
    assert manifest["rld1_manifest_sha256"] == contracts.sha256_file(rld_dir / "manifest.json")

    id_meta = manifest["id_checkpoint"]
    assert id_meta["basename"] == ckpt_dir.name
    assert id_meta["model_sha256"] == ckpt_sha
    assert id_meta["input_dim"] == 137
    assert id_meta["num_actions"] == 90
    assert id_meta["feature_version"] == id_model.FEATURE_VERSION
    assert id_meta["model_config"] == ckpt_manifest["model_config"]

    expected_state_valid = [
        np.zeros(14, dtype=bool),
        np.zeros(5, dtype=bool),
    ]
    expected_state_valid[0][[0, 1, 2, 5, 8, 9, 12]] = True
    expected_state_valid[1][[0, 3]] = True
    expected_rows = [14 * 2, 5 * 2]
    loaded_arrays: list[dict[str, np.ndarray]] = []

    for shard_idx, entry in enumerate(manifest["shards"]):
        shard_path = out1 / entry["file"]
        assert shard_path.is_file()
        assert entry["bytes"] == shard_path.stat().st_size
        assert entry["sha256"] == contracts.sha256_file(shard_path)
        arrays, shard_meta = contracts.load_psl1(shard_path)
        loaded_arrays.append(arrays)
        m_rows = expected_rows[shard_idx]
        assert arrays["probs"].shape == (m_rows, 90)
        assert arrays["probs"].dtype == np.float16
        assert arrays["top1"].shape == (m_rows,)
        assert arrays["top1"].dtype == np.uint8
        assert arrays["confidence"].shape == (m_rows,)
        assert arrays["confidence"].dtype == np.float32
        assert arrays["entropy"].shape == (m_rows,)
        assert arrays["entropy"].dtype == np.float32
        assert arrays["valid"].shape == (m_rows,)
        assert arrays["valid"].dtype == np.uint8
        assert entry["rows"] == m_rows
        assert entry["valid_rows"] == int(arrays["valid"].sum())
        assert entry["states"] == m_rows // 2
        assert shard_meta["row_layout"] == "state_major_agent_idx"
        assert shard_meta["cars_per_env"] == 2
        assert shard_meta["rows"] == m_rows
        assert shard_meta["state_count"] == m_rows // 2
        assert shard_meta["num_states"] == m_rows // 2
        assert shard_meta["valid_rows"] == entry["valid_rows"]
        assert shard_meta["rld1_file"] == entry["rld1_shard"]
        assert shard_meta["rld1_sha256"] == entry["rld1_shard_sha256"]
        assert shard_meta["rld1_shard_sha256"] == entry["rld1_shard_sha256"]
        assert shard_meta["id_checkpoint_model_sha256"] == ckpt_sha

        probs32 = arrays["probs"].astype(np.float32)
        assert np.all(np.isfinite(probs32))
        assert (probs32 >= 0.0).all()
        assert np.allclose(probs32.sum(axis=1), 1.0, atol=0.02)
        assert (arrays["top1"] < 90).all()
        assert np.all(np.isfinite(arrays["confidence"]))
        assert np.all(np.isfinite(arrays["entropy"]))
        assert (arrays["confidence"] >= 0.0).all() and (arrays["confidence"] <= 1.0 + 1e-5).all()
        assert (arrays["entropy"] >= -1e-5).all()
        assert set(np.unique(arrays["valid"]).tolist()) <= {0, 1}

        expected_row_valid = np.repeat(expected_state_valid[shard_idx], 2)
        assert np.array_equal(arrays["valid"].astype(bool), expected_row_valid)
        # top1 matches argmax of stored (float16) probs and confidence matches.
        argmax_probs = probs32.argmax(axis=1)
        assert np.array_equal(arrays["top1"].astype(np.int64), argmax_probs)
        assert np.allclose(
            arrays["confidence"],
            probs32[np.arange(m_rows), argmax_probs],
            atol=2e-3,
        )

    # Spot-check last-state/goal/paused invalidity explicitly.
    arr0 = loaded_arrays[0]
    arr1 = loaded_arrays[1]
    assert arr0["valid"][0] == 1  # state 0 active->active
    # State 3 is followed by kickoff (state 4), so invalid; goal/paused also invalid.
    assert arr0["valid"][3 * 2] == 0
    assert arr0["valid"][6 * 2] == 0  # state 6 -> next state 7 is goal
    assert arr0["valid"][10 * 2] == 0  # state 10 -> next state 11 is paused
    assert arr0["valid"][11 * 2] == 0  # state 11 itself paused
    assert arr0["valid"][7 * 2] == 0  # last state of episode 1
    assert arr0["valid"][13 * 2] == 0  # last state overall
    assert arr1["valid"][4 * 2 + 1] == 0  # last state of shard 1 (agent 1)
    assert arr1["valid"][2 * 2] == 0  # non-finite raw state
    assert arr1["valid"][2 * 2 + 1] == 0
    # Row layout: state i agent a -> row i*2+a.  Row 5*2 (state 5 active->6) valid.
    assert arr0["valid"][5 * 2] == 1 and arr0["valid"][5 * 2 + 1] == 1

    # Compare PSL rows against direct model evaluation of pair_features.
    model, _ = id_model.load_id_checkpoint(ckpt_dir, device="cpu")
    check_specs = [
        (0, synth["st0"], 0),
        (0, synth["st0"], 2),
        (0, synth["st0"], 5),
        (0, synth["st0"], 12),
        (1, synth["st1"], 0),
        (1, synth["st1"], 3),
    ]
    for shard_idx, states_arr, state_i in check_specs:
        arrays = loaded_arrays[shard_idx]
        for agent in (0, 1):
            x = id_model.pair_features(
                states_arr[state_i : state_i + 1],
                states_arr[state_i + 1 : state_i + 2],
                np.array([agent], dtype=np.int64),
            )
            logits = id_model.predict_logits(model, x, device="cpu")
            probs_ref = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()[0]
            row = state_i * 2 + agent
            assert np.allclose(
                arrays["probs"][row].astype(np.float32),
                probs_ref,
                atol=3e-3,
                rtol=2e-2,
            )
            assert int(arrays["top1"][row]) == int(np.argmax(probs_ref))
            assert abs(float(arrays["confidence"][row]) - float(probs_ref.max())) < 1e-4
            ref_ent = float(
                -(probs_ref * np.log(np.maximum(probs_ref, 1e-30))).sum()
            )
            assert abs(float(arrays["entropy"][row]) - ref_ent) < 1e-3

    # Determinism: identical RLD1 + ID checkpoint -> identical PSL1 shard bytes.
    out2 = tmp_path / "psl_out2"
    rc2 = label_replays.main(_label_cli_args(rld_dir, ckpt_dir, out2))
    assert rc2 == 0
    manifest2 = contracts.read_json(out2 / "manifest.json")
    manifest_no_ts = copy.deepcopy(manifest)
    manifest_no_ts.pop("created_utc")
    manifest2_no_ts = copy.deepcopy(manifest2)
    manifest2_no_ts.pop("created_utc")
    assert manifest2_no_ts == manifest_no_ts
    for entry in manifest["shards"]:
        p1 = out1 / entry["file"]
        p2 = out2 / entry["file"]
        assert p1.read_bytes() == p2.read_bytes()
        assert contracts.sha256_file(p1) == contracts.sha256_file(p2)

    # --min-confidence 2.0 -> all rows invalid, probs still stored.
    out3 = tmp_path / "psl_out_minconf"
    rc3 = label_replays.main(_label_cli_args(rld_dir, ckpt_dir, out3, min_conf="2.0"))
    assert rc3 == 0
    manifest3 = contracts.read_json(out3 / "manifest.json")
    assert manifest3["min_confidence"] == 2.0
    assert manifest3["valid_rows"] == 0
    assert manifest3["valid_fraction"] == 0.0
    assert manifest3["mean_confidence_valid"] == 0.0
    assert manifest3["mean_entropy_valid"] == 0.0
    for entry in manifest3["shards"]:
        assert entry["valid_rows"] == 0
        arrays3, _ = contracts.load_psl1(out3 / entry["file"])
        assert int(arrays3["valid"].sum()) == 0
        probs3 = arrays3["probs"].astype(np.float32)
        assert np.all(np.isfinite(probs3))
        assert np.allclose(probs3.sum(axis=1), 1.0, atol=0.02)
        assert (arrays3["confidence"] > 0.0).all()

    # Feature-dim mismatch (2v2 RLD1 vs 1v1 ID checkpoint) is rejected.
    rld_2v2 = tmp_path / "rld1_2v2"
    (rld_2v2 / "shards").mkdir(parents=True)
    cars4 = 4
    f4 = contracts.floats_per_state(cars4)
    st4, _, _ = _make_random_states(3, cars4, seed=9)
    phase4 = np.zeros(3, dtype=np.uint8)
    mask4 = np.zeros(3, dtype=np.uint16)
    contracts.write_rld1(
        rld_2v2 / "shards" / "shard_00000.rld1",
        states=st4,
        time_s=np.zeros(3, dtype=np.float32),
        phase=phase4,
        category_mask=mask4,
        sample_weight_base=contracts.compute_sample_weights(mask4, phase4),
        episode_offsets=np.array([0, 3], dtype=np.int64),
        replay_hash=np.array([1], dtype=np.uint64),
        meta={"mode": "2v2", "cars_per_env": cars4, "num_episodes": 1},
    )
    contracts.write_json_atomic(
        rld_2v2 / "manifest.json",
        {
            "format": "RLD1-DATASET",
            "version": 1,
            "mode": "2v2",
            "cars_per_env": cars4,
            "shards": [{"file": "shards/shard_00000.rld1", "states": 3}],
        },
    )
    rc_bad = label_replays.main(_label_cli_args(rld_2v2, ckpt_dir, tmp_path / "psl_bad"))
    assert rc_bad == 1
