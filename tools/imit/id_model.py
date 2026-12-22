"""Inverse-dynamics (ID) features, network, metrics, checkpoints and IDG1 IO.

Phase 5B workstream W2.2/W2.3.

Data conventions (see ``tools/imit/contracts.py``):

* A flat state vector has ``F = 9 + 14 * cars_per_env`` float32 entries:
  ball ``[pos(3), vel(3), ang_vel(3)]`` followed by one 14-float block per car
  ``[pos(3), vel(3), quat_wxyz(4), ang_vel(3), boost(1)]``.
* ``IDG1`` rows are per ``(env step, car agent)``: ``actions[i]`` is the chosen
  action (0..89) of the focus car ``agent_idx[i]``.
* ``pair_features`` encodes ``(s_t, s_{t+1}, agent_idx)`` as::

      [scale_state(s_t), scale_state(s_{t+1}), delta, one_hot(agent_idx, 8)]

  where ``delta = scale_state(s_{t+1}) - scale_state(s_t)``, and
  ``scale_state`` has ``9 + 17 * C`` entries::

      ball: pos/(4096,5120,2044), vel/2300, ang_vel/6.0
      per car c: pos/(4096,5120,2044), vel/2300, forward(3), up(3),
                 ang_vel/5.5, boost/100, team_sign (+1 blue/even, -1 orange/odd)

  Therefore ``D = 3 * (9 + 17 * C) + 8``:
  ``C=1 -> 86``, ``C=2 (1v1) -> 137``, ``C=4 (2v2) -> 239``,
  ``C=6 (3v3) -> 341``.

Provisional inverse-dynamics gate numbers (W0 placeholders; calibrate on real
``IDG1`` held-out data before promoting a gate decision):

* ``gate_global_top1_min = 0.65`` (held-out top-1 accuracy, all rows)
* ``gate_aerial_top1_min = 0.60`` (held-out top-1 on aerial-like rows:
  mutator ids 5/6/7/10/11/12 or ball z >= 250 and focus car z >= 120)
* ``gate_top3_min = 0.85`` (held-out top-3 accuracy)
* ``gate_passed`` heuristic: ``top1 >= 0.65`` OR ``top3 >= 0.85``

The network mirrors the Phase 5A ``Model`` residual convention: a hidden layer
with index > 0 whose input width equals its output width becomes a residual
block ``y = x + Act(LayerNorm?(Linear(x)))``; other hidden layers are
``Act(LayerNorm?(Linear(x)))``; the output head is a plain linear layer mapping
to 90 action logits.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

try:
    from . import contracts
except ImportError:  # pragma: no cover - direct script/import fallback
    import contracts


# ---------------------------------------------------------------------------
# Feature constants
# ---------------------------------------------------------------------------
FEATURE_VERSION = "id_pair_v1"

BALL_POS_SCALE = np.array([4096.0, 5120.0, 2044.0], dtype=np.float32)
BALL_VEL_SCALE = 2300.0
BALL_ANGVEL_SCALE = 6.0

CAR_POS_SCALE = np.array([4096.0, 5120.0, 2044.0], dtype=np.float32)
CAR_VEL_SCALE = 2300.0
CAR_ANGVEL_SCALE = 5.5
BOOST_SCALE = 100.0

BALL_SCALED_DIM = 9
CAR_SCALED_DIM = 17  # pos(3)+vel(3)+fwd(3)+up(3)+angvel(3)+boost(1)+team_sign(1)
MAX_AGENTS = 8
ACTION_DIM = contracts.NUM_ACTIONS

# ---------------------------------------------------------------------------
# Gate constants (W0 provisional; see module docstring)
# ---------------------------------------------------------------------------
GATE_GLOBAL_TOP1_MIN = 0.65
GATE_AERIAL_TOP1_MIN = 0.60
GATE_TOP3_MIN = 0.85

# Mutator indices from include/gigalearn_cuda/state_setter.cuh:
# 5=aerial, 6=air_dribble, 7=double_tap, 10=wall_air_dribble,
# 11=backboard_double_tap, 12=hood_flick_musty.
AERIAL_MUTATOR_IDS = (5, 6, 7, 10, 11, 12)

# Checkpoint constants
ID_CHECKPOINT_FORMAT = "gigalearn-cuda-id-checkpoint"
ID_CHECKPOINT_VERSION = 1
ID_MODEL_FILENAME = "id_model.pt"
ID_MANIFEST_FILENAME = "manifest.json"

DEFAULT_HIDDEN_DIMS = (512, 512, 256)
DEFAULT_ACTIVATION = "silu"
ACTIVATION_NAMES = ("silu", "gelu", "relu", "tanh")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_sha256_from_digests(
    shards: Sequence[tuple[str, str]]
) -> str:
    """SHA-256 over already-computed ordered ``(relative_name, file_sha256)``."""
    return _sha256_text(
        "".join(f"{rel}:{digest}\n" for rel, digest in shards)
    )


def dataset_content_sha256(
    shards: Sequence[tuple[str, str | os.PathLike[str]]]
) -> str:
    """Deterministic SHA-256 over an ordered list of ``(relative_name, path)``.

    The hash covers the relative file name and the file bytes hash of every
    shard, in manifest order.  Used as ``dataset_sha256`` (IDG1) and
    ``rld1_content_sha256`` (PSL1 provenance).
    """
    digests = [(rel, contracts.sha256_file(path)) for rel, path in shards]
    return content_sha256_from_digests(digests)


def manifest_shard_specs(
    root: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    *,
    default_subdir: str = "shards",
    default_suffix: str = ".idg1",
) -> list[tuple[str, Path]]:
    """Resolve ``(relative_path, absolute_path)`` shard entries from a manifest.

    Uses ``manifest["shards"]`` (entries may be ``{"file": ...}`` or strings).
    Falls back to a sorted glob of ``<root>/<default_subdir>/*<suffix>`` when
    the manifest has no shard list.
    """
    root_path = Path(root)
    entries = manifest.get("shards") if isinstance(manifest, Mapping) else None
    specs: list[tuple[str, Path]] = []
    if isinstance(entries, list) and entries:
        for entry in entries:
            if isinstance(entry, dict):
                rel = entry.get("file", entry.get("path"))
            else:
                rel = str(entry)
            if not rel:
                raise ValueError("manifest shard entry missing 'file'")
            rel_s = str(rel)
            specs.append((rel_s, root_path / rel_s))
        return specs
    subdir = root_path / default_subdir
    if subdir.is_dir():
        for p in sorted(subdir.glob(f"*{default_suffix}")):
            specs.append((p.relative_to(root_path).as_posix(), p))
    return specs


def _state_layout(states: np.ndarray) -> tuple[int, int]:
    """Validate ``(M, F)`` state array and return ``(M, cars_per_env)``."""
    arr = np.asarray(states)
    if arr.ndim != 2:
        raise ValueError(f"states must be 2D (M, F), got shape {arr.shape}")
    m, f = int(arr.shape[0]), int(arr.shape[1])
    if f < contracts.BALL_FLOATS + contracts.CAR_FLOATS:
        raise ValueError(f"states feature dim {f} too small for a car state")
    if (f - contracts.BALL_FLOATS) % contracts.CAR_FLOATS != 0:
        raise ValueError(
            f"states feature dim {f} is not 9 + 14 * cars_per_env"
        )
    cars = (f - contracts.BALL_FLOATS) // contracts.CAR_FLOATS
    if not (1 <= cars <= MAX_AGENTS):
        raise ValueError(f"cars_per_env={cars} out of supported range [1, {MAX_AGENTS}]")
    return m, cars


def state_feature_dim(cars_per_env: int) -> int:
    cars = int(cars_per_env)
    if not (1 <= cars <= MAX_AGENTS):
        raise ValueError(f"cars_per_env must be in [1, {MAX_AGENTS}], got {cars_per_env}")
    return BALL_SCALED_DIM + CAR_SCALED_DIM * cars


def feature_dim(cars_per_env: int) -> int:
    """Pair-feature dimension ``D = 3 * (9 + 17 * C) + 8``."""
    return 3 * state_feature_dim(cars_per_env) + MAX_AGENTS


# ---------------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------------
def _sanitize_float32(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def quat_to_forward_up(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``(N, 4)`` wxyz quaternions to forward/up unit vectors.

    Rocket League coordinate convention: local +X is forward, local +Z is up.
    Degenerate (zero-norm) quaternions fall back to identity, deterministically.
    """
    q = _sanitize_float32(np.asarray(quat).reshape(-1, 4))
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    bad = norm[:, 0] <= 1e-8
    identity = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    q = np.where(bad[:, None], identity[None, :], q / np.maximum(norm, 1e-8))
    w = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    def _rotate(vx: float, vy: float, vz: float) -> np.ndarray:
        # t = 2 * (qv x v); v' = v + w * t + qv x t
        tx = 2.0 * (y * vz - z * vy)
        ty = 2.0 * (z * vx - x * vz)
        tz = 2.0 * (x * vy - y * vx)
        rx = vx + w * tx + (y * tz - z * ty)
        ry = vy + w * ty + (z * tx - x * tz)
        rz = vz + w * tz + (x * ty - y * tx)
        return np.stack([rx, ry, rz], axis=1).astype(np.float32)

    return _rotate(1.0, 0.0, 0.0), _rotate(0.0, 0.0, 1.0)


def scale_state(states: np.ndarray, cars_per_env: int) -> np.ndarray:
    """Scale raw flat states ``(M, 9 + 14*C)`` to ``(M, 9 + 17*C)`` float32.

    Non-finite entries are replaced by 0 and degenerate quaternions by identity
    so the output is always finite and deterministic.
    """
    cars = int(cars_per_env)
    expected_f = contracts.floats_per_state(cars)
    arr = _sanitize_float32(states)
    if arr.ndim != 2 or arr.shape[1] != expected_f:
        raise ValueError(
            f"states shape {arr.shape} incompatible with cars_per_env={cars} "
            f"(expected (*, {expected_f}))"
        )
    m = arr.shape[0]
    out = np.empty((m, state_feature_dim(cars)), dtype=np.float32)

    ball = arr[:, : contracts.BALL_FLOATS]
    out[:, 0:3] = ball[:, 0:3] / BALL_POS_SCALE[None, :]
    out[:, 3:6] = ball[:, 3:6] / np.float32(BALL_VEL_SCALE)
    out[:, 6:9] = ball[:, 6:9] / np.float32(BALL_ANGVEL_SCALE)

    for c in range(cars):
        in_base = contracts.BALL_FLOATS + contracts.CAR_FLOATS * c
        car = arr[:, in_base : in_base + contracts.CAR_FLOATS]
        out_base = BALL_SCALED_DIM + CAR_SCALED_DIM * c
        out[:, out_base : out_base + 3] = car[:, 0:3] / CAR_POS_SCALE[None, :]
        out[:, out_base + 3 : out_base + 6] = car[:, 3:6] / np.float32(CAR_VEL_SCALE)
        fwd, up = quat_to_forward_up(car[:, 6:10])
        out[:, out_base + 6 : out_base + 9] = fwd
        out[:, out_base + 9 : out_base + 12] = up
        out[:, out_base + 12 : out_base + 15] = car[:, 10:13] / np.float32(CAR_ANGVEL_SCALE)
        out[:, out_base + 15] = car[:, 13] / np.float32(BOOST_SCALE)
        out[:, out_base + 16] = np.float32(1.0 if (c % 2 == 0) else -1.0)
    return out


def _validate_agents(
    agent_idx: np.ndarray, m: int, cars: int
) -> np.ndarray:
    ai = np.asarray(agent_idx)
    if ai.ndim != 1 or ai.shape[0] != m:
        raise ValueError(
            f"agent_idx must have shape ({m},), got {tuple(ai.shape)}"
        )
    if m == 0:
        return ai.astype(np.int64)
    if not np.issubdtype(ai.dtype, np.integer):
        if not np.issubdtype(ai.dtype, np.floating):
            raise ValueError(f"agent_idx must be integer, got dtype {ai.dtype}")
        as_int = ai.astype(np.int64)
        if not np.array_equal(as_int.astype(ai.dtype), ai):
            raise ValueError("agent_idx contains non-integer values")
        ai = as_int
    ai_i = ai.astype(np.int64)
    if int(ai_i.min()) < 0 or int(ai_i.max()) >= cars:
        raise ValueError(
            f"agent_idx values must be in [0, {cars - 1}] for cars_per_env={cars}"
        )
    return ai_i


def pair_features(
    states: np.ndarray,
    next_states: np.ndarray,
    agent_idx: np.ndarray,
) -> np.ndarray:
    """Build float32 pair features ``(M, 3*(9+17*C)+8)``.

    Layout: ``[scale_state(s_t), scale_state(s_{t+1}), delta, one_hot(agent, 8)]``.
    Deterministic and finite for arbitrary input (non-finite state entries are
    sanitized to 0).
    """
    s = np.asarray(states, dtype=np.float32)
    ns = np.asarray(next_states, dtype=np.float32)
    if s.ndim != 2 or ns.ndim != 2:
        raise ValueError(
            f"states/next_states must be 2D, got {s.shape} and {ns.shape}"
        )
    if s.shape != ns.shape:
        raise ValueError(
            f"states shape {s.shape} != next_states shape {ns.shape}"
        )
    m, cars = _state_layout(s)
    ai = _validate_agents(agent_idx, m, cars)

    sf = scale_state(s, cars)
    nf = scale_state(ns, cars)
    delta = nf - sf
    s_dim = sf.shape[1]
    out = np.zeros((m, 3 * s_dim + MAX_AGENTS), dtype=np.float32)
    out[:, :s_dim] = sf
    out[:, s_dim : 2 * s_dim] = nf
    out[:, 2 * s_dim : 3 * s_dim] = delta
    if m:
        out[np.arange(m), 3 * s_dim + ai] = 1.0
    return out


def pair_features_all_agents(
    states: np.ndarray,
    next_states: np.ndarray,
    cars_per_env: int,
) -> np.ndarray:
    """Build features for all agents of each state in state-major order.

    Returns ``(M * C, D)`` where row ``i * C + a`` equals
    ``pair_features(states[i], next_states[i], a)``.
    """
    cars = int(cars_per_env)
    s = np.asarray(states, dtype=np.float32)
    ns = np.asarray(next_states, dtype=np.float32)
    if s.ndim != 2 or ns.ndim != 2 or s.shape != ns.shape:
        raise ValueError(
            f"states/next_states shape mismatch: {s.shape} vs {ns.shape}"
        )
    if s.shape[1] != contracts.floats_per_state(cars):
        raise ValueError(
            f"states dim {s.shape[1]} != {contracts.floats_per_state(cars)} "
            f"for cars_per_env={cars}"
        )
    m = s.shape[0]
    sf = scale_state(s, cars)
    nf = scale_state(ns, cars)
    delta = nf - sf
    s_dim = sf.shape[1]
    d = 3 * s_dim + MAX_AGENTS
    feat = np.zeros((m, cars, d), dtype=np.float32)
    feat[:, :, 0:s_dim] = sf[:, None, :]
    feat[:, :, s_dim : 2 * s_dim] = nf[:, None, :]
    feat[:, :, 2 * s_dim : 3 * s_dim] = delta[:, None, :]
    for a in range(cars):
        feat[:, a, 3 * s_dim + a] = 1.0
    return feat.reshape(m * cars, d)


def build_pair_feature_matrix(
    states: np.ndarray,
    next_states: np.ndarray,
    agent_idx: np.ndarray,
    *,
    chunk_rows: int = 32768,
) -> np.ndarray:
    """Compute ``pair_features`` in row chunks into one preallocated array."""
    s = np.asarray(states, dtype=np.float32)
    ns = np.asarray(next_states, dtype=np.float32)
    if s.ndim != 2 or s.shape != ns.shape:
        raise ValueError(
            f"states/next_states shape mismatch: {s.shape} vs {ns.shape}"
        )
    m, cars = _state_layout(s)
    ai = _validate_agents(agent_idx, m, cars)
    d = feature_dim(cars)
    out = np.empty((m, d), dtype=np.float32)
    step = max(1, int(chunk_rows))
    for start in range(0, m, step):
        end = min(m, start + step)
        out[start:end] = pair_features(s[start:end], ns[start:end], ai[start:end])
    return out


# ---------------------------------------------------------------------------
# Torch model
# ---------------------------------------------------------------------------
def _make_activation(name: str) -> nn.Module:
    key = str(name).strip().lower()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(
        f"Unsupported activation {name!r}; expected one of {ACTIVATION_NAMES}"
    )


class _ResidualBlock(nn.Module):
    """Width-preserving skip block: ``y = x + Act(LayerNorm?(Linear(x)))``."""

    def __init__(self, width: int, layer_norm: bool, activation: str) -> None:
        super().__init__()
        self.linear = nn.Linear(width, width)
        self.layer_norm: nn.LayerNorm | None = (
            nn.LayerNorm(width) if layer_norm else None
        )
        self.activation = _make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.layer_norm is not None:
            out = self.layer_norm(out)
        out = self.activation(out)
        return x + out


class _FeedForwardBlock(nn.Module):
    """Hidden layer ``Act(LayerNorm?(Linear(x)))``."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        layer_norm: bool,
        activation: str,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.layer_norm: nn.LayerNorm | None = (
            nn.LayerNorm(out_dim) if layer_norm else None
        )
        self.activation = _make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.layer_norm is not None:
            out = self.layer_norm(out)
        return self.activation(out)


class InverseDynamicsNet(nn.Module):
    """MLP mapping pair features to 90 action logits."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        *,
        activation: str = DEFAULT_ACTIVATION,
        layer_norm: bool = True,
        residual: bool = True,
        num_actions: int = contracts.NUM_ACTIONS,
    ) -> None:
        super().__init__()
        input_dim = int(input_dim)
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        hidden = [int(h) for h in hidden_dims]
        if not hidden or any(h <= 0 for h in hidden):
            raise ValueError(
                f"hidden_dims must be a non-empty list of positive ints, got {hidden_dims!r}"
            )
        act_name = str(activation).strip().lower()
        if act_name not in ACTIVATION_NAMES:
            raise ValueError(
                f"Unsupported activation {activation!r}; expected one of {ACTIVATION_NAMES}"
            )
        if int(num_actions) != contracts.NUM_ACTIONS:
            raise ValueError(
                f"num_actions must be {contracts.NUM_ACTIONS}, got {num_actions}"
            )

        self.input_dim = input_dim
        self.hidden_dims = hidden
        self.num_actions = int(num_actions)
        self.activation_name = act_name
        self.use_layer_norm = bool(layer_norm)
        self.use_residual = bool(residual)
        self.model_config = {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "num_actions": self.num_actions,
            "activation": self.activation_name,
            "layer_norm": self.use_layer_norm,
            "residual": self.use_residual,
        }

        blocks: list[nn.Module] = []
        prev = self.input_dim
        for idx, width in enumerate(self.hidden_dims):
            use_skip = (
                self.use_residual and idx > 0 and prev == width
            )
            if use_skip:
                blocks.append(
                    _ResidualBlock(width, self.use_layer_norm, self.activation_name)
                )
            else:
                blocks.append(
                    _FeedForwardBlock(
                        prev, width, self.use_layer_norm, self.activation_name
                    )
                )
            prev = width
        self.hidden = nn.ModuleList(blocks)
        self.head = nn.Linear(prev, self.num_actions)

    def get_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "num_actions": self.num_actions,
            "activation": self.activation_name,
            "layer_norm": self.use_layer_norm,
            "residual": self.use_residual,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for block in self.hidden:
            out = block(out)
        return self.head(out)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x).float()
        return torch.softmax(logits, dim=-1)


# ---------------------------------------------------------------------------
# Metrics (numpy/torch, CPU-deterministic, all finite)
# ---------------------------------------------------------------------------
_EMPTY_METRICS = {
    "loss": 0.0,
    "nll": 0.0,
    "top1": 0.0,
    "top3": 0.0,
    "top5": 0.0,
    "entropy": 0.0,
    "ece": 0.0,
    "n": 0,
}


def compute_metrics(
    logits: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    *,
    num_bins: int = 10,
) -> dict[str, float | int]:
    """Compute cross-entropy loss, top-k accuracy, NLL, entropy and ECE.

    ``logits`` is ``(N, K)`` (torch tensor or numpy array), ``labels`` is
    ``(N,)`` integer class indices.  Empty input returns finite zeros with
    ``n=0``.  Single-class label sets are handled naturally.  All reductions
    run in float64.  ECE uses ``num_bins`` equal-width confidence bins.
    """
    if isinstance(logits, torch.Tensor):
        logits_np = logits.detach().to("cpu", dtype=torch.float64).numpy()
    else:
        logits_np = np.asarray(logits, dtype=np.float64)
    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().to("cpu").numpy()
    else:
        labels_np = np.asarray(labels)
    if logits_np.ndim != 2:
        raise ValueError(f"logits must be 2D (N, K), got shape {logits_np.shape}")
    if labels_np.ndim != 1:
        labels_np = labels_np.reshape(-1)
    n, k = int(logits_np.shape[0]), int(logits_np.shape[1])
    if labels_np.shape[0] != n:
        raise ValueError(
            f"labels length {labels_np.shape[0]} != logits rows {n}"
        )
    if n == 0:
        return dict(_EMPTY_METRICS)
    if k <= 0:
        raise ValueError("logits must have at least one class column")
    if not np.all(np.isfinite(logits_np)):
        raise ValueError("logits contain non-finite values")
    if not np.issubdtype(labels_np.dtype, np.integer):
        if np.issubdtype(labels_np.dtype, np.floating):
            as_int = labels_np.astype(np.int64)
            if not np.array_equal(as_int.astype(labels_np.dtype), labels_np):
                raise ValueError("labels must be integers")
            labels_np = as_int
        else:
            raise ValueError(f"labels must be integers, got dtype {labels_np.dtype}")
    labels_i = labels_np.astype(np.int64)
    if int(labels_i.min()) < 0 or int(labels_i.max()) >= k:
        raise ValueError(f"labels out of range [0, {k - 1}]")

    row_max = logits_np.max(axis=1, keepdims=True)
    shifted = logits_np - row_max
    lse = row_max + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = logits_np - lse
    probs = np.exp(log_probs)

    rows = np.arange(n)
    true_logp = log_probs[rows, labels_i]
    nll = float(np.mean(-true_logp))

    # Stable descending sort; rank of the true label determines top-k hits.
    order = np.argsort(-logits_np, axis=1, kind="stable")
    ranks = np.argmax(order == labels_i[:, None], axis=1)
    top1 = float(np.mean(ranks < 1))
    top3 = float(np.mean(ranks < min(3, k)))
    top5 = float(np.mean(ranks < min(5, k)))

    entropy_rows = -np.sum(probs * log_probs, axis=1)
    entropy = float(np.mean(np.maximum(entropy_rows, 0.0)))

    confidence = probs.max(axis=1)
    predicted = logits_np.argmax(axis=1)
    correct = (predicted == labels_i).astype(np.float64)
    bins = np.minimum(
        (confidence * float(num_bins)).astype(np.int64), num_bins - 1
    )
    ece = 0.0
    for b in range(num_bins):
        mask = bins == b
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        acc_b = float(np.mean(correct[mask]))
        conf_b = float(np.mean(confidence[mask]))
        ece += (count / n) * abs(acc_b - conf_b)

    result: dict[str, float | int] = {
        "loss": nll,
        "nll": nll,
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "entropy": entropy,
        "ece": float(ece),
        "n": n,
    }
    for key, val in result.items():
        if key != "n" and not math.isfinite(float(val)):
            raise ValueError(f"computed non-finite metric {key}={val}")
    return result


# ---------------------------------------------------------------------------
# Device / AMP / seeding helpers
# ---------------------------------------------------------------------------
def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda``/``cuda:N`` to a torch device."""
    if isinstance(device, torch.device):
        dev = device
    else:
        key = str(device if device is not None else "auto").strip().lower()
        if key in ("", "auto"):
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif key == "cpu":
            dev = torch.device("cpu")
        elif key == "cuda" or key.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA device requested but torch.cuda.is_available() is False"
                )
            dev = torch.device(key)
        else:
            raise ValueError(
                f"Unsupported device {device!r}; expected auto, cpu, cuda or cuda:N"
            )
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is not available")
    return dev


def resolve_amp(
    amp: str | None, device: torch.device
) -> tuple[str, torch.dtype | None, bool]:
    """Return ``(effective_amp_name, dtype, active)``.

    ``amp`` may be ``none``/``bf16``/``fp16``/``off``.  AMP is only active on
    CUDA devices; on CPU it is ignored gracefully (effective ``none``).
    """
    key = str(amp if amp is not None else "none").strip().lower()
    if key in ("", "none", "off", "false", "0"):
        return "none", None, False
    if key == "bf16":
        dtype = torch.bfloat16
    elif key == "fp16":
        dtype = torch.float16
    else:
        raise ValueError(f"Unsupported --amp value {amp!r}; expected none, bf16 or fp16")
    if device.type != "cuda":
        return "none", None, False
    return key, dtype, True


def autocast_context(device: torch.device, amp_dtype: torch.dtype | None):
    """Context manager for CUDA autocast across torch versions."""
    if amp_dtype is None or torch.device(device).type != "cuda":
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        return torch.cuda.amp.autocast(dtype=amp_dtype)


def make_grad_scaler(device: torch.device, amp_name: str):
    """GradScaler enabled only for fp16 on CUDA (bf16/fp32 are no-ops)."""
    enabled = torch.device(device).type == "cuda" and str(amp_name).lower() == "fp16"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and Torch RNGs deterministically."""
    seed_i = int(seed)
    random.seed(seed_i)
    np.random.seed(seed_i % (2**32))
    torch.manual_seed(seed_i)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_i)
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:  # pragma: no cover
            pass


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    features: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 4096,
) -> np.ndarray:
    """Run ``model`` in eval mode and return float32 logits as numpy ``(N, 90)``."""
    model.eval()
    dev = torch.device(device)
    x_arr = np.asarray(features, dtype=np.float32)
    if x_arr.ndim != 2:
        raise ValueError(f"features must be 2D, got shape {x_arr.shape}")
    n = int(x_arr.shape[0])
    if n == 0:
        num_actions = int(getattr(model, "num_actions", contracts.NUM_ACTIONS))
        return np.empty((0, num_actions), dtype=np.float32)
    step = max(1, int(batch_size))
    out_parts: list[np.ndarray] = []
    for start in range(0, n, step):
        end = min(n, start + step)
        xb = torch.from_numpy(np.ascontiguousarray(x_arr[start:end])).to(dev)
        logits = model(xb).float()
        out_parts.append(logits.cpu().numpy())
    return np.concatenate(out_parts, axis=0)


# ---------------------------------------------------------------------------
# Checkpoint IO
# ---------------------------------------------------------------------------
def save_id_checkpoint(
    out_dir: str | os.PathLike[str],
    model: InverseDynamicsNet,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically write ``id_model.pt`` + ``manifest.json`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_dict = dict(meta or {})
    cfg = model.get_config()
    feature_version = str(meta_dict.get("feature_version", FEATURE_VERSION))
    dataset_sha = meta_dict.get("dataset_sha256")
    payload: dict[str, Any] = {
        "format": ID_CHECKPOINT_FORMAT,
        "version": ID_CHECKPOINT_VERSION,
        "feature_version": feature_version,
        "input_dim": int(cfg["input_dim"]),
        "num_actions": int(cfg["num_actions"]),
        "model_config": cfg,
        "state_dict": {
            k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()
        },
        "metadata": meta_dict,
        "dataset_sha256": dataset_sha,
    }
    model_path = out / ID_MODEL_FILENAME
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{ID_MODEL_FILENAME}.", suffix=".tmp", dir=str(out)
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, model_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    model_bytes = int(model_path.stat().st_size)
    model_sha = contracts.sha256_file(model_path)
    manifest: dict[str, Any] = {
        "format": ID_CHECKPOINT_FORMAT,
        "version": ID_CHECKPOINT_VERSION,
        "model_file": ID_MODEL_FILENAME,
        "model_bytes": model_bytes,
        "model_sha256": model_sha,
        "feature_version": feature_version,
        "input_dim": int(cfg["input_dim"]),
        "num_actions": int(cfg["num_actions"]),
        "model_config": cfg,
        "dataset_sha256": dataset_sha,
        "metadata": meta_dict,
        "created_utc": utc_now(),
    }
    for key in (
        "rows",
        "train_rows",
        "val_rows",
        "feature_dim",
        "cars_per_env",
        "epochs",
        "train_metrics",
        "val_metrics",
        "gate",
        "best_epoch",
        "best_val_top1",
    ):
        if key in meta_dict:
            manifest[key] = meta_dict[key]
    manifest_path = out / ID_MANIFEST_FILENAME
    contracts.write_json_atomic(manifest_path, manifest)
    return {
        "dir": str(out),
        "model_path": str(model_path),
        "manifest_path": str(manifest_path),
        "model_bytes": model_bytes,
        "model_sha256": model_sha,
        "manifest": manifest,
    }


def load_id_checkpoint(
    checkpoint: str | os.PathLike[str],
    device: str | torch.device = "cpu",
) -> tuple[InverseDynamicsNet, dict[str, Any]]:
    """Load an ID checkpoint (directory or ``.pt`` file), returning ``(model, meta)``.

    The model is returned in eval mode on ``device``.  Uses
    ``torch.load(..., weights_only=False)``.
    """
    ckpt_path = Path(checkpoint)
    if ckpt_path.is_dir():
        pt_path = ckpt_path / ID_MODEL_FILENAME
        manifest_path = ckpt_path / ID_MANIFEST_FILENAME
    else:
        pt_path = ckpt_path
        manifest_path = ckpt_path.parent / ID_MANIFEST_FILENAME
    if not pt_path.is_file():
        raise FileNotFoundError(f"ID checkpoint model file not found: {pt_path}")
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"{pt_path}: invalid ID checkpoint payload")
    cfg = payload.get("model_config")
    if not isinstance(cfg, dict):
        raise ValueError(f"{pt_path}: checkpoint missing model_config")
    model = InverseDynamicsNet(
        input_dim=int(cfg["input_dim"]),
        hidden_dims=[int(h) for h in cfg["hidden_dims"]],
        activation=str(cfg.get("activation", DEFAULT_ACTIVATION)),
        layer_norm=bool(cfg.get("layer_norm", True)),
        residual=bool(cfg.get("residual", True)),
        num_actions=int(cfg.get("num_actions", contracts.NUM_ACTIONS)),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    dev = torch.device(device)
    model.to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)

    payload_meta = dict(payload.get("metadata") or payload.get("meta") or {})
    manifest = None
    if manifest_path.is_file():
        try:
            manifest = contracts.read_json(manifest_path)
        except (OSError, ValueError):
            manifest = None
    info: dict[str, Any] = {
        "input_dim": int(cfg["input_dim"]),
        "num_actions": int(cfg.get("num_actions", contracts.NUM_ACTIONS)),
        "feature_version": str(
            payload.get(
                "feature_version",
                payload_meta.get("feature_version", FEATURE_VERSION),
            )
        ),
        "model_config": dict(cfg),
        "metadata": payload_meta,
        "dataset_sha256": payload.get(
            "dataset_sha256", payload_meta.get("dataset_sha256")
        ),
        "model_path": str(pt_path),
        "model_sha256": contracts.sha256_file(pt_path),
        "manifest": manifest,
    }
    return model, info


# ---------------------------------------------------------------------------
# IDG1 dataset loading and deterministic split
# ---------------------------------------------------------------------------
def load_idg1_dataset(
    data_dir: str | os.PathLike[str],
    max_rows: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load an IDG1 dataset directory into concatenated numpy arrays.

    Reads ``manifest.json`` + shard files via ``contracts.iter_shard_paths`` /
    ``contracts.load_idg1`` (falls back to a sorted ``shards/*.idg1`` glob if
    the manifest has no shard list).  ``max_rows`` takes a deterministic prefix
    of rows in shard order.  Returns ``(dataset, meta)``.
    """
    root = Path(data_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"IDG1 manifest not found: {manifest_path}")
    manifest = contracts.read_json(manifest_path)
    try:
        paths = contracts.iter_shard_paths(root, "idg1")
    except Exception:
        paths = []
    shard_specs: list[tuple[str, Path]] = []
    if paths:
        for p in paths:
            try:
                rel = p.relative_to(root).as_posix()
            except ValueError:
                rel = str(p)
            shard_specs.append((rel, p))
    else:
        shard_specs = manifest_shard_specs(
            root, manifest, default_subdir="shards", default_suffix=".idg1"
        )
    if not shard_specs:
        raise ValueError(f"{root}: no IDG1 shards found")

    shard_hashes: list[tuple[str, str]] = []
    for rel, path in shard_specs:
        if not path.is_file():
            raise FileNotFoundError(f"IDG1 shard not found: {path}")
        shard_hashes.append((rel, contracts.sha256_file(path)))
    content_sha = content_sha256_from_digests(shard_hashes)

    if max_rows is not None:
        max_rows = int(max_rows)
        if max_rows < 0:
            raise ValueError(f"max_rows must be >= 0, got {max_rows}")

    states_l: list[np.ndarray] = []
    next_l: list[np.ndarray] = []
    actions_l: list[np.ndarray] = []
    mut_l: list[np.ndarray] = []
    agent_l: list[np.ndarray] = []
    cars: int | None = None
    feature_f: int | None = None
    total = 0
    shard_infos: list[dict[str, Any]] = []
    for idx, (rel, path) in enumerate(shard_specs):
        arrays, smeta = contracts.load_idg1(path)
        st = np.asarray(arrays["states"], dtype=np.float32)
        if st.ndim != 2:
            raise ValueError(f"{path}: states must be 2D, got {st.shape}")
        f_dim = int(st.shape[1])
        if feature_f is None:
            feature_f = f_dim
        elif f_dim != feature_f:
            raise ValueError(
                f"{path}: inconsistent state dim {f_dim} (expected {feature_f})"
            )
        c_meta = smeta.get("cars_per_env")
        if c_meta is not None:
            c = int(c_meta)
            if contracts.floats_per_state(c) != f_dim:
                raise ValueError(
                    f"{path}: cars_per_env={c} incompatible with states dim {f_dim}"
                )
        else:
            if (f_dim - contracts.BALL_FLOATS) % contracts.CAR_FLOATS != 0:
                raise ValueError(f"{path}: cannot infer cars_per_env from dim {f_dim}")
            c = (f_dim - contracts.BALL_FLOATS) // contracts.CAR_FLOATS
        if cars is None:
            cars = c
        elif c != cars:
            raise ValueError(
                f"{path}: inconsistent cars_per_env {c} (expected {cars})"
            )
        shard_rows = int(st.shape[0])
        remaining = None if max_rows is None else max_rows - total
        take = 0
        if remaining is None:
            take = shard_rows
        elif remaining > 0:
            take = min(shard_rows, remaining)
        if take > 0:
            states_l.append(np.array(st[:take], dtype=np.float32, copy=True))
            next_l.append(
                np.array(arrays["next_states"][:take], dtype=np.float32, copy=True)
            )
            actions_l.append(np.array(arrays["actions"][:take], dtype=np.uint8, copy=True))
            mut_l.append(
                np.array(arrays["mutator_id"][:take], dtype=np.uint8, copy=True)
            )
            agent_l.append(
                np.array(arrays["agent_idx"][:take], dtype=np.uint8, copy=True)
            )
            total += take
        shard_infos.append(
            {
                "file": rel,
                "sha256": shard_hashes[idx][1],
                "rows_total": shard_rows,
                "rows_taken": int(take),
                "cars_per_env": int(c),
            }
        )

    assert cars is not None and feature_f is not None
    if states_l:
        states = np.concatenate(states_l, axis=0)
        next_states = np.concatenate(next_l, axis=0)
        actions = np.concatenate(actions_l, axis=0)
        mutator_id = np.concatenate(mut_l, axis=0)
        agent_idx = np.concatenate(agent_l, axis=0)
    else:
        states = np.empty((0, feature_f), dtype=np.float32)
        next_states = np.empty((0, feature_f), dtype=np.float32)
        actions = np.empty((0,), dtype=np.uint8)
        mutator_id = np.empty((0,), dtype=np.uint8)
        agent_idx = np.empty((0,), dtype=np.uint8)
    rows = int(states.shape[0])
    if rows:
        if int(actions.max()) >= contracts.NUM_ACTIONS:
            raise ValueError("IDG1 action index out of range")
        if int(agent_idx.max()) >= cars:
            raise ValueError(
                f"IDG1 agent_idx out of range for cars_per_env={cars}"
            )

    dataset: dict[str, Any] = {
        "states": states,
        "next_states": next_states,
        "actions": actions,
        "mutator_id": mutator_id,
        "agent_idx": agent_idx,
        "cars_per_env": int(cars),
        "feature_dim": feature_dim(cars),
        "state_dim": int(feature_f),
        "rows": rows,
        "shards": shard_infos,
    }
    meta: dict[str, Any] = {
        "data_dir": str(root),
        "manifest": manifest,
        "manifest_sha256": contracts.sha256_file(manifest_path),
        "dataset_sha256": content_sha,
        "shards": shard_infos,
        "cars_per_env": int(cars),
        "state_dim": int(feature_f),
        "feature_dim": feature_dim(cars),
        "rows": rows,
        "rows_available": int(sum(info["rows_total"] for info in shard_infos)),
        "max_rows": max_rows,
    }
    return dataset, meta


def split_indices(
    mutator_id: np.ndarray,
    *,
    val_frac: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic train/val index split.

    Strategy:
      * Validate ``0 <= val_frac < 1``.
      * If there are >= 2 distinct mutators and >= 20 rows, split each mutator
        group independently (stratified; deterministic shuffle seeded per
        ``(seed, mutator)``) with at least one val row per group of >= 2 rows.
      * Otherwise fall back to a row hash/mod split: per-row uniform values
        from ``np.random.default_rng(seed)``; ``val = u < val_frac``, with a
        fallback to keep at least one val and one train row when possible.

    Returns sorted ``int64`` index arrays ``(train_idx, val_idx)``.
    """
    mut = np.asarray(mutator_id).reshape(-1)
    n = int(mut.shape[0])
    val_frac_f = float(val_frac)
    if not math.isfinite(val_frac_f) or val_frac_f < 0.0 or val_frac_f >= 1.0:
        raise ValueError(f"val_frac must be in [0, 1), got {val_frac}")
    seed_i = int(seed)
    if seed_i < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    if n == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    if val_frac_f == 0.0:
        return np.arange(n, dtype=np.int64), np.empty((0,), dtype=np.int64)

    uniq, counts = np.unique(mut, return_counts=True)
    if len(uniq) >= 2 and n >= 20:
        train_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []
        for m_val, count in zip(uniq, counts):
            idx = np.flatnonzero(mut == m_val)
            group_seed = (seed_i * 1000003 + int(m_val) * 9176 + 17) % (2**32)
            rng = np.random.default_rng(group_seed)
            perm = rng.permutation(idx)
            c = int(count)
            if c >= 2:
                n_val = int(round(c * val_frac_f))
                n_val = min(max(n_val, 1), c - 1)
            else:
                n_val = 0
            val_parts.append(perm[:n_val])
            train_parts.append(perm[n_val:])
        train_idx = np.sort(np.concatenate(train_parts)).astype(np.int64)
        val_idx = np.sort(np.concatenate(val_parts)).astype(np.int64)
        if val_idx.size > 0 and train_idx.size > 0:
            return train_idx, val_idx

    # Row hash/mod fallback (single mutator or very small dataset).
    rng = np.random.default_rng(seed_i)
    u = rng.random(n)
    val_mask = u < val_frac_f
    if not val_mask.any() and n >= 2:
        val_mask[int(np.argmin(u))] = True
    if val_mask.all() and n >= 2:
        val_mask[int(np.argmax(u))] = False
    train_idx = np.flatnonzero(~val_mask).astype(np.int64)
    val_idx = np.flatnonzero(val_mask).astype(np.int64)
    return train_idx, val_idx


def split_idg1_dataset(
    dataset: Mapping[str, Any] | np.ndarray,
    *,
    val_frac: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split helper accepting either an IDG1 dataset dict or a mutator_id array."""
    if isinstance(dataset, Mapping):
        mut = np.asarray(dataset["mutator_id"])
    else:
        mut = np.asarray(dataset)
    return split_indices(mut, val_frac=val_frac, seed=seed)


# ---------------------------------------------------------------------------
# Aerial subset / gate evaluation
# ---------------------------------------------------------------------------
def identify_aerial_rows(
    states: np.ndarray,
    mutator_id: np.ndarray | None = None,
    agent_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask of aerial-like rows.

    A row is aerial-like if its ``mutator_id`` is one of ``AERIAL_MUTATOR_IDS``
    (5,6,7,10,11,12) OR ball z >= 250 and focus car z >= 120 (thresholds from
    ``contracts.THRESHOLDS``: ``air_dribble_min_ball_z``, ``car_airborne_z``).
    """
    s = np.asarray(states, dtype=np.float32)
    m, cars = _state_layout(s)
    mask = np.zeros(m, dtype=bool)
    if mutator_id is not None:
        mut = np.asarray(mutator_id)
        if mut.shape != (m,):
            raise ValueError(
                f"mutator_id shape {mut.shape} != ({m},)"
            )
        mask |= np.isin(mut.astype(np.int64), np.asarray(AERIAL_MUTATOR_IDS))
    if agent_idx is None:
        ai = np.zeros(m, dtype=np.int64)
    else:
        ai = np.asarray(agent_idx).astype(np.int64).reshape(-1)
        if ai.shape != (m,):
            raise ValueError(f"agent_idx shape {ai.shape} != ({m},)")
        ai = np.clip(ai, 0, cars - 1)
    if m:
        ball_z = s[:, 2]
        car_z = s[np.arange(m), contracts.BALL_FLOATS + contracts.CAR_FLOATS * ai + 2]
        min_ball_z = float(contracts.THRESHOLDS["air_dribble_min_ball_z"])
        min_car_z = float(contracts.THRESHOLDS["car_airborne_z"])
        ball_ok = np.isfinite(ball_z) & (ball_z >= min_ball_z)
        car_ok = np.isfinite(car_z) & (car_z >= min_car_z)
        mask |= ball_ok & car_ok
    return mask


def build_gate_fields(
    val_metrics: Mapping[str, Any],
    aerial_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build provisional W0 gate fields from held-out metrics."""
    top1 = float(val_metrics.get("top1", 0.0))
    top3 = float(val_metrics.get("top3", 0.0))
    aerial_n = int(aerial_metrics.get("n", 0)) if aerial_metrics else 0
    aerial_top1: float | None = None
    aerial_top3: float | None = None
    aerial_nll: float | None = None
    if aerial_metrics is not None and aerial_n > 0:
        aerial_top1 = float(aerial_metrics.get("top1", 0.0))
        aerial_top3 = float(aerial_metrics.get("top3", 0.0))
        aerial_nll = float(aerial_metrics.get("nll", 0.0))
    return {
        "gate_global_top1_min": GATE_GLOBAL_TOP1_MIN,
        "gate_aerial_top1_min": GATE_AERIAL_TOP1_MIN,
        "gate_top3_min": GATE_TOP3_MIN,
        "gate_passed": bool(
            top1 >= GATE_GLOBAL_TOP1_MIN or top3 >= GATE_TOP3_MIN
        ),
        "global_top1": top1,
        "global_top3": top3,
        "aerial_top1": aerial_top1,
        "aerial_top3": aerial_top3,
        "aerial_nll": aerial_nll,
        "aerial_rows": aerial_n,
        "gate_aerial_passed": (
            None if aerial_top1 is None else bool(aerial_top1 >= GATE_AERIAL_TOP1_MIN)
        ),
    }


__all__ = [
    "ACTIVATION_NAMES",
    "AERIAL_MUTATOR_IDS",
    "ACTION_DIM",
    "DEFAULT_ACTIVATION",
    "DEFAULT_HIDDEN_DIMS",
    "FEATURE_VERSION",
    "GATE_AERIAL_TOP1_MIN",
    "GATE_GLOBAL_TOP1_MIN",
    "GATE_TOP3_MIN",
    "ID_CHECKPOINT_FORMAT",
    "ID_CHECKPOINT_VERSION",
    "ID_MANIFEST_FILENAME",
    "ID_MODEL_FILENAME",
    "InverseDynamicsNet",
    "MAX_AGENTS",
    "autocast_context",
    "build_gate_fields",
    "build_pair_feature_matrix",
    "compute_metrics",
    "content_sha256_from_digests",
    "dataset_content_sha256",
    "feature_dim",
    "identify_aerial_rows",
    "load_id_checkpoint",
    "load_idg1_dataset",
    "make_grad_scaler",
    "manifest_shard_specs",
    "pair_features",
    "pair_features_all_agents",
    "predict_logits",
    "quat_to_forward_up",
    "resolve_amp",
    "resolve_device",
    "save_id_checkpoint",
    "scale_state",
    "set_seed",
    "split_idg1_dataset",
    "split_indices",
    "state_feature_dim",
    "utc_now",
]
