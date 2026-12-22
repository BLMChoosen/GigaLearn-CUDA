"""Phase 5B (Imitation / BC Stage 1) shared contracts and binary container IO.

This module is the single source of truth for the on-disk formats ``RLD1``,
``IDG1``, ``PSL1`` and the ``.npz`` policy bundle exchanged with the C++
``--init-policy-weights`` loader.  Do not change the magic numbers, field
layouts or category bit positions without updating ``docs/PHASE5B_IMITATION.md``
and the C++ reader in ``src/models.cpp``.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Version / timing / geometry constants
# ---------------------------------------------------------------------------
PHASE5B_FORMAT_VERSION = 1
POLICY_NPZ_FORMAT = "gigalearn-cuda-policy-npz"
POLICY_NPZ_VERSION = 1

TICK_RATE = 120.0
TICK_SKIP = 8
RESAMPLE_HZ = 15.0
RESAMPLE_DT = TICK_SKIP / TICK_RATE  # 1/15 s

BALL_FLOATS = 9
CAR_FLOATS = 14

MODE_TO_CARS = {
    "1v0": 1,
    "1v1": 2,
    "2v2": 4,
    "3v3": 6,
}

# DefaultObs layout: 51 + 19 * cars_per_env
OBS_HEADER_DIM = 51
PLAYER_OBS_DIM = 19
NUM_ACTIONS = 90
ACTION_ELEM_COUNT = 8

# ---------------------------------------------------------------------------
# RLD1 phases and category mask bits
# ---------------------------------------------------------------------------
PHASE_ACTIVE = 0
PHASE_KICKOFF = 1
PHASE_GOAL = 2
PHASE_PAUSED = 3
PHASE_NAMES = ("active", "kickoff", "goal", "paused")

CATEGORY_NAMES = (
    "ball_above_crossbar",  # bit 0: ball z >= 650
    "air_car_ball_contact",  # bit 1: airborne car (z > 120) touching/near ball
    "flip_after_aerial",  # bit 2: airborne car near ball while rotating/flipping fast
    "air_dribble_window",  # bit 3: >=3 aerial touches within 1.25 s (window member)
    "backboard_window",  # bit 4: |ball.y| >= 4300 and ball.z > 650
    "wall_air_window",  # bit 5: car on/near wall above ground while ball high
    "hood_window",  # bit 6: ball within 260 uu of car in inverted/hood geometry
    "aerial_dense",  # bit 7: union of high-aerial signals (weighted 2.5x default)
)
CATEGORY_BITS = {name: (1 << i) for i, name in enumerate(CATEGORY_NAMES)}
CATEGORY_ALL_BITS = (1 << len(CATEGORY_NAMES)) - 1

# Frozen thresholds aligned with include/gigalearn_cuda/mechanic_detector.cuh
# (offline approximations are documented in docs/PHASE5B_IMITATION.md).
THRESHOLDS: dict[str, float | int] = {
    "ball_above_crossbar_z": 650.0,
    "car_airborne_z": 120.0,
    "air_car_touch_dist": 320.0,
    "flip_min_ang_vel": 2.5,
    "flip_max_air_time": 2.5,
    "air_dribble_min_ball_z": 250.0,
    "air_dribble_min_touches": 3,
    "air_dribble_max_gap_s": 1.25,
    "flip_reset_min_ball_z": 250.0,
    "flip_reset_min_car_z": 120.0,
    "backboard_min_abs_y": 4300.0,
    "backboard_min_z": 650.0,
    "backboard_hard_abs_y": 4900.0,
    "wall_side_x": 3550.0,
    "wall_back_y": 4600.0,
    "wall_min_z": 150.0,
    "hood_max_ball_dist": 260.0,
    "hood_max_car_up_z": 0.35,
    "aerial_dense_ball_z": 450.0,
    "aerial_dense_car_z": 300.0,
    "aerial_dense_min_ball_speed": 700.0,
}

# Default oversampling weights per category (materialized into sample_weight_base).
DEFAULT_OVERSAMPLE: dict[str, float] = {
    "ball_above_crossbar": 1.5,
    "air_car_ball_contact": 2.0,
    "flip_after_aerial": 2.5,
    "air_dribble_window": 2.5,
    "backboard_window": 2.0,
    "wall_air_window": 1.75,
    "hood_window": 2.0,
    "aerial_dense": 2.5,
}


def mode_to_cars(mode: str) -> int:
    key = str(mode).strip().lower()
    if key not in MODE_TO_CARS:
        raise ValueError(
            f"Unsupported mode {mode!r}; expected one of {sorted(MODE_TO_CARS)}"
        )
    return MODE_TO_CARS[key]


def floats_per_state(cars_per_env: int) -> int:
    cars = int(cars_per_env)
    if not (1 <= cars <= 8):
        raise ValueError(f"cars_per_env must be in [1, 8], got {cars_per_env}")
    return BALL_FLOATS + CAR_FLOATS * cars


def obs_dim_for_cars(cars_per_env: int) -> int:
    return OBS_HEADER_DIM + PLAYER_OBS_DIM * int(cars_per_env)


def obs_dim_for_mode(mode: str) -> int:
    return obs_dim_for_cars(mode_to_cars(mode))


# ---------------------------------------------------------------------------
# Canonical 90-action table (mirrors src/action_parser.cu exactly)
# ---------------------------------------------------------------------------
# Column order matches parsed actions / RocketSim action tensor:
# [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]
def build_action_table() -> np.ndarray:
    table = np.zeros((NUM_ACTIONS, ACTION_ELEM_COUNT), dtype=np.float32)
    bool_vals = (0.0, 1.0)
    float_vals = (-1.0, 0.0, 1.0)
    idx = 0
    # Ground actions 0..23
    for throttle in float_vals:
        for steer in float_vals:
            for boost in bool_vals:
                for handbrake in bool_vals:
                    if boost == 1.0 and throttle != 1.0:
                        continue
                    table[idx] = (throttle, steer, 0.0, steer, 0.0, 0.0, boost, handbrake)
                    idx += 1
    num_ground = idx
    assert num_ground == 24
    # Aerial actions 24..89
    for pitch in float_vals:
        for yaw in float_vals:
            for roll in float_vals:
                for jump in bool_vals:
                    for boost in bool_vals:
                        if jump == 1.0 and yaw != 0.0:
                            continue
                        if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                            continue
                        handbrake = (
                            1.0
                            if jump == 1.0 and (pitch != 0.0 or yaw != 0.0 or roll != 0.0)
                            else 0.0
                        )
                        table[idx] = (boost, yaw, pitch, yaw, roll, jump, boost, handbrake)
                        idx += 1
    assert idx == NUM_ACTIONS, f"action table built {idx} entries"
    return table


ACTION_TABLE = build_action_table()


def action_table_flags() -> dict[str, np.ndarray]:
    tab = ACTION_TABLE
    throttle = tab[:, 0]
    yaw = tab[:, 3]
    jump = tab[:, 5]
    boost = tab[:, 6]
    handbrake = tab[:, 7]
    jump_m = (jump != 0.0).astype(np.uint8)
    boost_m = (boost != 0.0).astype(np.uint8)
    ground = (np.arange(NUM_ACTIONS) < 24).astype(np.uint8)
    is_air = np.zeros(NUM_ACTIONS, dtype=bool)
    idx = np.arange(NUM_ACTIONS)
    is_air |= (idx > 24) & (jump == 0.0)
    is_air |= (idx < 24) & (throttle == boost) & ((yaw != 0.0) == (handbrake != 0.0))
    return {
        "ground": ground,
        "air": is_air.astype(np.uint8),
        "jump": jump_m,
        "boost": boost_m,
    }


# ---------------------------------------------------------------------------
# Binary container helpers
# ---------------------------------------------------------------------------
_HEADER_PREFIX = struct.Struct("<4sII")  # magic, version, header_len
_ALIGN = 16

_DTYPE_ALIASES = {
    "<f4": "<f4",
    "f4": "<f4",
    "<f2": "<f2",
    "f2": "<f2",
    "<u1": "<u1",
    "u1": "<u1",
    "<u2": "<u2",
    "u2": "<u2",
    "<u4": "<u4",
    "u4": "<u4",
    "<u8": "<u8",
    "u8": "<u8",
    "<i8": "<i8",
    "i8": "<i8",
}


def _normalize_dtype(name: str) -> str:
    key = str(name).lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"Unsupported container dtype {name!r}")
    return _DTYPE_ALIASES[key]


def write_json_atomic(path: str | os.PathLike[str], obj: Any, *, indent: int = 2) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=indent, sort_keys=True).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, out)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_container(
    path: str | os.PathLike[str],
    magic: bytes,
    arrays: Sequence[tuple[str, np.ndarray]],
    meta: Mapping[str, Any] | None = None,
    *,
    version: int = PHASE5B_FORMAT_VERSION,
) -> dict[str, Any]:
    """Atomically write ``magic | version | header_len | JSON header | pad | payload``."""
    magic_b = bytes(magic)
    if len(magic_b) != 4:
        raise ValueError(f"magic must be 4 bytes, got {magic!r}")
    fields: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for name, arr in arrays:
        a = np.asarray(arr)
        if a.dtype == np.bool_:
            a = a.astype(np.uint8)
        dtype_le = a.dtype.newbyteorder("<")
        if a.dtype.byteorder not in ("=", "|") and a.dtype.byteorder != "<":
            raise ValueError(f"{name}: non-little-endian array dtype {a.dtype}")
        if a.dtype.byteorder == ">":
            raise ValueError(f"{name}: big-endian array dtype {a.dtype} unsupported")
        # Map numpy dtype to compact tag used by the header JSON.
        if dtype_le == np.dtype("float32"):
            tag = "<f4"
        elif dtype_le == np.dtype("float16"):
            tag = "<f2"
        elif dtype_le == np.dtype("uint8"):
            tag = "<u1"
        elif dtype_le == np.dtype("uint16"):
            tag = "<u2"
        elif dtype_le == np.dtype("uint32"):
            tag = "<u4"
        elif dtype_le == np.dtype("uint64"):
            tag = "<u8"
        elif dtype_le == np.dtype("int64"):
            tag = "<i8"
        else:
            raise ValueError(f"{name}: unsupported dtype {a.dtype}")
        contiguous = np.ascontiguousarray(a, dtype=tag)
        raw = contiguous.tobytes(order="C")
        fields.append(
            {
                "name": name,
                "dtype": tag,
                "shape": list(contiguous.shape),
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        chunks.append(raw)
        offset += len(raw)

    header_obj = {
        "format": magic_b.decode("ascii"),
        "version": int(version),
        "meta": dict(meta or {}),
        "fields": fields,
        "payload_bytes": offset,
    }
    header_bytes = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    prefix = _HEADER_PREFIX.pack(magic_b, int(version), len(header_bytes))
    pad_len = (-(len(prefix) + len(header_bytes))) % _ALIGN
    blob = prefix + header_bytes + (b"\x00" * pad_len) + b"".join(chunks)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, out)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return {
        "bytes": len(blob),
        "sha256": sha256_bytes(blob),
        "header": header_obj,
    }


def read_container(
    path: str | os.PathLike[str],
    expected_magic: bytes | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Read a container written by :func:`write_container`.

    Returns ``(arrays, meta, header)``.
    """
    file_path = Path(path)
    raw = file_path.read_bytes()
    if len(raw) < _HEADER_PREFIX.size:
        raise ValueError(f"{file_path}: file too small ({len(raw)} bytes)")
    magic, version, header_len = _HEADER_PREFIX.unpack_from(raw, 0)
    if expected_magic is not None and magic != bytes(expected_magic):
        raise ValueError(f"{file_path}: invalid magic {magic!r}, expected {bytes(expected_magic)!r}")
    header_start = _HEADER_PREFIX.size
    header_end = header_start + header_len
    if header_end > len(raw):
        raise ValueError(f"{file_path}: truncated header")
    try:
        header = json.loads(raw[header_start:header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{file_path}: invalid JSON header: {exc}") from exc
    if int(header.get("version", -1)) != int(version):
        raise ValueError(f"{file_path}: header version mismatch")
    pad_len = (-(header_end)) % _ALIGN
    payload_start = header_end + pad_len
    payload_bytes = int(header.get("payload_bytes", -1))
    if payload_bytes < 0 or payload_start + payload_bytes != len(raw):
        raise ValueError(
            f"{file_path}: payload size mismatch (expected {payload_bytes}, "
            f"file has {len(raw) - payload_start})"
        )
    arrays: dict[str, np.ndarray] = {}
    payload = memoryview(raw)[payload_start:]
    for field in header.get("fields", []):
        name = str(field["name"])
        dtype = np.dtype(_normalize_dtype(field["dtype"]))
        shape = tuple(int(v) for v in field["shape"])
        offset = int(field["offset"])
        nbytes = int(field["nbytes"])
        expected_n = int(np.prod(shape)) * dtype.itemsize if shape else dtype.itemsize
        if expected_n != nbytes or offset < 0 or offset + nbytes > payload_bytes:
            raise ValueError(f"{file_path}: corrupt field descriptor for {name!r}")
        arr = np.frombuffer(payload, dtype=dtype, count=nbytes // dtype.itemsize, offset=offset)
        arrays[name] = arr.reshape(shape)
    meta = dict(header.get("meta", {}))
    return arrays, meta, header


def peek_container_meta(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    file_path = Path(path)
    with open(file_path, "rb") as f:
        prefix = f.read(_HEADER_PREFIX.size)
        if len(prefix) < _HEADER_PREFIX.size:
            raise ValueError(f"{file_path}: file too small")
        magic, version, header_len = _HEADER_PREFIX.unpack(prefix)
        header_bytes = f.read(header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    return dict(header.get("meta", {})), header


# ---------------------------------------------------------------------------
# RLD1 / IDG1 / PSL1 typed helpers
# ---------------------------------------------------------------------------
RLD1_MAGIC = b"RLD1"
IDG1_MAGIC = b"IDG1"
PSL1_MAGIC = b"PSL1"


def write_rld1(
    path: str | os.PathLike[str],
    *,
    states: np.ndarray,
    time_s: np.ndarray,
    phase: np.ndarray,
    category_mask: np.ndarray,
    sample_weight_base: np.ndarray,
    episode_offsets: np.ndarray,
    replay_hash: np.ndarray,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    return write_container(
        path,
        RLD1_MAGIC,
        [
            ("states", np.asarray(states, dtype=np.float32)),
            ("time_s", np.asarray(time_s, dtype=np.float32)),
            ("phase", np.asarray(phase, dtype=np.uint8)),
            ("category_mask", np.asarray(category_mask, dtype=np.uint16)),
            ("sample_weight_base", np.asarray(sample_weight_base, dtype=np.float32)),
            ("episode_offsets", np.asarray(episode_offsets, dtype=np.int64)),
            ("replay_hash", np.asarray(replay_hash, dtype=np.uint64)),
        ],
        meta,
    )


def load_rld1(path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays, meta, _ = read_container(path, RLD1_MAGIC)
    required = (
        "states",
        "time_s",
        "phase",
        "category_mask",
        "sample_weight_base",
        "episode_offsets",
        "replay_hash",
    )
    for key in required:
        if key not in arrays:
            raise ValueError(f"{path}: missing RLD1 field {key!r}")
    cars = int(meta.get("cars_per_env", 0))
    if cars <= 0:
        raise ValueError(f"{path}: RLD1 meta missing cars_per_env")
    expected_f = floats_per_state(cars)
    states = arrays["states"]
    m = states.shape[0]
    if states.ndim != 2 or states.shape[1] != expected_f:
        raise ValueError(
            f"{path}: states shape {states.shape}, expected (M, {expected_f})"
        )
    if arrays["time_s"].shape != (m,) or arrays["phase"].shape != (m,):
        raise ValueError(f"{path}: inconsistent RLD1 state field shapes")
    if arrays["category_mask"].shape != (m,) or arrays["sample_weight_base"].shape != (m,):
        raise ValueError(f"{path}: inconsistent RLD1 mask/weight shapes")
    e = int(meta.get("num_episodes", len(arrays["replay_hash"])))
    if arrays["episode_offsets"].shape != (e + 1,):
        raise ValueError(f"{path}: episode_offsets shape {arrays['episode_offsets'].shape}, expected ({e + 1},)")
    if arrays["replay_hash"].shape != (e,):
        raise ValueError(f"{path}: replay_hash shape {arrays['replay_hash'].shape}, expected ({e},)")
    if int(arrays["episode_offsets"][-1]) != m:
        raise ValueError(f"{path}: episode_offsets[-1]={int(arrays['episode_offsets'][-1])} != M={m}")
    return arrays, meta


# Note on per-agent rows: IDG1 emits one transition per (env step, car agent),
# so transitions repeat the same (states, next_states) pair for each car with
# actions[M] being that car's chosen 90-action index and agent_idx[M] the
# canonical car slot in blue-first order (0..C/2-1 = Blue, C/2..C-1 = Orange;
# for C=1 slot 0 = Blue).


def write_idg1(
    path: str | os.PathLike[str],
    *,
    states: np.ndarray,
    next_states: np.ndarray,
    actions: np.ndarray,
    mutator_id: np.ndarray | None = None,
    agent_idx: np.ndarray | None = None,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    actions_u8 = np.asarray(actions, dtype=np.uint8)
    if mutator_id is None:
        mutator_id_u8 = np.zeros((actions_u8.shape[0],), dtype=np.uint8)
    else:
        mutator_id_u8 = np.asarray(mutator_id, dtype=np.uint8)
    if agent_idx is None:
        agent_idx_u8 = np.zeros((actions_u8.shape[0],), dtype=np.uint8)
    else:
        agent_idx_u8 = np.asarray(agent_idx, dtype=np.uint8)
    return write_container(
        path,
        IDG1_MAGIC,
        [
            ("states", np.asarray(states, dtype=np.float32)),
            ("next_states", np.asarray(next_states, dtype=np.float32)),
            ("actions", actions_u8),
            ("mutator_id", mutator_id_u8),
            ("agent_idx", agent_idx_u8),
        ],
        meta,
    )


def load_idg1(path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays, meta, _ = read_container(path, IDG1_MAGIC)
    for key in ("states", "next_states", "actions", "mutator_id"):
        if key not in arrays:
            raise ValueError(f"{path}: missing IDG1 field {key!r}")
    m = arrays["states"].shape[0]
    if arrays["states"].shape != arrays["next_states"].shape:
        raise ValueError(f"{path}: states/next_states shape mismatch")
    if arrays["actions"].shape != (m,) or arrays["mutator_id"].shape != (m,):
        raise ValueError(f"{path}: IDG1 actions/mutator_id shape mismatch")
    if "agent_idx" not in arrays:
        arrays["agent_idx"] = np.zeros((m,), dtype=np.uint8)
    elif arrays["agent_idx"].shape != (m,):
        raise ValueError(f"{path}: IDG1 agent_idx shape mismatch")
    if m and int(np.max(arrays["actions"])) >= NUM_ACTIONS:
        raise ValueError(f"{path}: IDG1 action index out of range")
    return arrays, meta


def write_psl1(
    path: str | os.PathLike[str],
    *,
    probs: np.ndarray,
    top1: np.ndarray,
    confidence: np.ndarray,
    entropy: np.ndarray,
    valid: np.ndarray,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    # Rows are per (RLD1 state, car agent): row = state_index * cars_per_env + agent_idx,
    # i.e. M_psl = M_rld1 * cars_per_env.  ``probs`` is (M_psl, 90) float16.
    p = np.asarray(probs, dtype=np.float16)
    return write_container(
        path,
        PSL1_MAGIC,
        [
            ("probs", p),
            ("top1", np.asarray(top1, dtype=np.uint8)),
            ("confidence", np.asarray(confidence, dtype=np.float32)),
            ("entropy", np.asarray(entropy, dtype=np.float32)),
            ("valid", np.asarray(valid, dtype=np.uint8)),
        ],
        meta,
    )


def load_psl1(path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays, meta, _ = read_container(path, PSL1_MAGIC)
    for key in ("probs", "top1", "confidence", "entropy", "valid"):
        if key not in arrays:
            raise ValueError(f"{path}: missing PSL1 field {key!r}")
    m = arrays["probs"].shape[0]
    if arrays["probs"].shape != (m, NUM_ACTIONS):
        raise ValueError(f"{path}: PSL1 probs shape {arrays['probs'].shape}, expected ({m}, {NUM_ACTIONS})")
    for key in ("top1", "confidence", "entropy", "valid"):
        if arrays[key].shape != (m,):
            raise ValueError(f"{path}: PSL1 field {key!r} shape {arrays[key].shape}, expected ({m},)")
    return arrays, meta


# ---------------------------------------------------------------------------
# Policy .npz bundle (shared with C++ --init-policy-weights)
# ---------------------------------------------------------------------------
def write_policy_npz(
    path: str | os.PathLike[str],
    state_dict: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Write an uncompressed ``.npz`` (ZIP stored) readable by C++ and NumPy.

    Arrays are keyed ``policy.<seq_key>`` / ``shared_head.<seq_key>``.  The
    JSON metadata is stored in the uint8 array ``metadata``.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_full = dict(metadata)
    meta_full.setdefault("format", POLICY_NPZ_FORMAT)
    meta_full.setdefault("version", POLICY_NPZ_VERSION)
    meta_bytes = json.dumps(meta_full, sort_keys=True, separators=(",", ":")).encode("utf-8")
    arrays: dict[str, np.ndarray] = {}
    for name, arr in sorted(state_dict.items()):
        a = np.ascontiguousarray(arr, dtype="<f4")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"policy weight {name!r} contains non-finite values")
        arrays[str(name)] = a
    arrays["metadata"] = np.frombuffer(meta_bytes, dtype=np.uint8).copy()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, out)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return {
        "path": str(out),
        "bytes": out.stat().st_size,
        "sha256": sha256_file(out),
        "metadata": meta_full,
    }


def read_policy_npz(path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(bytes(z["metadata"].astype(np.uint8).tolist()).decode("utf-8"))
        state = {k: np.asarray(z[k], dtype=np.float32) for k in z.files if k != "metadata"}
    if meta.get("format") != POLICY_NPZ_FORMAT:
        raise ValueError(f"{path}: unexpected policy npz format {meta.get('format')!r}")
    return state, meta


def category_counts(category_mask: np.ndarray) -> dict[str, int]:
    masks = np.asarray(category_mask, dtype=np.uint16)
    return {name: int(np.count_nonzero(masks & CATEGORY_BITS[name])) for name in CATEGORY_NAMES}


def compute_sample_weights(
    category_mask: np.ndarray,
    phase: np.ndarray,
    oversample: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Deterministic per-state weight: max category oversample factor; 0 for inactive phases."""
    masks = np.asarray(category_mask, dtype=np.uint16)
    overs = dict(DEFAULT_OVERSAMPLE if oversample is None else oversample)
    weights = np.ones(masks.shape[0], dtype=np.float32)
    for name in CATEGORY_NAMES:
        factor = float(overs.get(name, 1.0))
        if factor <= 0.0 or not np.isfinite(factor):
            continue
        hit = (masks & CATEGORY_BITS[name]) != 0
        weights = np.where(hit, np.maximum(weights, np.float32(factor)), weights)
    weights = np.where(np.asarray(phase) == PHASE_ACTIVE, weights, np.float32(0.0))
    return weights.astype(np.float32)


def iter_shard_paths(dataset_dir: str | os.PathLike[str], kind: str) -> list[Path]:
    """Return manifest-listed shard paths for ``kind`` in ``rld1``/``idg1``/``psl1``."""
    root = Path(dataset_dir)
    manifest = read_json(root / "manifest.json")
    key = {"rld1": "shards", "idg1": "shards", "psl1": "shards"}[kind]
    entries = manifest.get(key, [])
    paths: list[Path] = []
    for entry in entries:
        rel = entry["file"] if isinstance(entry, dict) else str(entry)
        paths.append(root / rel)
    return paths


__all__ = [
    "ACTION_TABLE",
    "BALL_FLOATS",
    "CAR_FLOATS",
    "CATEGORY_ALL_BITS",
    "CATEGORY_BITS",
    "CATEGORY_NAMES",
    "DEFAULT_OVERSAMPLE",
    "IDG1_MAGIC",
    "MODE_TO_CARS",
    "NUM_ACTIONS",
    "OBS_HEADER_DIM",
    "PHASE5B_FORMAT_VERSION",
    "PHASE_ACTIVE",
    "PHASE_GOAL",
    "PHASE_KICKOFF",
    "PHASE_NAMES",
    "PHASE_PAUSED",
    "PLAYER_OBS_DIM",
    "POLICY_NPZ_FORMAT",
    "POLICY_NPZ_VERSION",
    "PSL1_MAGIC",
    "RESAMPLE_DT",
    "RESAMPLE_HZ",
    "RLD1_MAGIC",
    "THRESHOLDS",
    "TICK_SKIP",
    "action_table_flags",
    "build_action_table",
    "category_counts",
    "compute_sample_weights",
    "floats_per_state",
    "iter_shard_paths",
    "load_idg1",
    "load_psl1",
    "load_rld1",
    "mode_to_cars",
    "obs_dim_for_cars",
    "obs_dim_for_mode",
    "peek_container_meta",
    "read_container",
    "read_json",
    "read_policy_npz",
    "sha256_bytes",
    "sha256_file",
    "write_container",
    "write_idg1",
    "write_json_atomic",
    "write_policy_npz",
    "write_psl1",
    "write_rld1",
]
