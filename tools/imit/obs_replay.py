"""Python port of GigaLearn-CUDA ``DefaultObs`` for replay states (Phase 5B W3).

Frozen replay -> observation contract (D3)
------------------------------------------
RLD1 state row layout (``floats_per_state = 9 + 14 * C``, float32)::

    [0:3]   ball position (x, y, z)
    [3:6]   ball linear velocity (x, y, z)
    [6:9]   ball angular velocity (x, y, z)
    for each car c in 0..C-1 at base = 9 + 14*c:
        [base+0:base+3]   car position (x, y, z)
        [base+3:base+6]   car linear velocity (x, y, z)
        [base+6:base+10]  car orientation quaternion (w, x, y, z)
        [base+10:base+13] car angular velocity (x, y, z)
        [base+13]         boost (0..100)

Canonical car order: Blue (team 0) first, then Orange (team 1)::

    C = 1 (1v0): [0]                    C = 2 (1v1): [0, 1]
    C = 4 (2v2): [0, 0, 1, 1]           C = 6 (3v3): [0, 0, 0, 1, 1, 1]
    team(c) = 0 if c < (C + 1) // 2 else 1

Observation layout (``obs_dim = 51 + 19 * C``) matches ``src/obs_builder.cu``
(and the RLBot-CUDA bridge port)::

    [0:3]   ball position   (x, y mirrored by s_xy; /4096, /5120, /2044)
    [3:6]   ball velocity   (x, y mirrored; /2300)
    [6:9]   ball ang. vel.  (x, y mirrored; /5.5 = CAR_MAX_ANG_VEL)
    [9:17]  previous action (raw 8 floats from ACTION_TABLE, NOT mirrored)
    [17:51] 34 boost pad slots (0/1; Blue absolute order, Orange reversed)
    [51:70] ego player block
    [70:]   allies first, then opponents (each 19 floats)

Per-player block::

    [0:3] position, [3:6] forward, [6:9] up (quaternion-derived, x/y mirrored),
    [9:12] linear velocity, [12:15] angular velocity, [15] boost/100,
    [16] is_on_ground, [17] has_flip_or_jump, [18] is_demoed.

Fields absent from replays use these FROZEN deterministic defaults:

* ``is_on_ground = (car_z <= GROUND_Z_THRESHOLD=35.0)``
* ``air_time_since_jump`` = seconds since the last grounded state within the
  same episode (``time_s`` differences when available, otherwise
  ``RESAMPLE_DT = 1/15 s``), starting at 0.0 at episode start, capped at
  ``AIR_TIME_CAP_S = 2.0``;
* ``has_flipped = False``, ``has_double_jumped = False``, ``is_demoed = False``;
* ``has_flip_or_jump = is_on_ground or (not has_flipped and not
  has_double_jumped and air_time_since_jump < 1.25)`` (``common.cuh`` rule);
* boost pads default to all-inactive (34 zeros);
* ``prev_action`` defaults to zeros at episode start, for invalid/missing
  previous PSL1 rows, and when no ``prev_action_idx`` is supplied. When
  supplied, the observation at state ``t`` uses the action index assigned to
  state ``t - 1`` of the same agent within the same episode (teacher forcing);
  out-of-range or invalid labels also yield zeros.

All generated observations are float32 and checked finite.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from . import contracts
except ImportError:  # pragma: no cover - script execution fallback
    import contracts  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# Constants (mirrors include/gigalearn_cuda/common.cuh + obs_builder.cuh)
# ---------------------------------------------------------------------------
SIDE_WALL_X = 4096.0
BACK_WALL_Y = 5120.0
CEILING_Z = 2044.0
CAR_MAX_SPEED = 2300.0
CAR_MAX_ANG_VEL = 5.5
BOOST_MAX = 100.0
MAX_BOOST_PADS = 34
DOUBLEJUMP_MAX_DELAY = 1.25

POS_COEF_X = 1.0 / SIDE_WALL_X
POS_COEF_Y = 1.0 / BACK_WALL_Y
POS_COEF_Z = 1.0 / CEILING_Z
VEL_COEF = 1.0 / CAR_MAX_SPEED
ANG_VEL_COEF = 1.0 / CAR_MAX_ANG_VEL
BOOST_COEF = 1.0 / BOOST_MAX

OBS_HEADER_DIM = contracts.OBS_HEADER_DIM  # 51
PLAYER_OBS_DIM = contracts.PLAYER_OBS_DIM  # 19
ACTION_ELEM_COUNT = contracts.ACTION_ELEM_COUNT  # 8
NUM_ACTIONS = contracts.NUM_ACTIONS  # 90

#: Default replay ground proxy: a car with z <= 35 uu is considered grounded
#: (resting car centre height is ~17 uu, hitbox half-height ~17 uu).
GROUND_Z_THRESHOLD = 35.0
#: Cap for air_time_since_jump (well above the 1.25 s double-jump window).
AIR_TIME_CAP_S = 2.0

#: Canonical team for each car slot (Blue 0 first, Orange 1 second).
TEAM_TO_SXY = (1.0, -1.0)


def canonical_teams(cars_per_env: int) -> np.ndarray:
    """Return ``(C,)`` uint8 team ids in canonical blue-then-orange order."""
    cars = int(cars_per_env)
    if cars < 1:
        raise ValueError(f"cars_per_env must be >= 1, got {cars_per_env}")
    blue = (cars + 1) // 2
    return np.array([0] * blue + [1] * (cars - blue), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Small state dataclasses for the single-agent helper (mirror RLBot obs.py)
# ---------------------------------------------------------------------------
@dataclass
class BallState:
    """Minimal ball physics needed by GigaLearn ``DefaultObs``."""

    pos: tuple[float, float, float]
    vel: tuple[float, float, float]
    ang_vel: tuple[float, float, float]


@dataclass
class PlayerState:
    """Minimal car physics/flags needed by GigaLearn ``DefaultObs``."""

    team: int  # 0 = Blue, 1 = Orange
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]  # RocketSim (w, x, y, z)
    vel: tuple[float, float, float]
    ang_vel: tuple[float, float, float]
    boost: float
    is_on_ground: bool = True
    has_flipped: bool = False
    has_double_jumped: bool = False
    air_time_since_jump: float = 0.0
    is_demoed: bool = False
    is_turtled: bool = False  # no direct replay representation


def quat_to_forward_up(quat: Sequence[float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """RocketSim quaternion (w,x,y,z) -> ``(forward, up)`` world vectors."""
    if len(quat) != 4:
        raise ValueError(f"quaternion must have 4 components (w,x,y,z), got {len(quat)}")
    w, x, y, z = (float(v) for v in quat)
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    fwd = (1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy))
    up = (2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy))
    return fwd, up


def has_flip_or_jump(
    is_on_ground: bool | np.ndarray,
    has_flipped: bool | np.ndarray,
    has_double_jumped: bool | np.ndarray,
    air_time_since_jump: float | np.ndarray,
) -> bool | np.ndarray:
    """Exact ``common.cuh::has_flip_or_jump`` rule."""
    return np.logical_or(
        np.asarray(is_on_ground, dtype=bool),
        np.logical_and(
            np.logical_and(
                np.logical_not(np.asarray(has_flipped, dtype=bool)),
                np.logical_not(np.asarray(has_double_jumped, dtype=bool)),
            ),
            np.asarray(air_time_since_jump, dtype=np.float32) < np.float32(DOUBLEJUMP_MAX_DELAY),
        ),
    )


# ---------------------------------------------------------------------------
# Replay-state parsing / flag derivation
# ---------------------------------------------------------------------------
def _split_state_shape(n_floats: int) -> int:
    if n_floats < contracts.BALL_FLOATS + contracts.CAR_FLOATS:
        raise ValueError(
            f"state row has {n_floats} floats, expected 9 + 14*C (C >= 1)"
        )
    rem = n_floats - contracts.BALL_FLOATS
    if rem % contracts.CAR_FLOATS != 0:
        raise ValueError(
            f"state row has {n_floats} floats, expected 9 + 14*C, got remainder {rem}"
        )
    cars = rem // contracts.CAR_FLOATS
    if not (1 <= cars <= 8):
        raise ValueError(f"cars_per_env derived from state width must be in [1, 8], got {cars}")
    return cars


def _validate_episode_offsets(episode_offsets: Any, n_states: int) -> np.ndarray:
    offsets = np.asarray(episode_offsets, dtype=np.int64)
    if offsets.ndim != 1 or offsets.size < 1:
        raise ValueError(f"episode_offsets must be a 1-D array with >= 1 entry, got {offsets.shape}")
    if int(offsets[0]) != 0:
        raise ValueError(f"episode_offsets[0] must be 0, got {int(offsets[0])}")
    if int(offsets[-1]) != n_states:
        raise ValueError(
            f"episode_offsets[-1]={int(offsets[-1])} does not match number of states {n_states}"
        )
    if np.any(np.diff(offsets) < 0):
        raise ValueError("episode_offsets must be non-decreasing")
    return offsets


def _episode_dt(
    time_s: np.ndarray | None,
    start: int,
    end: int,
) -> np.ndarray:
    """Per-state dt inside one episode: dt[0] = 0, then time_s diffs or 1/15."""
    length = end - start
    dt = np.full(length, float(contracts.RESAMPLE_DT), dtype=np.float64)
    if length == 0:
        return dt
    dt[0] = 0.0
    if time_s is not None and length > 1:
        segment = np.asarray(time_s[start:end], dtype=np.float64)
        diffs = np.diff(segment)
        good = np.isfinite(diffs) & (diffs >= 0.0)
        dt[1:] = np.where(good, diffs, float(contracts.RESAMPLE_DT))
    return dt


def _derive_flags_from_z(
    car_z: np.ndarray,
    offsets: np.ndarray,
    time_s: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    z = np.asarray(car_z, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError(f"car_z must be (M, C), got shape {z.shape}")
    m, cars = z.shape
    if not np.all(np.isfinite(z)):
        raise ValueError("car z contains non-finite values")

    is_on_ground = z <= np.float32(GROUND_Z_THRESHOLD)
    air = np.zeros((m, cars), dtype=np.float32)

    for ep in range(offsets.shape[0] - 1):
        start = int(offsets[ep])
        end = int(offsets[ep + 1])
        length = end - start
        if length <= 0:
            continue
        dt = _episode_dt(time_s, start, end)
        elapsed_clock = np.cumsum(dt)
        grounded = is_on_ground[start:end]
        positions = np.arange(length, dtype=np.int64)
        block = np.zeros((length, cars), dtype=np.float32)
        for c in range(cars):
            grounded_c = grounded[:, c]
            if bool(np.all(grounded_c)):
                block[:, c] = 0.0
                continue
            last_grounded = np.maximum.accumulate(np.where(grounded_c, positions, -1))
            since = np.where(
                last_grounded >= 0,
                elapsed_clock - elapsed_clock[np.maximum(last_grounded, 0)],
                elapsed_clock,
            )
            since = np.minimum(since, float(AIR_TIME_CAP_S))
            since = np.where(grounded_c, 0.0, since)
            block[:, c] = since.astype(np.float32)
        air[start:end] = block

    has_flipped = np.zeros((m, cars), dtype=bool)
    has_double_jumped = np.zeros((m, cars), dtype=bool)
    is_demoed = np.zeros((m, cars), dtype=bool)
    flip_or_jump = has_flip_or_jump(is_on_ground, has_flipped, has_double_jumped, air)
    return {
        "is_on_ground": is_on_ground,
        "air_time_since_jump": air,
        "has_flipped": has_flipped,
        "has_double_jumped": has_double_jumped,
        "is_demoed": is_demoed,
        "has_flip_or_jump": flip_or_jump,
    }


def derive_car_flags(
    states: np.ndarray,
    episode_offsets: np.ndarray,
    time_s: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Derive deterministic replay car flags ``(M, C)`` per frozen contract D3.

    See module docstring for the exact rules. Returns bool/float32 arrays keyed
    ``is_on_ground``, ``air_time_since_jump``, ``has_flipped``,
    ``has_double_jumped``, ``is_demoed`` and ``has_flip_or_jump``.
    """
    arr = np.asarray(states, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"states must be 2-D (M, F), got shape {arr.shape}")
    m, f = arr.shape
    cars = _split_state_shape(f)
    offsets = _validate_episode_offsets(episode_offsets, m)
    if not np.all(np.isfinite(arr)):
        raise ValueError("states contain non-finite values")
    if time_s is not None:
        ts = np.asarray(time_s, dtype=np.float64)
        if ts.shape != (m,):
            raise ValueError(f"time_s must have shape ({m},), got {ts.shape}")
    car_z = arr[:, contracts.BALL_FLOATS :].reshape(m, cars, contracts.CAR_FLOATS)[:, :, 2]
    return _derive_flags_from_z(car_z, offsets, time_s)


# ---------------------------------------------------------------------------
# Single-agent reference implementation (mirrors RLBot obs.py / obs_builder.cu)
# ---------------------------------------------------------------------------
def _write_player_obs(car: PlayerState | None, s_xy: float) -> np.ndarray:
    out = np.zeros(PLAYER_OBS_DIM, dtype=np.float32)
    if car is None:
        return out

    px = float(car.pos[0]) * s_xy * POS_COEF_X
    py = float(car.pos[1]) * s_xy * POS_COEF_Y
    pz = float(car.pos[2]) * POS_COEF_Z

    fwd, up = quat_to_forward_up(car.quat)
    fwd_x = fwd[0] * s_xy
    fwd_y = fwd[1] * s_xy
    fwd_z = fwd[2]
    up_x = up[0] * s_xy
    up_y = up[1] * s_xy
    up_z = up[2]

    vx = float(car.vel[0]) * s_xy * VEL_COEF
    vy = float(car.vel[1]) * s_xy * VEL_COEF
    vz = float(car.vel[2]) * VEL_COEF

    wx = float(car.ang_vel[0]) * s_xy * ANG_VEL_COEF
    wy = float(car.ang_vel[1]) * s_xy * ANG_VEL_COEF
    wz = float(car.ang_vel[2]) * ANG_VEL_COEF

    boost_norm = float(car.boost) * BOOST_COEF
    flip_or_jump = bool(
        has_flip_or_jump(
            car.is_on_ground,
            car.has_flipped,
            car.has_double_jumped,
            float(car.air_time_since_jump),
        )
    )

    out[0] = px
    out[1] = py
    out[2] = pz
    out[3] = fwd_x
    out[4] = fwd_y
    out[5] = fwd_z
    out[6] = up_x
    out[7] = up_y
    out[8] = up_z
    out[9] = vx
    out[10] = vy
    out[11] = vz
    out[12] = wx
    out[13] = wy
    out[14] = wz
    out[15] = boost_norm
    out[16] = 1.0 if car.is_on_ground else 0.0
    out[17] = 1.0 if flip_or_jump else 0.0
    out[18] = 1.0 if car.is_demoed else 0.0
    return out


def _coerce_ball(state: Any) -> BallState:
    if isinstance(state, BallState):
        return state
    if hasattr(state, "pos") and hasattr(state, "vel") and hasattr(state, "ang_vel"):
        return BallState(
            pos=tuple(float(v) for v in state.pos),  # type: ignore[arg-type]
            vel=tuple(float(v) for v in state.vel),  # type: ignore[arg-type]
            ang_vel=tuple(float(v) for v in state.ang_vel),  # type: ignore[arg-type]
        )
    arr = np.asarray(state, dtype=np.float32).reshape(-1)
    if arr.size != contracts.BALL_FLOATS:
        raise ValueError(
            f"state must be a BallState or {contracts.BALL_FLOATS}-float ball row, got {arr.size}"
        )
    return BallState(
        pos=(float(arr[0]), float(arr[1]), float(arr[2])),
        vel=(float(arr[3]), float(arr[4]), float(arr[5])),
        ang_vel=(float(arr[6]), float(arr[7]), float(arr[8])),
    )


def build_agent_obs(
    state: Any,
    cars: Sequence[PlayerState],
    ego_index: int,
    prev_action: Sequence[float] | None = None,
    pads_active: Sequence[bool] | None = None,
    *,
    cars_per_env: int | None = None,
) -> np.ndarray:
    """Build ``DefaultObs`` for one ego car (single-state exact reference).

    Mirrors ``RLBot-CUDA/src/rlbot_cuda_bridge/obs.py::build_obs`` and
    ``src/obs_builder.cu``. ``state`` is a :class:`BallState` or a 9-float ball
    row ``[pos(3), vel(3), ang_vel(3)]``. ``cars`` is a sequence of
    :class:`PlayerState`. ``pads_active`` is 34 booleans in absolute RLGym
    order (``None`` -> all zeros / inactive). When ``cars_per_env`` is given,
    missing ally/opponent slots are zero-padded and extras truncated using the
    same slot counts as the C++ builder.
    """
    ball = _coerce_ball(state)
    if not cars:
        raise ValueError("cars must contain at least the ego car")
    if ego_index < 0 or ego_index >= len(cars):
        raise ValueError(f"ego_index {ego_index} out of range for {len(cars)} cars")
    if cars_per_env is not None and int(cars_per_env) < 1:
        raise ValueError(f"cars_per_env must be >= 1, got {cars_per_env}")
    ego = cars[ego_index]
    if not isinstance(ego, PlayerState):
        raise TypeError("cars entries must be PlayerState instances")
    team = int(ego.team)
    if team not in (0, 1):
        raise ValueError(f"team must be 0 (Blue) or 1 (Orange), got {team}")
    inv = team == 1
    s_xy = -1.0 if inv else 1.0

    n_cars = int(cars_per_env) if cars_per_env is not None else len(cars)
    obs = np.zeros(OBS_HEADER_DIM + PLAYER_OBS_DIM * n_cars, dtype=np.float32)

    bp, bv, ba = ball.pos, ball.vel, ball.ang_vel
    obs[0] = float(bp[0]) * s_xy * POS_COEF_X
    obs[1] = float(bp[1]) * s_xy * POS_COEF_Y
    obs[2] = float(bp[2]) * POS_COEF_Z
    obs[3] = float(bv[0]) * s_xy * VEL_COEF
    obs[4] = float(bv[1]) * s_xy * VEL_COEF
    obs[5] = float(bv[2]) * VEL_COEF
    obs[6] = float(ba[0]) * s_xy * ANG_VEL_COEF
    obs[7] = float(ba[1]) * s_xy * ANG_VEL_COEF
    obs[8] = float(ba[2]) * ANG_VEL_COEF

    if prev_action is not None:
        pa = np.asarray(prev_action, dtype=np.float32).reshape(-1)
        if pa.size != ACTION_ELEM_COUNT:
            raise ValueError(
                f"prev_action must have {ACTION_ELEM_COUNT} elements, got {pa.size}"
            )
        obs[9:17] = pa

    pads = np.zeros(MAX_BOOST_PADS, dtype=bool)
    if pads_active is not None:
        pa_in = np.asarray(pads_active, dtype=bool).reshape(-1)
        if pa_in.size != MAX_BOOST_PADS:
            raise ValueError(
                f"pads_active must have {MAX_BOOST_PADS} elements, got {pa_in.size}"
            )
        pads = pa_in
    pad_slots = pads[::-1] if inv else pads
    obs[17:51] = pad_slots.astype(np.float32)

    obs[OBS_HEADER_DIM : OBS_HEADER_DIM + PLAYER_OBS_DIM] = _write_player_obs(ego, s_xy)

    allies = [
        c for i, c in enumerate(cars) if i != ego_index and int(c.team) == team
    ]
    opponents = [
        c for i, c in enumerate(cars) if i != ego_index and int(c.team) != team
    ]
    if cars_per_env is None:
        emit_allies: list[PlayerState | None] = list(allies)
        emit_opponents: list[PlayerState | None] = list(opponents)
        total_others = len(allies) + len(opponents)
    else:
        # ObsConfig in obs_builder.cuh is DefaultObs (no fixed padding slots);
        # mirror RLBot's DefaultObsPadded-style capacity slots.
        ally_slots = (n_cars - 1) // 2
        opp_slots = n_cars // 2
        emit_allies = list(allies[:ally_slots]) + [None] * max(0, ally_slots - len(allies))
        emit_opponents = list(opponents[:opp_slots]) + [None] * max(
            0, opp_slots - len(opponents)
        )
        total_others = ally_slots + opp_slots

    offset = OBS_HEADER_DIM + PLAYER_OBS_DIM
    for other in list(emit_allies) + list(emit_opponents):
        obs[offset : offset + PLAYER_OBS_DIM] = _write_player_obs(other, s_xy)
        offset += PLAYER_OBS_DIM

    expected_len = OBS_HEADER_DIM + PLAYER_OBS_DIM * (1 + total_others)
    if obs.size != expected_len or offset != expected_len:
        raise AssertionError(
            f"internal obs length mismatch: built {obs.size}, expected {expected_len}"
        )
    if not np.all(np.isfinite(obs)):
        raise ValueError("non-finite values produced while building observation")
    return obs


def state_row_to_objects(
    state: np.ndarray,
    cars_per_env: int,
    flags: Mapping[str, np.ndarray] | None = None,
    state_index: int = 0,
) -> tuple[BallState, list[PlayerState]]:
    """Convert one RLD1 state row into :class:`BallState` + :class:`PlayerState`.

    ``flags`` optionally supplies per-state derived flag arrays (e.g. from
    :func:`derive_car_flags`, indexed with ``state_index``). Without ``flags``
    the simple defaults ``is_on_ground = z <= 35``, ``air_time = 0`` apply.
    """
    cars = int(cars_per_env)
    row = np.asarray(state, dtype=np.float32).reshape(-1)
    expected = contracts.BALL_FLOATS + contracts.CAR_FLOATS * cars
    if row.size != expected:
        raise ValueError(f"state row has {row.size} floats, expected {expected} for C={cars}")
    ball = BallState(
        pos=(float(row[0]), float(row[1]), float(row[2])),
        vel=(float(row[3]), float(row[4]), float(row[5])),
        ang_vel=(float(row[6]), float(row[7]), float(row[8])),
    )
    teams = canonical_teams(cars)
    out: list[PlayerState] = []
    for c in range(cars):
        base = contracts.BALL_FLOATS + c * contracts.CAR_FLOATS
        pos = (float(row[base]), float(row[base + 1]), float(row[base + 2]))
        vel = (float(row[base + 3]), float(row[base + 4]), float(row[base + 5]))
        quat = (
            float(row[base + 6]),
            float(row[base + 7]),
            float(row[base + 8]),
            float(row[base + 9]),
        )
        ang_vel = (float(row[base + 10]), float(row[base + 11]), float(row[base + 12]))
        boost = float(row[base + 13])
        if flags is None:
            on_ground = bool(pos[2] <= GROUND_Z_THRESHOLD)
            air_t = 0.0
            has_flipped = False
            has_double_jumped = False
            demoed = False
            flip = bool(has_flip_or_jump(on_ground, has_flipped, has_double_jumped, air_t))
        else:
            on_ground = bool(flags["is_on_ground"][state_index, c])
            air_t = float(flags["air_time_since_jump"][state_index, c])
            has_flipped = bool(flags["has_flipped"][state_index, c])
            has_double_jumped = bool(flags["has_double_jumped"][state_index, c])
            demoed = bool(flags["is_demoed"][state_index, c])
            flip = bool(
                flags["has_flip_or_jump"][state_index, c]
                if "has_flip_or_jump" in flags
                else has_flip_or_jump(on_ground, has_flipped, has_double_jumped, air_t)
            )
        out.append(
            PlayerState(
                team=int(teams[c]),
                pos=pos,
                quat=quat,
                vel=vel,
                ang_vel=ang_vel,
                boost=boost,
                is_on_ground=on_ground,
                has_flipped=has_flipped,
                has_double_jumped=has_double_jumped,
                air_time_since_jump=air_t,
                is_demoed=demoed,
            )
        )
    return ball, out


# ---------------------------------------------------------------------------
# Vectorized replay observation builder
# ---------------------------------------------------------------------------
def build_replay_obs(
    states: np.ndarray,
    episode_offsets: np.ndarray,
    agents: Sequence[int] | None = None,
    prev_action_idx: np.ndarray | None = None,
    pads_active: np.ndarray | None = None,
    *,
    time_s: np.ndarray | None = None,
    prev_action_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Build ``DefaultObs`` rows for all ``(state, agent)`` pairs of a split.

    Parameters
    ----------
    states:
        ``(M, 9 + 14*C)`` float32 RLD1 state table (canonical Blue-then-Orange
        car order).
    episode_offsets:
        ``(E+1,)`` int64 offsets into ``states``; derived flags and previous
        actions reset at each episode boundary.
    agents:
        Optional subset/order of car slot indices to emit. Defaults to all
        ``0..C-1``. Output rows are state-major: ``row = state*len(agents) + j``.
    prev_action_idx:
        Optional per-(state, agent) action index labels (e.g. PSL1 ``top1``),
        shape ``(M, C)`` or flattened ``(M*C,)`` state-major. The observation at
        state ``t`` receives ``ACTION_TABLE[prev_action_idx[t-1, c]]`` for the
        same agent within the same episode (teacher forcing). Out-of-range or
        invalid previous rows produce zeros.
    pads_active:
        Optional booleans in absolute RLGym order: shape ``(34,)`` (shared by
        all states) or ``(M, 34)``. Orange observations store the reversed
        order. ``None`` -> all pads inactive (zeros).
    time_s:
        Optional ``(M,)`` state timestamps (seconds) for ``air_time_since_jump``;
        falls back to ``RESAMPLE_DT = 1/15 s`` when omitted/non-finite.
    prev_action_valid:
        Optional per-(state, agent) validity mask (``(M, C)`` or ``(M*C,)``,
        nonzero = valid) for ``prev_action_idx`` (e.g. PSL1 ``valid``).

    Returns
    -------
    np.ndarray
        ``float32`` array of shape ``(M * len(agents), 51 + 19*C)``.
    """
    arr = np.asarray(states, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"states must be 2-D (M, F), got shape {arr.shape}")
    m, f = arr.shape
    cars = _split_state_shape(f)
    obs_dim = OBS_HEADER_DIM + PLAYER_OBS_DIM * cars
    offsets = _validate_episode_offsets(episode_offsets, m)
    if not np.all(np.isfinite(arr)):
        raise ValueError("states contain non-finite values")

    if agents is None:
        selected = list(range(cars))
    else:
        selected = [int(a) for a in agents]
        for a in selected:
            if a < 0 or a >= cars:
                raise ValueError(f"agent index {a} out of range for cars_per_env={cars}")

    if m == 0:
        return np.zeros((0, obs_dim), dtype=np.float32)

    if time_s is not None:
        ts = np.asarray(time_s, dtype=np.float64)
        if ts.shape != (m,):
            raise ValueError(f"time_s must have shape ({m},), got {ts.shape}")
    else:
        ts = None

    teams = canonical_teams(cars)
    ball = arr[:, : contracts.BALL_FLOATS]
    ball_pos = ball[:, 0:3]
    ball_vel = ball[:, 3:6]
    ball_ang = ball[:, 6:9]

    car_tab = arr[:, contracts.BALL_FLOATS :].reshape(m, cars, contracts.CAR_FLOATS)
    car_pos = car_tab[:, :, 0:3]
    car_vel = car_tab[:, :, 3:6]
    car_quat = car_tab[:, :, 6:10]
    car_ang = car_tab[:, :, 10:13]
    car_boost = car_tab[:, :, 13]

    flags = _derive_flags_from_z(car_pos[:, :, 2], offsets, ts)

    # Previous action per (state, agent) from the previous state in-episode.
    prev_actions = np.zeros((m, cars, ACTION_ELEM_COUNT), dtype=np.float32)
    if prev_action_idx is not None:
        pa = np.asarray(prev_action_idx)
        if not np.issubdtype(pa.dtype, np.integer):
            raise ValueError(f"prev_action_idx must be integer, got dtype {pa.dtype}")
        if pa.shape == (m * cars,):
            pa2 = pa.reshape(m, cars).astype(np.int64, copy=False)
        elif pa.shape == (m, cars):
            pa2 = pa.astype(np.int64, copy=False)
        else:
            raise ValueError(
                f"prev_action_idx must have shape ({m},{cars}) or ({m * cars},), got {pa.shape}"
            )
        valid = np.ones((m, cars), dtype=bool)
        if prev_action_valid is not None:
            pv = np.asarray(prev_action_valid)
            if pv.shape == (m * cars,):
                pv2 = pv.reshape(m, cars).astype(bool, copy=False)
            elif pv.shape == (m, cars):
                pv2 = pv.astype(bool, copy=False)
            else:
                raise ValueError(
                    f"prev_action_valid must have shape ({m},{cars}) or ({m * cars},), "
                    f"got {pv.shape}"
                )
            valid &= pv2
        idx_ok = (pa2 >= 0) & (pa2 < NUM_ACTIONS)
        episode_start = np.zeros(m, dtype=bool)
        starts = offsets[:-1]
        starts = starts[(starts >= 0) & (starts < m)]
        episode_start[starts] = True
        shifted_ok = np.zeros((m, cars), dtype=bool)
        shifted_idx = np.zeros((m, cars), dtype=np.int64)
        if m > 1:
            shifted_idx[1:] = pa2[:-1]
            shifted_ok[1:] = valid[:-1] & idx_ok[:-1]
            shifted_ok &= ~episode_start[:, None]
        if np.any(shifted_ok):
            prev_actions[shifted_ok] = contracts.ACTION_TABLE[shifted_idx[shifted_ok]]

    pads = None
    if pads_active is not None:
        p = np.asarray(pads_active, dtype=bool)
        if p.shape == (MAX_BOOST_PADS,):
            pads = np.broadcast_to(p[None, :], (m, MAX_BOOST_PADS))
        elif p.shape == (m, MAX_BOOST_PADS):
            pads = p
        else:
            raise ValueError(
                f"pads_active must have shape ({MAX_BOOST_PADS},) or ({m},{MAX_BOOST_PADS}), "
                f"got {p.shape}"
            )

    # Precompute per-car orientation basis (without mirroring).
    q = car_quat
    qw, qx, qy, qz = q[:, :, 0], q[:, :, 1], q[:, :, 2], q[:, :, 3]
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz
    fwd = np.empty((m, cars, 3), dtype=np.float32)
    fwd[:, :, 0] = 1.0 - 2.0 * (yy + zz)
    fwd[:, :, 1] = 2.0 * (xy + wz)
    fwd[:, :, 2] = 2.0 * (xz - wy)
    up = np.empty((m, cars, 3), dtype=np.float32)
    up[:, :, 0] = 2.0 * (xz + wy)
    up[:, :, 1] = 2.0 * (yz - wx)
    up[:, :, 2] = 1.0 - 2.0 * (xx + yy)

    obs = np.zeros((m, cars, obs_dim), dtype=np.float32)

    def fill_player_block(out: np.ndarray, offset: int, car_idx: int, s_xy: float) -> None:
        pos = car_pos[:, car_idx, :]
        out[:, offset + 0] = pos[:, 0] * s_xy * POS_COEF_X
        out[:, offset + 1] = pos[:, 1] * s_xy * POS_COEF_Y
        out[:, offset + 2] = pos[:, 2] * POS_COEF_Z
        f = fwd[:, car_idx, :]
        u = up[:, car_idx, :]
        out[:, offset + 3] = f[:, 0] * s_xy
        out[:, offset + 4] = f[:, 1] * s_xy
        out[:, offset + 5] = f[:, 2]
        out[:, offset + 6] = u[:, 0] * s_xy
        out[:, offset + 7] = u[:, 1] * s_xy
        out[:, offset + 8] = u[:, 2]
        v = car_vel[:, car_idx, :]
        out[:, offset + 9] = v[:, 0] * s_xy * VEL_COEF
        out[:, offset + 10] = v[:, 1] * s_xy * VEL_COEF
        out[:, offset + 11] = v[:, 2] * VEL_COEF
        a = car_ang[:, car_idx, :]
        out[:, offset + 12] = a[:, 0] * s_xy * ANG_VEL_COEF
        out[:, offset + 13] = a[:, 1] * s_xy * ANG_VEL_COEF
        out[:, offset + 14] = a[:, 2] * ANG_VEL_COEF
        out[:, offset + 15] = car_boost[:, car_idx] * BOOST_COEF
        out[:, offset + 16] = flags["is_on_ground"][:, car_idx].astype(np.float32)
        out[:, offset + 17] = flags["has_flip_or_jump"][:, car_idx].astype(np.float32)
        out[:, offset + 18] = flags["is_demoed"][:, car_idx].astype(np.float32)

    for ego_idx in range(cars):
        team = int(teams[ego_idx])
        s_xy = TEAM_TO_SXY[team]
        inv = team == 1
        out = obs[:, ego_idx, :]

        out[:, 0] = ball_pos[:, 0] * s_xy * POS_COEF_X
        out[:, 1] = ball_pos[:, 1] * s_xy * POS_COEF_Y
        out[:, 2] = ball_pos[:, 2] * POS_COEF_Z
        out[:, 3] = ball_vel[:, 0] * s_xy * VEL_COEF
        out[:, 4] = ball_vel[:, 1] * s_xy * VEL_COEF
        out[:, 5] = ball_vel[:, 2] * VEL_COEF
        out[:, 6] = ball_ang[:, 0] * s_xy * ANG_VEL_COEF
        out[:, 7] = ball_ang[:, 1] * s_xy * ANG_VEL_COEF
        out[:, 8] = ball_ang[:, 2] * ANG_VEL_COEF

        out[:, 9:17] = prev_actions[:, ego_idx, :]

        if pads is not None:
            out[:, 17:51] = (pads[:, ::-1] if inv else pads).astype(np.float32)

        fill_player_block(out, OBS_HEADER_DIM, ego_idx, s_xy)

        allies = [d for d in range(cars) if d != ego_idx and int(teams[d]) == team]
        opponents = [d for d in range(cars) if d != ego_idx and int(teams[d]) != team]
        off = OBS_HEADER_DIM + PLAYER_OBS_DIM
        for other in allies + opponents:
            fill_player_block(out, off, other, s_xy)
            off += PLAYER_OBS_DIM
        if off != obs_dim:
            raise AssertionError(f"internal obs layout error: wrote {off}, expected {obs_dim}")

    obs_flat = obs.reshape(m * cars, obs_dim)
    if selected != list(range(cars)):
        obs_sel = obs[:, selected, :].reshape(m * len(selected), obs_dim)
    else:
        obs_sel = obs_flat
    if not np.all(np.isfinite(obs_sel)):
        raise ValueError("non-finite values produced while building replay observations")
    return np.ascontiguousarray(obs_sel, dtype=np.float32)


__all__ = [
    "ACTION_ELEM_COUNT",
    "AIR_TIME_CAP_S",
    "ANG_VEL_COEF",
    "BACK_WALL_Y",
    "BOOST_COEF",
    "BOOST_MAX",
    "CAR_MAX_ANG_VEL",
    "CAR_MAX_SPEED",
    "CEILING_Z",
    "DOUBLEJUMP_MAX_DELAY",
    "GROUND_Z_THRESHOLD",
    "MAX_BOOST_PADS",
    "NUM_ACTIONS",
    "OBS_HEADER_DIM",
    "PLAYER_OBS_DIM",
    "POS_COEF_X",
    "POS_COEF_Y",
    "POS_COEF_Z",
    "SIDE_WALL_X",
    "TEAM_TO_SXY",
    "VEL_COEF",
    "BallState",
    "PlayerState",
    "build_agent_obs",
    "build_replay_obs",
    "canonical_teams",
    "derive_car_flags",
    "has_flip_or_jump",
    "quat_to_forward_up",
    "state_row_to_objects",
]
