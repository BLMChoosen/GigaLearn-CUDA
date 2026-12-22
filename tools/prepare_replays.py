#!/usr/bin/env python3
"""Offline replay converter, synthetic state generator, and GLR1 inspector for GigaLearn-CUDA."""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

GLR1_MAGIC = b"GLR1"
GLR1_VERSION = 1
HEADER_STRUCT = struct.Struct("<4s4I5I5II")
HEADER_SIZE = HEADER_STRUCT.size  # 64 bytes

MODE_TO_CARS = {
    "1v0": 1,
    "1v1": 2,
    "2v2": 4,
    "3v3": 6,
}

BUCKET_NAMES = ("ground", "aerial", "wall", "save", "pre_goal")
BUCKET_GROUND = 0
BUCKET_AERIAL = 1
BUCKET_WALL = 2
BUCKET_SAVE = 3
BUCKET_PRE_GOAL = 4
NUM_BUCKETS = 5

# RocketSim arena & physics constants (matching include/gigalearn_cuda/common.cuh)
SIDE_WALL_X = 4096.0
BACK_WALL_Y = 5120.0
CEILING_Z = 2044.0
BALL_RADIUS = 91.25
BALL_REST_Z = 93.15
CAR_REST_Z = 17.0
CAR_MAX_SPEED = 2300.0
BALL_MAX_SPEED = 6000.0
CAR_MAX_ANG_VEL = 5.5
BALL_MAX_ANG_VEL = 6.0
BOOST_MAX = 100.0

BALL_FLOATS = 9
CAR_FLOATS = 14


def verify_header_layout() -> None:
    if HEADER_SIZE != 64:
        raise AssertionError(f"GLR1 header size must be 64 bytes, got {HEADER_SIZE}")


verify_header_layout()


def mode_to_cars(mode: str) -> int:
    key = mode.strip().lower()
    if key not in MODE_TO_CARS:
        valid = ", ".join(MODE_TO_CARS.keys())
        raise ValueError(f"Unsupported mode {mode!r}; expected one of: {valid}")
    return MODE_TO_CARS[key]


def floats_per_state_for_cars(cars_per_env: int) -> int:
    if not (1 <= cars_per_env <= 8):
        raise ValueError(f"cars_per_env must be in [1, 8], got {cars_per_env}")
    return BALL_FLOATS + CAR_FLOATS * cars_per_env


def euler_ypr_to_quat(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Compose q_z(yaw) * q_y(-pitch) * q_x(-roll) as unit (w, x, y, z) matching SPEC.md 3.1."""
    hy = 0.5 * float(yaw)
    hp = -0.5 * float(pitch)
    hr = -0.5 * float(roll)

    cy, sy = np.cos(hy), np.sin(hy)
    cp, sp = np.cos(hp), np.sin(hp)
    cr, sr = np.cos(hr), np.sin(hr)

    # q_z(yaw) = (cy, 0, 0, sy)
    # q_y(-pitch) = (cp, 0, sp, 0)
    # q_x(-roll) = (cr, sr, 0, 0)
    # First q_zy = q_z * q_y
    w1 = cy * cp
    x1 = -sy * sp
    y1 = cy * sp
    z1 = sy * cp

    # Then q = q_zy * q_x
    w = w1 * cr - x1 * sr
    x = w1 * sr + x1 * cr
    y = y1 * cr + z1 * sr
    z = z1 * cr - y1 * sr

    q = np.array([w, x, y, z], dtype=np.float32)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm <= 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return (q / norm).astype(np.float32)


def _clamp_vec3_magnitude(vecs: np.ndarray, max_mag: float) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    scale = np.where(norms > max_mag, max_mag / np.maximum(norms, 1e-12), 1.0)
    return vecs * scale


def normalize_quaternions(states: np.ndarray, cars_per_env: int) -> np.ndarray:
    """Normalize car quaternions (w, x, y, z) in-place on a copy of states, falling back to identity."""
    out = np.array(states, dtype=np.float32, copy=True)
    for c in range(cars_per_env):
        q_start = BALL_FLOATS + c * CAR_FLOATS + 6
        q = out[:, q_start : q_start + 4]
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-6)
        normalized = np.zeros_like(q)
        normalized[valid] = q[valid] / norms[valid]
        normalized[~valid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        out[:, q_start : q_start + 4] = normalized
    return out


def sanitize_states(
    states: np.ndarray,
    cars_per_env: int,
    drop_nonfinite: bool = True,
) -> np.ndarray:
    """Validate finiteness, clamp ball/car physics to arena bounds, and normalize quaternions."""
    expected_cols = floats_per_state_for_cars(cars_per_env)
    arr = np.asarray(states, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != expected_cols:
        raise ValueError(
            f"Expected states shape (N, {expected_cols}) for {cars_per_env} cars, got {arr.shape}"
        )

    finite_mask = np.all(np.isfinite(arr), axis=1)
    if not np.all(finite_mask):
        bad_count = int(np.sum(~finite_mask))
        if not drop_nonfinite:
            raise ValueError(f"Found {bad_count} state rows with NaN/Inf values")
        print(
            f"Warning: dropping {bad_count} non-finite state row(s)",
            file=sys.stderr,
        )
        arr = arr[finite_mask]

    if arr.shape[0] == 0:
        raise ValueError("No valid finite states remaining after sanitization")

    arr = np.array(arr, dtype=np.float32, copy=True)

    # Clamp ball state [0..8]
    arr[:, 0] = np.clip(arr[:, 0], -4000.0, 4000.0)
    arr[:, 1] = np.clip(arr[:, 1], -5025.0, 5025.0)
    arr[:, 2] = np.clip(arr[:, 2], 92.75, 1950.0)
    arr[:, 3:6] = _clamp_vec3_magnitude(arr[:, 3:6], BALL_MAX_SPEED)
    arr[:, 6:9] = _clamp_vec3_magnitude(arr[:, 6:9], BALL_MAX_ANG_VEL)

    # Clamp cars
    for c in range(cars_per_env):
        base = BALL_FLOATS + c * CAR_FLOATS
        arr[:, base + 0] = np.clip(arr[:, base + 0], -4079.0, 4079.0)
        arr[:, base + 1] = np.clip(arr[:, base + 1], -5080.0, 5080.0)
        arr[:, base + 2] = np.clip(arr[:, base + 2], CAR_REST_Z, 1950.0)
        arr[:, base + 3 : base + 6] = _clamp_vec3_magnitude(
            arr[:, base + 3 : base + 6], CAR_MAX_SPEED
        )
        arr[:, base + 10 : base + 13] = _clamp_vec3_magnitude(
            arr[:, base + 10 : base + 13], CAR_MAX_ANG_VEL
        )
        arr[:, base + 13] = np.clip(arr[:, base + 13], 0.0, BOOST_MAX)

    arr = normalize_quaternions(arr, cars_per_env)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sanitization produced non-finite values")
    return arr.astype(np.float32, copy=False)


def classify_state(state: np.ndarray, cars_per_env: int) -> int:
    """Classify a single state into [0:ground, 1:aerial, 2:wall, 3:save, 4:pre_goal].

    Evaluation priority order: pre_goal -> save -> wall -> aerial -> ground.
    """
    bx, by, bz = float(state[0]), float(state[1]), float(state[2])
    bvx, bvy, bvz = float(state[3]), float(state[4]), float(state[5])
    _ = bvz

    goal_dir = 1.0 if by >= 0.0 else -1.0
    toward_goal_vy = goal_dir * bvy

    car_positions = []
    for c in range(cars_per_env):
        base = BALL_FLOATS + c * CAR_FLOATS
        cx, cy, cz = float(state[base]), float(state[base + 1]), float(state[base + 2])
        team = (c & 1) if cars_per_env > 1 else 0
        car_positions.append((team, cx, cy, cz))

    # Defending team for the goal the ball is in front of:
    # Orange (team 1) defends +Y goal; Blue (team 0) defends -Y goal.
    def_team = 1 if by >= 0.0 else 0
    atk_team = 1 - def_team

    def_close_save = False
    atk_close_shot = False
    for team, cx, cy, cz in car_positions:
        dist_ball = float(np.hypot(cx - bx, cy - by))
        if team == def_team:
            if goal_dir * cy >= 2800.0 and abs(cx) <= 2100.0:
                if abs(by) < 4200.0 or dist_ball <= 1100.0:
                    def_close_save = True
        if team == atk_team:
            if dist_ball <= 1100.0:
                atk_close_shot = True

    # 1. pre_goal
    if abs(by) >= 3600.0 and abs(bx) <= 1800.0 and bz <= 1050.0 and toward_goal_vy >= 450.0:
        if cars_per_env == 1:
            if by > 0.0:
                return BUCKET_PRE_GOAL
        else:
            if (abs(by) >= 4200.0 and abs(bx) <= 1350.0 and bz <= 750.0 and not def_close_save) or (
                atk_close_shot and not def_close_save
            ):
                return BUCKET_PRE_GOAL

    # 2. save
    if abs(by) >= 1800.0 and abs(bx) <= 2500.0 and bz <= 1250.0 and toward_goal_vy >= 700.0:
        if cars_per_env == 1:
            if by < 0.0:
                return BUCKET_SAVE
        elif def_close_save:
            return BUCKET_SAVE

    # 3. wall
    ball_on_wall = (abs(bx) >= 3550.0 or abs(by) >= 4600.0) and bz >= 180.0
    car_on_wall = any(
        (abs(cx) >= 3550.0 or abs(cy) >= 4600.0) and cz >= 150.0
        for _, cx, cy, cz in car_positions
    )
    if ball_on_wall or car_on_wall:
        return BUCKET_WALL

    # 4. aerial
    car_airborne = any(cz >= 300.0 for _, _, _, cz in car_positions)
    if bz >= 450.0 or car_airborne:
        return BUCKET_AERIAL

    # 5. ground
    return BUCKET_GROUND


def classify_buckets(states: np.ndarray, cars_per_env: int) -> np.ndarray:
    """Classify all rows in states into bucket indices 0..4."""
    n = states.shape[0]
    buckets = np.empty(n, dtype=np.int32)
    for i in range(n):
        buckets[i] = classify_state(states[i], cars_per_env)
    return buckets


def pack_glr1(
    states: np.ndarray,
    cars_per_env: int,
    bucket_ids: np.ndarray | None = None,
) -> tuple[bytes, dict]:
    """Sort states by bucket [0..4] and encode exact 64-byte GLR1 header + float32 payload."""
    clean = sanitize_states(states, cars_per_env, drop_nonfinite=True)
    if bucket_ids is None:
        buckets = classify_buckets(clean, cars_per_env)
    else:
        buckets = np.asarray(bucket_ids, dtype=np.int32)
        if buckets.shape != (clean.shape[0],):
            raise ValueError(
                f"bucket_ids shape {buckets.shape} does not match states count {clean.shape[0]}"
            )
        if np.any((buckets < 0) | (buckets >= NUM_BUCKETS)):
            raise ValueError("bucket_ids must be in [0, 4]")

    order = np.argsort(buckets, kind="stable")
    ordered_states = np.ascontiguousarray(clean[order], dtype="<f4")
    ordered_buckets = buckets[order]

    bucket_counts = [int(np.sum(ordered_buckets == b)) for b in range(NUM_BUCKETS)]
    bucket_offsets = []
    running = 0
    for count in bucket_counts:
        bucket_offsets.append(running)
        running += count

    total_states = int(ordered_states.shape[0])
    fps = floats_per_state_for_cars(cars_per_env)
    if running != total_states:
        raise AssertionError("Bucket count sum mismatch")

    header = HEADER_STRUCT.pack(
        GLR1_MAGIC,
        GLR1_VERSION,
        cars_per_env,
        total_states,
        fps,
        *bucket_offsets,
        *bucket_counts,
        0,
    )
    payload = ordered_states.tobytes(order="C")
    meta = {
        "version": GLR1_VERSION,
        "cars_per_env": cars_per_env,
        "total_states": total_states,
        "floats_per_state": fps,
        "bucket_offsets": bucket_offsets,
        "bucket_counts": bucket_counts,
    }
    return header + payload, meta


def write_glr1(
    output_path: str | os.PathLike[str],
    states: np.ndarray,
    cars_per_env: int,
    bucket_ids: np.ndarray | None = None,
) -> dict:
    """Atomically write GLR1 binary replay file."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob, meta = pack_glr1(states, cars_per_env, bucket_ids=bucket_ids)

    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "wb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    meta["output_path"] = str(out_path)
    meta["byte_size"] = len(blob)
    return meta


def inspect_glr1(path: str | os.PathLike[str]) -> dict:
    """Validate a GLR1 binary file and return header/bucket/stat metadata."""
    file_path = Path(path)
    raw = file_path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(
            f"{file_path}: file too small ({len(raw)} bytes < {HEADER_SIZE}-byte header)"
        )

    unpacked = HEADER_STRUCT.unpack_from(raw, 0)
    magic = unpacked[0]
    version = unpacked[1]
    cars_per_env = unpacked[2]
    total_states = unpacked[3]
    floats_per_state = unpacked[4]
    bucket_offsets = list(unpacked[5:10])
    bucket_counts = list(unpacked[10:15])
    reserved = unpacked[15]

    if magic != GLR1_MAGIC:
        raise ValueError(f"{file_path}: invalid magic {magic!r}, expected {GLR1_MAGIC!r}")
    if version != GLR1_VERSION:
        raise ValueError(f"{file_path}: unsupported version {version}, expected {GLR1_VERSION}")
    if not (1 <= cars_per_env <= 8):
        raise ValueError(f"{file_path}: invalid cars_per_env={cars_per_env}")
    expected_fps = floats_per_state_for_cars(cars_per_env)
    if floats_per_state != expected_fps:
        raise ValueError(
            f"{file_path}: floats_per_state={floats_per_state}, expected {expected_fps}"
        )
    if sum(bucket_counts) != total_states:
        raise ValueError(
            f"{file_path}: sum(bucket_counts)={sum(bucket_counts)} != total_states={total_states}"
        )
    for b in range(NUM_BUCKETS):
        if bucket_offsets[b] + bucket_counts[b] > total_states:
            raise ValueError(
                f"{file_path}: bucket {b} exceeds total_states ({bucket_offsets[b]} + {bucket_counts[b]} > {total_states})"
            )

    expected_bytes = HEADER_SIZE + total_states * floats_per_state * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"{file_path}: byte size {len(raw)} != expected {expected_bytes}"
        )

    data = np.frombuffer(raw, dtype="<f4", offset=HEADER_SIZE).reshape(
        total_states, floats_per_state
    )
    if total_states > 0 and not np.all(np.isfinite(data)):
        raise ValueError(f"{file_path}: payload contains NaN or Inf")

    max_quat_err = 0.0
    if total_states > 0:
        for c in range(cars_per_env):
            q_start = BALL_FLOATS + c * CAR_FLOATS + 6
            norms = np.linalg.norm(data[:, q_start : q_start + 4], axis=1)
            err = float(np.max(np.abs(norms - 1.0)))
            max_quat_err = max(max_quat_err, err)
            if err > 1e-3:
                raise ValueError(
                    f"{file_path}: car {c} has unnormalized quaternion (max |norm-1|={err:.6f})"
                )

    stats = {
        "path": str(file_path),
        "byte_size": len(raw),
        "version": version,
        "cars_per_env": cars_per_env,
        "total_states": total_states,
        "floats_per_state": floats_per_state,
        "reserved": reserved,
        "bucket_offsets": bucket_offsets,
        "bucket_counts": bucket_counts,
        "buckets": {
            BUCKET_NAMES[b]: {
                "offset": bucket_offsets[b],
                "count": bucket_counts[b],
            }
            for b in range(NUM_BUCKETS)
        },
        "max_quat_norm_error": max_quat_err,
    }
    if total_states > 0:
        stats["ball_z_range"] = [float(np.min(data[:, 2])), float(np.max(data[:, 2]))]
        stats["ball_speed_max"] = float(np.max(np.linalg.norm(data[:, 3:6], axis=1)))
    return stats


def _set_car_row(
    row: np.ndarray,
    car_idx: int,
    pos: Sequence[float],
    vel: Sequence[float],
    quat: Sequence[float],
    ang_vel: Sequence[float],
    boost: float,
) -> None:
    base = BALL_FLOATS + car_idx * CAR_FLOATS
    row[base : base + 3] = pos
    row[base + 3 : base + 6] = vel
    row[base + 6 : base + 10] = quat
    row[base + 10 : base + 13] = ang_vel
    row[base + 13] = boost


def _fill_support_cars(
    rng: np.random.Generator,
    row: np.ndarray,
    cars_per_env: int,
    used_indices: set[int],
    dir_y: float = 1.0,
) -> None:
    for c in range(cars_per_env):
        if c in used_indices:
            continue
        team = (c & 1) if cars_per_env > 1 else 0
        side_y = -1.0 if team == 0 else 1.0
        cx = float(rng.uniform(-2400.0, 2400.0))
        cy = float(side_y * rng.uniform(500.0, 3200.0))
        cz = CAR_REST_Z
        yaw = float(np.arctan2(-cy * 0.1 + dir_y * 500.0, -cx * 0.1) + rng.uniform(-0.6, 0.6))
        speed = float(rng.uniform(200.0, 1200.0))
        vx = speed * float(np.cos(yaw))
        vy = speed * float(np.sin(yaw))
        quat = euler_ypr_to_quat(yaw, 0.0, 0.0)
        ang = rng.uniform(-1.0, 1.0, size=3)
        boost = float(rng.uniform(20.0, 90.0))
        _set_car_row(row, c, (cx, cy, cz), (vx, vy, 0.0), quat, ang, boost)


def _generate_one_synthetic(
    rng: np.random.Generator, bucket: int, cars_per_env: int
) -> np.ndarray:
    fps = floats_per_state_for_cars(cars_per_env)
    row = np.zeros(fps, dtype=np.float32)

    if bucket == BUCKET_GROUND:
        bx = float(rng.uniform(-2600.0, 2600.0))
        by = float(rng.uniform(-3000.0, 3000.0))
        bz = float(rng.uniform(BALL_REST_Z, 320.0))
        bvel = (
            float(rng.uniform(-900.0, 900.0)),
            float(rng.uniform(-900.0, 900.0)),
            float(rng.uniform(-150.0, 220.0)),
        )
        bang = rng.uniform(-2.5, 2.5, size=3)
        row[0:3] = (bx, by, bz)
        row[3:6] = bvel
        row[6:9] = bang
        for c in range(cars_per_env):
            team = (c & 1) if cars_per_env > 1 else 0
            cx = float(np.clip(bx + rng.uniform(-1600.0, 1600.0), -3300.0, 3300.0))
            cy_bias = -600.0 if team == 0 else 600.0
            cy = float(np.clip(by + cy_bias + rng.uniform(-1000.0, 1000.0), -4300.0, 4300.0))
            yaw = float(np.arctan2(by - cy, bx - cx) + rng.uniform(-0.5, 0.5))
            spd = float(rng.uniform(300.0, 1600.0))
            quat = euler_ypr_to_quat(yaw, 0.0, 0.0)
            _set_car_row(
                row,
                c,
                (cx, cy, CAR_REST_Z),
                (spd * np.cos(yaw), spd * np.sin(yaw), 0.0),
                quat,
                rng.uniform(-1.5, 1.5, size=3),
                float(rng.uniform(15.0, 100.0)),
            )

    elif bucket == BUCKET_AERIAL:
        bx = float(rng.uniform(-2400.0, 2400.0))
        by = float(rng.uniform(-2800.0, 2800.0))
        bz = float(rng.uniform(650.0, 1650.0))
        bvel = (
            float(rng.uniform(-600.0, 600.0)),
            float(rng.uniform(-600.0, 600.0)),
            float(rng.uniform(-250.0, 500.0)),
        )
        row[0:3] = (bx, by, bz)
        row[3:6] = bvel
        row[6:9] = rng.uniform(-3.0, 3.0, size=3)
        for c in range(cars_per_env):
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            rad = float(rng.uniform(450.0, 1400.0))
            cx = float(np.clip(bx + rad * np.cos(ang), -3300.0, 3300.0))
            cy = float(np.clip(by + rad * np.sin(ang), -4200.0, 4200.0))
            cz = float(rng.uniform(340.0, 1150.0))
            yaw = float(np.arctan2(by - cy, bx - cx) + rng.uniform(-0.3, 0.3))
            pitch = float(rng.uniform(0.15, 0.75))
            roll = float(rng.uniform(-0.3, 0.3))
            spd = float(rng.uniform(450.0, 1400.0))
            vx = spd * np.cos(pitch) * np.cos(yaw)
            vy = spd * np.cos(pitch) * np.sin(yaw)
            vz = spd * np.sin(pitch)
            quat = euler_ypr_to_quat(yaw, pitch, roll)
            _set_car_row(
                row,
                c,
                (cx, cy, cz),
                (vx, vy, vz),
                quat,
                rng.uniform(-2.5, 2.5, size=3),
                float(rng.uniform(60.0, 100.0)),
            )

    elif bucket == BUCKET_WALL:
        side = 1.0 if rng.random() < 0.5 else -1.0
        bx = float(side * rng.uniform(3620.0, 3950.0))
        by = float(rng.uniform(-2800.0, 2800.0))
        bz = float(rng.uniform(280.0, 1300.0))
        bvel = (
            float(-side * rng.uniform(0.0, 180.0)),
            float(rng.uniform(-850.0, 850.0)),
            float(rng.uniform(-150.0, 420.0)),
        )
        row[0:3] = (bx, by, bz)
        row[3:6] = bvel
        row[6:9] = rng.uniform(-3.0, 3.0, size=3)

        cx = float(side * 4079.0)
        cy = float(np.clip(by + rng.uniform(-550.0, 550.0), -4300.0, 4300.0))
        cz = float(np.clip(bz + rng.uniform(-250.0, 200.0), 220.0, 1450.0))
        # Up is (-side, 0, 0); align yaw/roll along side wall cleanly
        yaw = float(np.pi * 0.5 if by >= cy else -np.pi * 0.5)
        roll = float(side * np.pi * 0.5)
        pitch = float(rng.uniform(-0.35, 0.35))
        spd = float(rng.uniform(550.0, 1500.0))
        vy = spd * (1.0 if by >= cy else -1.0)
        vz = spd * float(np.sin(pitch)) * 0.4
        quat = euler_ypr_to_quat(yaw, pitch, roll)
        _set_car_row(
            row,
            0,
            (cx, cy, cz),
            (0.0, vy, vz),
            quat,
            rng.uniform(-1.0, 1.0, size=3),
            float(rng.uniform(45.0, 100.0)),
        )
        _fill_support_cars(rng, row, cars_per_env, {0})

    elif bucket == BUCKET_SAVE:
        if cars_per_env == 1:
            def_team = 0
            goal_dir = -1.0  # Team 0 defends -Y goal
        else:
            def_team = int(rng.integers(0, 2))
            goal_dir = -1.0 if def_team == 0 else 1.0

        bx = float(rng.uniform(-1700.0, 1700.0))
        by = float(goal_dir * rng.uniform(2100.0, 3500.0))
        bz = float(rng.uniform(160.0, 820.0))
        target_x = float(rng.uniform(-650.0, 650.0))
        target_y = float(goal_dir * 5050.0)
        target_z = float(rng.uniform(140.0, 480.0))
        dvec = np.array([target_x - bx, target_y - by, target_z - bz], dtype=np.float64)
        dvec /= max(float(np.linalg.norm(dvec)), 1e-6)
        spd = float(rng.uniform(1500.0, 2700.0))
        row[0:3] = (bx, by, bz)
        row[3:6] = (dvec[0] * spd, dvec[1] * spd, dvec[2] * spd + rng.uniform(80.0, 240.0))
        row[6:9] = rng.uniform(-2.0, 2.0, size=3)

        def_idx = 0 if def_team == 0 else 1
        cx = float(rng.uniform(-1300.0, 1300.0))
        cy = float(goal_dir * rng.uniform(3700.0, 4700.0))
        cz = CAR_REST_Z if rng.random() < 0.75 else float(rng.uniform(90.0, 260.0))
        yaw = float(np.arctan2(by - cy, bx - cx))
        cspd = float(rng.uniform(550.0, 1500.0))
        _set_car_row(
            row,
            def_idx,
            (cx, cy, cz),
            (cspd * np.cos(yaw), cspd * np.sin(yaw), 0.0),
            euler_ypr_to_quat(yaw, 0.0, 0.0),
            rng.uniform(-1.5, 1.5, size=3),
            float(rng.uniform(40.0, 100.0)),
        )
        used = {def_idx}
        if cars_per_env > 1:
            atk_idx = 1 - def_idx
            acx = float(np.clip(bx + rng.uniform(-500.0, 500.0), -3000.0, 3000.0))
            acy = float(by - goal_dir * rng.uniform(900.0, 1600.0))
            ayaw = float(np.arctan2(by - acy, bx - acx))
            aspd = float(rng.uniform(800.0, 1800.0))
            _set_car_row(
                row,
                atk_idx,
                (acx, acy, CAR_REST_Z),
                (aspd * np.cos(ayaw), aspd * np.sin(ayaw), 0.0),
                euler_ypr_to_quat(ayaw, 0.0, 0.0),
                rng.uniform(-1.5, 1.5, size=3),
                float(rng.uniform(25.0, 85.0)),
            )
            used.add(atk_idx)
        _fill_support_cars(rng, row, cars_per_env, used)

    elif bucket == BUCKET_PRE_GOAL:
        if cars_per_env == 1:
            atk_team = 0
            goal_dir = 1.0  # Team 0 attacks +Y goal
        else:
            atk_team = int(rng.integers(0, 2))
            goal_dir = 1.0 if atk_team == 0 else -1.0

        bx = float(rng.uniform(-1050.0, 1050.0))
        by = float(goal_dir * rng.uniform(4250.0, 4780.0))
        bz = float(rng.uniform(110.0, 540.0))
        bvx = float(-bx * 0.4 + rng.uniform(-250.0, 250.0))
        bvy = float(goal_dir * rng.uniform(950.0, 2200.0))
        bvz = float(rng.uniform(-80.0, 260.0))
        row[0:3] = (bx, by, bz)
        row[3:6] = (bvx, bvy, bvz)
        row[6:9] = rng.uniform(-2.0, 2.0, size=3)

        atk_idx = 0 if atk_team == 0 else 1
        acx = float(np.clip(bx + rng.uniform(-450.0, 450.0), -3000.0, 3000.0))
        acy = float(by - goal_dir * rng.uniform(260.0, 650.0))
        ayaw = float(np.arctan2(by - acy, bx - acx))
        aspd = float(rng.uniform(1100.0, 2100.0))
        _set_car_row(
            row,
            atk_idx,
            (acx, acy, CAR_REST_Z),
            (aspd * np.cos(ayaw), aspd * np.sin(ayaw), 0.0),
            euler_ypr_to_quat(ayaw, 0.0, 0.0),
            rng.uniform(-1.0, 1.0, size=3),
            float(rng.uniform(35.0, 100.0)),
        )
        used = {atk_idx}
        if cars_per_env > 1:
            def_idx = 1 - atk_idx
            # Defender out of immediate save position (recovering from midfield or wide corner)
            dcx = float((1.0 if bx < 0 else -1.0) * rng.uniform(1800.0, 2800.0))
            dcy = float(goal_dir * rng.uniform(2100.0, 2750.0))
            dyaw = float(np.arctan2(by - dcy, bx - dcx))
            dspd = float(rng.uniform(900.0, 1900.0))
            _set_car_row(
                row,
                def_idx,
                (dcx, dcy, CAR_REST_Z),
                (dspd * np.cos(dyaw), dspd * np.sin(dyaw), 0.0),
                euler_ypr_to_quat(dyaw, 0.0, 0.0),
                rng.uniform(-1.0, 1.0, size=3),
                float(rng.uniform(10.0, 75.0)),
            )
            used.add(def_idx)
        _fill_support_cars(rng, row, cars_per_env, used, dir_y=goal_dir)
        # Keep any extra defender outside save zone so pre_goal stays unambiguous
        for c in range(cars_per_env):
            if c not in used:
                base = BALL_FLOATS + c * CAR_FLOATS
                team = c & 1
                if team != atk_team:
                    row[base + 1] = float(goal_dir * rng.uniform(500.0, 2400.0))
    else:
        raise ValueError(f"Unknown bucket {bucket}")

    return row


def generate_synthetic_states(
    count: int,
    cars_per_env: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic synthetic states balanced across all 5 buckets."""
    if count <= 0:
        raise ValueError(f"--generate-synthetic count must be > 0, got {count}")
    floats_per_state_for_cars(cars_per_env)

    rng = np.random.default_rng(seed)
    rows = []
    buckets = []
    base = count // NUM_BUCKETS
    rem = count % NUM_BUCKETS
    for b in range(NUM_BUCKETS):
        b_count = base + (1 if b < rem else 0)
        for _ in range(b_count):
            row = _generate_one_synthetic(rng, b, cars_per_env)
            rows.append(row)
            buckets.append(classify_state(row, cars_per_env))

    states = sanitize_states(np.vstack(rows), cars_per_env, drop_nonfinite=False)
    bucket_arr = classify_buckets(states, cars_per_env)
    return states, bucket_arr


def _rrrocket_rotation_to_wxyz(rotation: Any) -> tuple[float, float, float, float]:
    """Convert an rrrocket quaternion {x,y,z,w} (or yaw/pitch/roll dict) to GLR1 (w,x,y,z)."""
    if not isinstance(rotation, dict):
        return (1.0, 0.0, 0.0, 0.0)
    if any(rotation.get(k) is not None for k in ("w", "x", "y", "z")):
        w = float(rotation.get("w") if rotation.get("w") is not None else 1.0)
        x = float(rotation.get("x") or 0.0)
        y = float(rotation.get("y") or 0.0)
        z = float(rotation.get("z") or 0.0)
    else:
        yaw = float(rotation.get("yaw") or 0.0)
        pitch = float(rotation.get("pitch") or 0.0)
        roll = float(rotation.get("roll") or 0.0)
        q = euler_ypr_to_quat(yaw, pitch, roll)
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    norm = float(np.sqrt(w * w + x * x + y * y + z * z))
    if not np.isfinite(norm) or norm <= 1e-6:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / norm, x / norm, y / norm, z / norm)


def rrrocket_extract_states(doc: dict[str, Any], cars_per_env: int) -> np.ndarray:
    """Decode rrrocket JSON (``rrrocket -n replay.replay``) into GLR1 state rows.

    Each row is ``ball(pos3, vel3, ang_vel3)`` + per car ``(pos3, vel3, quat wxyz,
    ang_vel3, boost)``. Car slots are ordered by team (blue/team 0 first, then
    orange/team 1); the most recently spawned actors for each team are active.
    """
    if cars_per_env < 1:
        raise ValueError(f"cars_per_env must be >= 1, got {cars_per_env}")
    expected_cols = floats_per_state_for_cars(cars_per_env)
    network = doc.get("network_frames") or {}
    frames = network.get("frames") or []
    objects = doc.get("objects") or []
    if not frames:
        raise ValueError("rrrocket JSON has no network_frames.frames")
    game_type = str(doc.get("game_type") or "")
    if game_type and "Soccar" not in game_type:
        raise ValueError(f"Unsupported replay game_type {game_type!r}; expected a Soccar replay")

    def object_name(actor: dict[str, Any]) -> str:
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
        if not isinstance(src, dict):
            return
        for i, key in enumerate(("x", "y", "z")):
            val = src.get(key)
            if val is not None:
                try:
                    dst[i] = float(val)
                except (TypeError, ValueError):
                    pass

    def apply_rigid_body(actor_id: int, body: Any) -> None:
        if not isinstance(body, dict):
            return
        cur = rb_by_actor.setdefault(actor_id, empty_rb())
        apply_vec(cur["pos"], body.get("location"))
        apply_vec(cur["vel"], body.get("linear_velocity"))
        apply_vec(cur["ang"], body.get("angular_velocity"))
        if body.get("rotation") is not None:
            cur["rot"] = list(_rrrocket_rotation_to_wxyz(body.get("rotation")))

    def apply_initial_trajectory(actor_id: int, initial: Any) -> None:
        if not isinstance(initial, dict):
            return
        cur = rb_by_actor.setdefault(actor_id, empty_rb())
        apply_vec(cur["pos"], initial.get("location"))
        if initial.get("rotation") is not None:
            cur["rot"] = list(_rrrocket_rotation_to_wxyz(initial.get("rotation")))

    def apply_attribute(actor_id: int, attr: dict[str, Any]) -> None:
        body = attr.get("RigidBody")
        if body is None:
            body = attr.get("TAGame.RBActor_TA:ReplicatedRBState")
        if body is not None:
            apply_rigid_body(actor_id, body)
        tp = attr.get("TeamPaint")
        if isinstance(tp, dict) and tp.get("team") is not None:
            try:
                team_by_actor[actor_id] = int(tp["team"])
            except (TypeError, ValueError):
                pass
        byte_val = attr.get("Byte")
        if actor_id in car_ids and byte_val is not None:
            try:
                boost_by_actor[actor_id] = float(np.clip(float(byte_val) * (100.0 / 255.0), 0.0, 100.0))
            except (TypeError, ValueError):
                pass

    rows: list[list[float]] = []
    for frame in frames:
        for actor in frame.get("new_actors") or []:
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
            attr = actor.get("attribute")
            if isinstance(attr, dict):
                apply_attribute(aid, attr)

        for actor in frame.get("updated_actors") or []:
            aid = actor.get("actor_id")
            attr = actor.get("attribute")
            if isinstance(aid, int) and isinstance(attr, dict):
                apply_attribute(aid, attr)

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
        row = [*ball["pos"], *ball["vel"], *ball["ang"]]
        for aid in selected_cars:
            car = rb_by_actor[aid]
            row.extend(car["pos"])
            row.extend(car["vel"])
            row.extend(car["rot"])
            row.extend(car["ang"])
            row.append(boost_by_actor.get(aid, 33.0))
        if len(row) == expected_cols:
            rows.append(row)

    if not rows:
        raise ValueError("rrrocket JSON produced no usable Soccar states")
    return np.asarray(rows, dtype=np.float32).reshape(len(rows), expected_cols)


def _load_replay_with_rrrocket(path: Path, cars_per_env: int, rrrocket_exe: str) -> np.ndarray:
    """Run the rrrocket CLI (``-n`` network parse) and extract GLR1 states."""
    try:
        proc = subprocess.run(
            [rrrocket_exe, "-n", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"{path}: failed to run rrrocket ({rrrocket_exe}): {exc}") from exc
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{path}: rrrocket exited with {proc.returncode}: {err[:500]}")
    raw = proc.stdout
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{path}: rrrocket produced invalid JSON: {exc}") from exc
    return rrrocket_extract_states(doc, cars_per_env)


def _load_replay_file(path: Path, cars_per_env: int) -> np.ndarray:
    """Lazy-import optional .replay parsers with helpful guidance if unavailable."""
    rrrocket_exe = os.environ.get("RRROCKET") or shutil.which("rrrocket")
    if rrrocket_exe and Path(rrrocket_exe).is_file():
        return _load_replay_with_rrrocket(path, cars_per_env, rrrocket_exe)

    try:
        import carball  # type: ignore
    except ImportError:
        carball = None

    if carball is not None:
        analysis = carball.analyze_replay_file(str(path))
        df = analysis.get_data_frame()
        ball_cols = [
            ("ball", "pos_x"),
            ("ball", "pos_y"),
            ("ball", "pos_z"),
            ("ball", "vel_x"),
            ("ball", "vel_y"),
            ("ball", "vel_z"),
            ("ball", "ang_vel_x"),
            ("ball", "ang_vel_y"),
            ("ball", "ang_vel_z"),
        ]
        players = sorted(
            {col[0] for col in df.columns if isinstance(col, tuple) and col[0] not in ("ball", "game")}
        )
        if len(players) < cars_per_env:
            raise ValueError(
                f"{path}: found {len(players)} players in replay, expected >= {cars_per_env}"
            )
        rows = np.zeros((len(df), floats_per_state_for_cars(cars_per_env)), dtype=np.float32)
        for idx, col in enumerate(ball_cols):
            if col in df.columns:
                rows[:, idx] = df[col].fillna(0.0).to_numpy(dtype=np.float32)
        for c, pname in enumerate(players[:cars_per_env]):
            base = BALL_FLOATS + c * CAR_FLOATS
            p_pos = [df[(pname, k)].fillna(0.0).to_numpy(dtype=np.float32) for k in ("pos_x", "pos_y", "pos_z")]
            p_vel = [df[(pname, k)].fillna(0.0).to_numpy(dtype=np.float32) for k in ("vel_x", "vel_y", "vel_z")]
            rows[:, base : base + 3] = np.column_stack(p_pos)
            rows[:, base + 3 : base + 6] = np.column_stack(p_vel)
            # Carball stores rot_x (pitch), rot_y (yaw), rot_z (roll)
            pitch = df.get((pname, "rot_x"), 0.0)
            yaw = df.get((pname, "rot_y"), 0.0)
            roll = df.get((pname, "rot_z"), 0.0)
            p_arr = np.zeros(len(df), dtype=np.float32) if isinstance(pitch, float) else pitch.fillna(0.0).to_numpy(dtype=np.float32)
            y_arr = np.zeros(len(df), dtype=np.float32) if isinstance(yaw, float) else yaw.fillna(0.0).to_numpy(dtype=np.float32)
            r_arr = np.zeros(len(df), dtype=np.float32) if isinstance(roll, float) else roll.fillna(0.0).to_numpy(dtype=np.float32)
            for i in range(len(df)):
                rows[i, base + 6 : base + 10] = euler_ypr_to_quat(y_arr[i], p_arr[i], r_arr[i])
            for j, k in enumerate(("ang_vel_x", "ang_vel_y", "ang_vel_z")):
                if (pname, k) in df.columns:
                    rows[:, base + 10 + j] = df[(pname, k)].fillna(0.0).to_numpy(dtype=np.float32)
            if (pname, "boost") in df.columns:
                rows[:, base + 13] = df[(pname, "boost")].fillna(0.0).to_numpy(dtype=np.float32) * (100.0 / 255.0)
        return rows

    try:
        import boxcars_py  # type: ignore
    except ImportError:
        boxcars_py = None

    if boxcars_py is not None:
        raise RuntimeError(
            f"{path}: raw boxcars_py network-frame decoding is not implemented directly; "
            "convert .replay frames to .npy/.npz or install `carball` (`pip install carball`)."
        )

    raise RuntimeError(
        f"Cannot parse {path}: no .replay parser is installed.\n"
        "Install `rrrocket` (https://github.com/nickbabcock/rrrocket/releases) and put it on PATH "
        "or set RRROCKET=/path/to/rrrocket; alternatively install `carball` or convert replays "
        "externally into `.npy` (shape (M, 9 + 14*C)) or `.npz` (`ball` + `cars`)."
    )


def _load_single_file(path: Path, cars_per_env: int) -> np.ndarray:
    suffix = path.suffix.lower()
    expected_cols = floats_per_state_for_cars(cars_per_env)

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != expected_cols:
            raise ValueError(
                f"{path}: expected shape (M, {expected_cols}), got {arr.shape}"
            )
        return arr

    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            if "ball" in keys and "cars" in keys:
                ball = np.asarray(z["ball"], dtype=np.float32)
                cars = np.asarray(z["cars"], dtype=np.float32)
                if ball.ndim != 2 or ball.shape[1] < BALL_FLOATS:
                    raise ValueError(
                        f"{path}: 'ball' must have shape (M, >={BALL_FLOATS}), got {ball.shape}"
                    )
                m = ball.shape[0]
                if cars.ndim == 2 and cars.shape[0] == m and cars.shape[1] >= cars_per_env * CAR_FLOATS:
                    cars = cars[:, : cars_per_env * CAR_FLOATS].reshape(m, cars_per_env, CAR_FLOATS)
                elif cars.ndim == 3 and cars.shape[0] == m and cars.shape[1] >= cars_per_env and cars.shape[2] >= CAR_FLOATS:
                    cars = cars[:, :cars_per_env, :CAR_FLOATS]
                else:
                    raise ValueError(
                        f"{path}: 'cars' must have shape ({m}, >={cars_per_env}, >={CAR_FLOATS}), got {cars.shape}"
                    )
                flat_cars = cars.reshape(m, cars_per_env * CAR_FLOATS)
                return np.concatenate([ball[:, :BALL_FLOATS], flat_cars], axis=1)

            for key in ("states", "arr_0", "data"):
                if key in keys:
                    arr = np.asarray(z[key], dtype=np.float32)
                    if arr.ndim == 1:
                        arr = arr.reshape(1, -1)
                    if arr.ndim != 2 or arr.shape[1] != expected_cols:
                        raise ValueError(
                            f"{path}[{key!r}]: expected shape (M, {expected_cols}), got {arr.shape}"
                        )
                    return arr
            raise ValueError(
                f"{path}: unsupported .npz keys {sorted(keys)}; expected ('ball', 'cars') or 'states'"
            )

    if suffix == ".replay":
        return _load_replay_file(path, cars_per_env)

    raise ValueError(
        f"{path}: unsupported input extension {suffix!r}; expected .npy, .npz, or .replay"
    )


def load_states_from_inputs(inputs: Iterable[str], cars_per_env: int) -> np.ndarray:
    resolved: list[Path] = []
    for pattern in inputs:
        p = Path(pattern)
        if p.exists():
            resolved.append(p)
        else:
            matches = sorted(Path(m) for m in glob.glob(pattern))
            if not matches:
                raise FileNotFoundError(f"Input path/glob matched no files: {pattern}")
            resolved.extend(matches)

    chunks = [_load_single_file(p, cars_per_env) for p in resolved]
    if not chunks:
        raise ValueError("No input files loaded")
    return np.concatenate(chunks, axis=0)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare GLR1 replay state files for GigaLearn-CUDA ReplayStateSetter."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        help="Input .npy, .npz, or .replay file(s) or glob pattern(s).",
    )
    parser.add_argument(
        "--output",
        help="Output GLR1 .bin file path.",
    )
    parser.add_argument(
        "--mode",
        default="1v1",
        choices=tuple(MODE_TO_CARS.keys()),
        help="Game mode determining cars_per_env (default: 1v1).",
    )
    parser.add_argument(
        "--generate-synthetic",
        type=int,
        default=None,
        metavar="COUNT",
        help="Generate COUNT deterministic synthetic states across all 5 buckets.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for --generate-synthetic (default: 42).",
    )
    parser.add_argument(
        "--inspect",
        metavar="PATH",
        help="Validate and print summary statistics for an existing GLR1 .bin file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.inspect:
        stats = inspect_glr1(args.inspect)
        print(f"GLR1 Inspect: {stats['path']}")
        print(
            f"  version={stats['version']} cars_per_env={stats['cars_per_env']} "
            f"total_states={stats['total_states']} floats_per_state={stats['floats_per_state']} "
            f"bytes={stats['byte_size']}"
        )
        for idx, name in enumerate(BUCKET_NAMES):
            cnt = stats["bucket_counts"][idx]
            off = stats["bucket_offsets"][idx]
            pct = (100.0 * cnt / stats["total_states"]) if stats["total_states"] > 0 else 0.0
            print(f"  bucket[{idx}] {name:<8}: count={cnt} ({pct:.1f}%) offset={off}")
        print(f"  max_quat_norm_error={stats['max_quat_norm_error']:.2e}")
        if "ball_z_range" in stats:
            print(
                f"  ball_z_range=[{stats['ball_z_range'][0]:.1f}, {stats['ball_z_range'][1]:.1f}] "
                f"ball_speed_max={stats['ball_speed_max']:.1f}"
            )
        return 0

    if not args.output:
        parser.error("--output is required unless --inspect is used")

    cars_per_env = mode_to_cars(args.mode)

    if args.generate_synthetic is not None and args.input:
        parser.error("--generate-synthetic and --input are mutually exclusive")

    if args.generate_synthetic is not None:
        states, buckets = generate_synthetic_states(
            args.generate_synthetic, cars_per_env, seed=args.seed
        )
        meta = write_glr1(args.output, states, cars_per_env, bucket_ids=buckets)
    elif args.input:
        raw_states = load_states_from_inputs(args.input, cars_per_env)
        meta = write_glr1(args.output, raw_states, cars_per_env)
    else:
        parser.error("Specify one of --inspect, --generate-synthetic, or --input")
        return 2

    print(
        f"Wrote {meta['output_path']} ({meta['byte_size']} bytes, "
        f"{meta['total_states']} states, cars_per_env={meta['cars_per_env']}): "
        + ", ".join(
            f"{BUCKET_NAMES[i]}={meta['bucket_counts'][i]}" for i in range(NUM_BUCKETS)
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
