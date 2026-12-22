#!/usr/bin/env python3
"""Phase 5B W1 replay dataset ingestion: time-aware 15 Hz RLD1 shards + GLR1.

Usage (example):
    python tools/replay_dataset.py --input "build/data/replays_1v1/*.replay" \
        --mode 1v1 --limit 20 --out build/imit_smoke --workers 4

The tool runs ``rrrocket -n <file>`` per replay (or accepts pre-decoded
``rrrocket -n`` JSON files ending in ``.json`` for offline tests), resamples
states to a uniform grid ``dt = tick_skip / 120`` using ``frame["time"]``,
segments episodes/phases, computes offline aerial/mechanical category masks and
sample weights, and writes deterministic ``RLD1`` shards plus ``manifest.json``
and a curated ``GLR1`` file (unless ``--no-glr``).

Determinism: replay files are resolved and processed in sorted path order;
shard boundaries depend only on that order and ``--shard-size``; shard bytes
contain no timestamps or absolute paths.  ``manifest["content_sha256"]`` is the
SHA-256 over sorted ``"<shard file>:<shard sha256>\\n"`` lines.  Only
``created_utc`` and provenance timestamps vary between identical runs.

Resume: ``progress.jsonl`` records every processed replay (atomically written
per-replay fragments in ``.fragments/`` are folded into shards and removed as
shards flush).  Running again with ``--resume`` (or automatically when a partial
``progress.jsonl`` exists without ``manifest.json``) skips already recorded
replays, continuing the deterministic shard sequence.  Without resume the known
output artifacts are overwritten cleanly.

Curated GLR1: for each processed replay, active-phase states carrying any
category bit are exported; if a replay has active states but none carry a
category bit, all of its active states are exported.  The merged file is
written atomically with ``prepare_replays.write_glr1`` so
``tools/prepare_replays.py --inspect <file>`` validates it.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
for _p in (str(TOOLS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from imit import contracts as C  # noqa: E402
from imit import replay_extract as RE  # noqa: E402
import prepare_replays as pr  # noqa: E402

TOOL_NAME = "tools/replay_dataset.py"
TOOL_VERSION = "1.0.0"
DATASET_FORMAT = "RLD1-DATASET"
DATASET_VERSION = 1
DEFAULT_SHARD_SIZE = 250_000
DEFAULT_MIN_DURATION_S = 1.0
MAX_RRROCKET_OUTPUT_BYTES = 256 * 1024 * 1024
RRROCKET_TIMEOUT_S = 600.0


# ---------------------------------------------------------------------------
# Input / rrrocket helpers
# ---------------------------------------------------------------------------
def resolve_inputs(patterns: Sequence[str]) -> list[Path]:
    """Expand file/dir/glob input patterns into sorted unique resolved paths."""
    found: list[Path] = []
    for spec in patterns:
        p = Path(spec)
        if p.exists():
            if p.is_dir():
                files = [
                    q
                    for q in p.rglob("*")
                    if q.is_file() and q.suffix.lower() in (".replay", ".json")
                ]
                if not files:
                    raise FileNotFoundError(f"Input directory contains no .replay/.json files: {spec}")
                found.extend(files)
            else:
                found.append(p)
        else:
            matches = sorted(
                Path(m) for m in glob.glob(spec, recursive=True) if Path(m).is_file()
            )
            if not matches:
                raise FileNotFoundError(f"Input path/glob matched no files: {spec}")
            found.extend(matches)
    unique: dict[str, Path] = {}
    for path in found:
        resolved = path.resolve()
        unique[str(resolved)] = resolved
    return sorted(unique.values(), key=lambda q: str(q))


def resolve_rrrocket(explicit: str | None) -> str | None:
    """Resolve rrrocket executable from --rrrocket, RRROCKET env, or PATH."""
    candidate = explicit if explicit is not None else os.environ.get("RRROCKET")
    if candidate:
        expanded = str(Path(candidate).expanduser())
        if Path(expanded).is_file():
            return expanded
        which = shutil.which(expanded)
        if which:
            return which
        raise FileNotFoundError(f"rrrocket executable not found: {candidate!r}")
    return shutil.which("rrrocket")


def rrrocket_version_from_path(exe_path: str | None) -> str | None:
    if not exe_path:
        return None
    name = Path(exe_path).name
    match = re.search(r"rrrocket[-_]?v?([0-9]+(?:\.[0-9]+)+)", name, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def _decode_json_bytes(raw: bytes) -> Any:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    return json.loads(text)


def load_json_doc_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RE.ReplayRejected("io_error", f"cannot read {path}: {exc}") from exc
    try:
        doc = _decode_json_bytes(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RE.ReplayRejected("invalid_json", f"invalid JSON document: {exc}") from exc
    if not isinstance(doc, dict):
        raise RE.ReplayRejected("invalid_doc", "JSON root is not an object")
    return doc


def run_rrrocket_json(
    rrrocket_exe: str,
    replay_path: str | Path,
    *,
    timeout: float = RRROCKET_TIMEOUT_S,
    max_output_bytes: int = MAX_RRROCKET_OUTPUT_BYTES,
) -> dict[str, Any]:
    """Run ``rrrocket -n <replay>``, streaming stdout with bounded memory."""
    try:
        proc = subprocess.Popen(
            [rrrocket_exe, "-n", str(replay_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise RE.ReplayRejected(
            "rrrocket_unavailable", f"failed to launch rrrocket ({rrrocket_exe}): {exc}"
        ) from exc

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    out_count = [0]
    err_count = [0]
    exceeded = [False]

    def _reader(stream: Any, chunks: list[bytes], limit: int, counter: list[int], flag: list[bool]) -> None:
        try:
            while True:
                chunk = stream.read(1 << 20)
                if not chunk:
                    break
                counter[0] += len(chunk)
                if counter[0] > limit:
                    flag[0] = True
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    break
                chunks.append(chunk)
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    t_out = threading.Thread(
        target=_reader, args=(proc.stdout, out_chunks, max_output_bytes, out_count, exceeded), daemon=True
    )
    t_err = threading.Thread(
        target=_reader, args=(proc.stderr, err_chunks, 1 << 20, err_count, exceeded), daemon=True
    )
    t_out.start()
    t_err.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            proc.kill()
        except OSError:
            pass
        proc.wait()
    t_out.join(timeout=5.0)
    t_err.join(timeout=5.0)

    if timed_out:
        raise RE.ReplayRejected("rrrocket_timeout", f"rrrocket timed out after {timeout}s")
    if exceeded[0]:
        raise RE.ReplayRejected(
            "rrrocket_output_too_large",
            f"rrrocket output exceeded {max_output_bytes} bytes or stderr limit",
        )
    if proc.returncode != 0:
        err = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
        raise RE.ReplayRejected(
            "rrrocket_failed", f"rrrocket exited with {proc.returncode}: {err[:500]}"
        )
    raw = b"".join(out_chunks)
    if not raw.strip():
        raise RE.ReplayRejected("rrrocket_failed", "rrrocket produced empty stdout")
    try:
        doc = _decode_json_bytes(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RE.ReplayRejected("invalid_json", f"rrrocket produced invalid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise RE.ReplayRejected("invalid_doc", "rrrocket JSON root is not an object")
    return doc


def _file_hash_u64(path: str | Path) -> int:
    digest_hex = C.sha256_file(path)
    return int.from_bytes(bytes.fromhex(digest_hex)[:8], "little")


def process_replay_task(task: dict[str, Any]) -> dict[str, Any]:
    """Process one replay file in a worker process; never raises for bad replays."""
    path = Path(task["path"])
    size: int | None = None
    mtime_ns: int | None = None
    try:
        st = path.stat()
        size = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)
        replay_hash = _file_hash_u64(path)
        suffix = path.suffix.lower()
        if suffix == ".json":
            doc = load_json_doc_file(path)
        elif suffix == ".replay":
            exe = task.get("rrrocket_exe")
            if not exe:
                raise RE.ReplayRejected("rrrocket_unavailable", "rrrocket executable not configured")
            doc = run_rrrocket_json(
                exe,
                path,
                timeout=float(task.get("rrrocket_timeout", RRROCKET_TIMEOUT_S)),
            )
        else:
            raise RE.ReplayRejected("unsupported_input", f"unsupported input extension {suffix!r}")
        result = RE.build_replay_result(
            doc,
            replay_hash=replay_hash,
            mode=str(task["mode"]),
            cars_per_env=int(task["cars_per_env"]),
            tick_skip=int(task["tick_skip"]),
            pause_gap_s=float(task["pause_gap_s"]),
            oversample_aerial=float(task["oversample_aerial"]),
            min_duration_s=float(task["min_duration_s"]),
        )
        result["path"] = str(path)
        result["size"] = size
        result["mtime_ns"] = mtime_ns
        return result
    except RE.ReplayRejected as exc:
        return {
            "status": "rejected",
            "path": str(path),
            "reason": exc.reason,
            "message": exc.message[:800],
            "size": size,
            "mtime_ns": mtime_ns,
        }
    except Exception as exc:  # pragma: no cover - defensive isolation per replay
        return {
            "status": "rejected",
            "path": str(path),
            "reason": "exception",
            "message": f"{type(exc).__name__}: {exc}"[:800],
            "size": size,
            "mtime_ns": mtime_ns,
        }


# ---------------------------------------------------------------------------
# Output layout helpers
# ---------------------------------------------------------------------------
def _known_output_paths(out: Path) -> list[Path]:
    return [
        out / "manifest.json",
        out / "progress.jsonl",
        out / ".shard_log.jsonl",
        out / ".shards_index.json",
    ]


def _cleanup_output(out: Path) -> None:
    for path in _known_output_paths(out):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    for dname in ("shards", "glr", ".fragments", ".shards_tmp"):
        d = out / dname
        if d.exists():
            shutil.rmtree(d)
    for backup in out.glob(".shards_old_*"):
        if backup.is_dir():
            shutil.rmtree(backup, ignore_errors=True)


def _append_json_line(path: Path, obj: dict[str, Any], *, fsync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    with open(path, "ab") as f:
        f.write(payload)
        f.flush()
        if fsync:
            os.fsync(f.fileno())


def _read_progress(path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    meta_config: dict[str, Any] | None = None
    entries: list[dict[str, Any]] = []
    if not path.is_file():
        return None, entries
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None, entries
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue  # torn final line after an interruption
        if not isinstance(obj, dict):
            continue
        if obj.get("status") == "meta":
            cfg = obj.get("config")
            if isinstance(cfg, dict):
                meta_config = cfg
        elif obj.get("status") in ("ok", "rejected"):
            entries.append(obj)
    return meta_config, entries


def _read_shard_log(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    shards_by_file: dict[str, dict[str, Any]] = {}
    mappings: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return [], mappings
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return [], mappings
    shard_order: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        shard = obj.get("shard")
        if isinstance(shard, dict) and shard.get("file"):
            fname = str(shard["file"])
            if fname not in shards_by_file:
                shard_order.append(fname)
            shards_by_file[fname] = shard
        for rep in obj.get("replays") or []:
            if isinstance(rep, dict) and rep.get("path"):
                key = str(rep["path"])
                mappings[key] = {
                    "shard": rep.get("shard"),
                    "shard_state_start": int(rep.get("shard_state_start", 0)),
                    "shard_state_end": int(rep.get("shard_state_end", 0)),
                    "shard_episode_start": int(rep.get("shard_episode_start", 0)),
                    "shard_episode_end": int(rep.get("shard_episode_end", 0)),
                }
    return [shards_by_file[f] for f in shard_order], mappings


def _write_progress_final(
    path: Path,
    meta_line: dict[str, Any],
    records: dict[str, dict[str, Any]],
    requested_keys: Sequence[str],
) -> None:
    lines = [json.dumps(meta_line, sort_keys=True, separators=(",", ":"))]
    for key in requested_keys:
        rec = records[key]
        clean = {k: v for k, v in rec.items() if k != "fragment"}
        clean["path"] = key
        lines.append(json.dumps(clean, sort_keys=True, separators=(",", ":")))
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_fragment(out: Path, seq: int, replay_hash: int, result: dict[str, Any], config: dict[str, Any]) -> str:
    rel = f".fragments/{seq:06d}_{replay_hash:016x}.rld1"
    C.write_rld1(
        out / rel,
        states=result["states"],
        time_s=result["time_s"],
        phase=result["phase"],
        category_mask=result["category_mask"],
        sample_weight_base=result["sample_weight_base"],
        episode_offsets=result["episode_offsets"],
        replay_hash=result["replay_hash"],
        meta={
            "mode": config["mode"],
            "cars_per_env": int(config["cars_per_env"]),
            "floats_per_state": int(config["floats_per_state"]),
            "tick_skip": int(config["tick_skip"]),
            "num_episodes": int(result["episode_offsets"].size - 1),
        },
    )
    return rel


def _new_buffer() -> dict[str, Any]:
    return {
        "states": [],
        "time_s": [],
        "phase": [],
        "category_mask": [],
        "sample_weight_base": [],
        "replay_hash": [],
        "episode_offsets": [0],
        "num_states": 0,
        "num_episodes": 0,
        "replays": [],
    }


def _add_to_buffer(buf: dict[str, Any], result: dict[str, Any], path_key: str) -> None:
    states = np.asarray(result["states"], dtype=np.float32)
    m = int(states.shape[0])
    if m <= 0:
        return
    local_off = np.asarray(result["episode_offsets"], dtype=np.int64)
    e = int(local_off.size - 1)
    base = int(buf["num_states"])
    ep_start = int(buf["num_episodes"])
    buf["states"].append(states)
    buf["time_s"].append(np.asarray(result["time_s"], dtype=np.float32))
    buf["phase"].append(np.asarray(result["phase"], dtype=np.uint8))
    buf["category_mask"].append(np.asarray(result["category_mask"], dtype=np.uint16))
    buf["sample_weight_base"].append(np.asarray(result["sample_weight_base"], dtype=np.float32))
    buf["replay_hash"].append(np.asarray(result["replay_hash"], dtype=np.uint64))
    for off in (local_off[1:] + np.int64(base)):
        buf["episode_offsets"].append(int(off))
    buf["num_states"] = base + m
    buf["num_episodes"] = ep_start + e
    buf["replays"].append(
        {
            "path": path_key,
            "state_start": base,
            "state_end": base + m,
            "episode_start": ep_start,
            "episode_end": ep_start + e,
        }
    )


def _flush_shard(
    out: Path,
    target_dir: Path,
    shard_index: int,
    buf: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if buf["num_states"] <= 0:
        raise ValueError("cannot flush empty shard buffer")
    states = np.concatenate(buf["states"], axis=0)
    time_s = np.concatenate(buf["time_s"], axis=0)
    phase = np.concatenate(buf["phase"], axis=0)
    category_mask = np.concatenate(buf["category_mask"], axis=0)
    weights = np.concatenate(buf["sample_weight_base"], axis=0)
    replay_hash = np.concatenate(buf["replay_hash"], axis=0)
    offsets = np.asarray(buf["episode_offsets"], dtype=np.int64)
    m = int(states.shape[0])
    e = int(replay_hash.shape[0])
    if int(offsets[-1]) != m or offsets.shape[0] != e + 1:
        raise AssertionError("shard episode offsets are inconsistent")
    rel = f"shards/shard_{shard_index:05d}.rld1"
    info = C.write_rld1(
        target_dir / f"shard_{shard_index:05d}.rld1",
        states=states,
        time_s=time_s,
        phase=phase,
        category_mask=category_mask,
        sample_weight_base=weights,
        episode_offsets=offsets,
        replay_hash=replay_hash,
        meta={
            "format": "RLD1",
            "mode": config["mode"],
            "cars_per_env": int(config["cars_per_env"]),
            "floats_per_state": int(config["floats_per_state"]),
            "tick_skip": int(config["tick_skip"]),
            "num_episodes": e,
        },
    )
    shard_entry = {
        "file": rel,
        "num_states": m,
        "num_episodes": e,
        "sha256": info["sha256"],
        "bytes": int(info["bytes"]),
    }
    mappings: list[dict[str, Any]] = []
    for rep in buf["replays"]:
        mappings.append(
            {
                "path": rep["path"],
                "shard": rel,
                "shard_state_start": int(rep["state_start"]),
                "shard_state_end": int(rep["state_end"]),
                "shard_episode_start": int(rep["episode_start"]),
                "shard_episode_end": int(rep["episode_end"]),
            }
        )
    return shard_entry, mappings


def _apply_direct_shard_flush(
    out: Path,
    records: dict[str, dict[str, Any]],
    shard_entry: dict[str, Any],
    mappings: list[dict[str, Any]],
    shard_log_path: Path,
) -> None:
    for mapping in mappings:
        key = mapping["path"]
        rec = records.get(key)
        if rec is None:
            continue
        for field in (
            "shard",
            "shard_state_start",
            "shard_state_end",
            "shard_episode_start",
            "shard_episode_end",
        ):
            rec[field] = mapping[field]
        frag = rec.get("fragment")
        if frag:
            try:
                (out / frag).unlink()
            except FileNotFoundError:
                pass
            rec.pop("fragment", None)
    _append_json_line(
        shard_log_path,
        {"shard": shard_entry, "replays": mappings},
        fsync=True,
    )


def _load_result_from_record(
    out: Path,
    records: dict[str, dict[str, Any]],
    key: str,
    shard_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]],
) -> dict[str, Any]:
    rec = records[key]
    if rec.get("shard"):
        shard_rel = str(rec["shard"])
        if shard_rel not in shard_cache:
            arrays, meta = C.load_rld1(out / shard_rel)
            shard_cache[shard_rel] = (arrays, meta)
        arrays, _meta = shard_cache[shard_rel]
        s0 = int(rec["shard_state_start"])
        s1 = int(rec["shard_state_end"])
        e0 = int(rec["shard_episode_start"])
        e1 = int(rec["shard_episode_end"])
        shard_offsets = arrays["episode_offsets"]
        base_off = int(shard_offsets[e0])
        if base_off != s0 or int(shard_offsets[e1]) != s1:
            raise ValueError(
                f"resume: shard slice mismatch for {key}: offsets {base_off}..{int(shard_offsets[e1])} "
                f"vs recorded {s0}..{s1}"
            )
        local_offsets = (shard_offsets[e0 : e1 + 1].astype(np.int64) - np.int64(base_off))
        return {
            "status": "ok",
            "states": arrays["states"][s0:s1],
            "time_s": arrays["time_s"][s0:s1],
            "phase": arrays["phase"][s0:s1],
            "category_mask": arrays["category_mask"][s0:s1],
            "sample_weight_base": arrays["sample_weight_base"][s0:s1],
            "episode_offsets": local_offsets,
            "replay_hash": arrays["replay_hash"][e0:e1],
            "num_states": s1 - s0,
            "num_episodes": e1 - e0,
        }
    frag = rec.get("fragment")
    if frag:
        arrays, _meta = C.load_rld1(out / str(frag))
        return {
            "status": "ok",
            "states": arrays["states"],
            "time_s": arrays["time_s"],
            "phase": arrays["phase"],
            "category_mask": arrays["category_mask"],
            "sample_weight_base": arrays["sample_weight_base"],
            "episode_offsets": arrays["episode_offsets"],
            "replay_hash": arrays["replay_hash"],
            "num_states": int(arrays["states"].shape[0]),
            "num_episodes": int(arrays["replay_hash"].shape[0]),
        }
    raise FileNotFoundError(f"resume: no fragment or shard data recorded for {key}")


def _record_from_result(result: dict[str, Any], key: str, fragment: str | None) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "status": "ok",
        "path": key,
        "size": int(result.get("size", 0)),
        "mtime_ns": int(result.get("mtime_ns", 0)),
        "replay_hash": int(result["replay_hash_u64"]),
        "num_states": int(result["num_states"]),
        "num_episodes": int(result["num_episodes"]),
        "phase_counts": dict(result["phase_counts"]),
        "category_counts": dict(result["category_counts"]),
    }
    if fragment:
        rec["fragment"] = fragment
    return rec


def _record_stats(rec: dict[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
    cats = rec.get("category_counts")
    phases = rec.get("phase_counts")
    if isinstance(cats, dict) and isinstance(phases, dict):
        cat_out = {name: int(cats.get(name, 0)) for name in C.CATEGORY_NAMES}
        phase_out = {name: int(phases.get(name, 0)) for name in C.PHASE_NAMES}
        return cat_out, phase_out
    return (
        {name: 0 for name in C.CATEGORY_NAMES},
        {name: 0 for name in C.PHASE_NAMES},
    )


def _shard_file_entry(out: Path, file_rel: str) -> dict[str, Any]:
    fpath = out / file_rel
    arrays, meta = C.load_rld1(fpath)
    return {
        "file": file_rel,
        "num_states": int(arrays["states"].shape[0]),
        "num_episodes": int(arrays["replay_hash"].shape[0]),
        "sha256": C.sha256_file(fpath),
        "bytes": int(fpath.stat().st_size),
    }


def _collect_curated_states(
    out: Path,
    records: dict[str, dict[str, Any]],
    requested_keys: Sequence[str],
) -> list[np.ndarray]:
    ok_records = [
        records[k]
        for k in requested_keys
        if records[k].get("status") == "ok" and records[k].get("shard")
    ]
    ok_records.sort(
        key=lambda r: (str(r.get("shard") or ""), int(r.get("shard_state_start", 0)))
    )
    shard_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    chunks: list[np.ndarray] = []
    for rec in ok_records:
        shard_rel = str(rec["shard"])
        if shard_rel not in shard_cache:
            arrays, meta = C.load_rld1(out / shard_rel)
            shard_cache[shard_rel] = (arrays, meta)
        arrays, _meta = shard_cache[shard_rel]
        s0 = int(rec["shard_state_start"])
        s1 = int(rec["shard_state_end"])
        states = arrays["states"][s0:s1]
        phase = arrays["phase"][s0:s1]
        mask = arrays["category_mask"][s0:s1]
        active = phase == C.PHASE_ACTIVE
        if not np.any(active):
            continue
        sel = active & ((mask & np.uint16(C.CATEGORY_ALL_BITS)) != 0)
        if not np.any(sel):
            sel = active
        if np.any(sel):
            chunks.append(np.array(states[sel], dtype=np.float32, copy=True))
    return chunks


def _export_glr(
    out: Path,
    records: dict[str, dict[str, Any]],
    requested_keys: Sequence[str],
    cars_per_env: int,
    mode: str,
) -> list[dict[str, Any]]:
    chunks = _collect_curated_states(out, records, requested_keys)
    if not chunks:
        return []
    curated = np.concatenate(chunks, axis=0)
    glr_rel = f"glr/{mode}_curated.bin"
    glr_path = out / glr_rel
    meta = pr.write_glr1(glr_path, curated, cars_per_env)
    entry = {
        "file": glr_rel,
        "format": "GLR1",
        "version": int(meta.get("version", pr.GLR1_VERSION)),
        "cars_per_env": int(meta["cars_per_env"]),
        "total_states": int(meta["total_states"]),
        "floats_per_state": int(meta["floats_per_state"]),
        "bucket_counts": [int(v) for v in meta["bucket_counts"]],
        "bucket_offsets": [int(v) for v in meta["bucket_offsets"]],
        "bucket_names": list(pr.BUCKET_NAMES),
        "sha256": C.sha256_file(glr_path),
        "bytes": int(glr_path.stat().st_size),
        "curated_source": "active_category_states_fallback_active",
    }
    return [entry]


def _content_sha256(shards: Sequence[dict[str, Any]]) -> str:
    pairs = sorted((str(s["file"]), str(s["sha256"])) for s in shards)
    payload = "".join(f"{fname}:{sha}\n" for fname, sha in pairs).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build deterministic RLD1 replay dataset shards + manifest + curated GLR1."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input .replay files, .json rrrocket docs, directories, or glob pattern(s).",
    )
    parser.add_argument(
        "--mode",
        default="1v1",
        choices=tuple(C.MODE_TO_CARS.keys()),
        help="Game mode (default: 1v1).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process at most N sorted input files.")
    parser.add_argument("--out", required=True, help="Output dataset directory.")
    parser.add_argument("--workers", type=int, default=4, help="Worker processes (default: 4).")
    parser.add_argument(
        "--shard-size",
        type=int,
        default=DEFAULT_SHARD_SIZE,
        help=f"Flush a shard after accumulated states >= N (default: {DEFAULT_SHARD_SIZE}).",
    )
    parser.add_argument("--tick-skip", type=int, default=C.TICK_SKIP, help="Resample tick skip (default: 8).")
    parser.add_argument(
        "--oversample-aerial",
        type=float,
        default=float(C.DEFAULT_OVERSAMPLE.get("aerial_dense", 2.5)),
        help="sample_weight_base factor for aerial_dense (default: 2.5).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from progress.jsonl/shards, skipping already processed replays.",
    )
    parser.add_argument("--no-glr", action="store_true", help="Skip curated GLR1 export.")
    parser.add_argument("--rrrocket", default=None, help="Path to rrrocket executable.")
    parser.add_argument(
        "--pause-gap-s",
        type=float,
        default=RE.PAUSE_GAP_S,
        help=f"Raw frame time gap treated as paused (default: {RE.PAUSE_GAP_S}).",
    )
    parser.add_argument(
        "--min-duration-s",
        type=float,
        default=DEFAULT_MIN_DURATION_S,
        help=f"Reject replays shorter than this after resampling (default: {DEFAULT_MIN_DURATION_S}).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Recorded dataset seed (default: 42).")
    parser.add_argument(
        "--rrrocket-timeout",
        type=float,
        default=RRROCKET_TIMEOUT_S,
        help="Per-replay rrrocket timeout in seconds.",
    )
    return parser


def _iter_pending_results(
    pending_keys: Sequence[str],
    task_base: dict[str, Any],
    workers: int,
) -> Iterator[tuple[str, dict[str, Any]]]:
    if not pending_keys:
        return
    tasks = [{**task_base, "path": key} for key in pending_keys]
    if workers <= 1 or len(tasks) == 1:
        for key, task in zip(pending_keys, tasks):
            yield key, process_replay_task(task)
        return
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers)) as executor:
        futures = [executor.submit(process_replay_task, task) for task in tasks]
        for key, fut in zip(pending_keys, futures):
            yield key, fut.result()


def run_dataset(args: argparse.Namespace) -> dict[str, Any]:
    if args.limit is not None and int(args.limit) < 1:
        raise ValueError("--limit must be >= 1")
    if int(args.workers) < 1:
        raise ValueError("--workers must be >= 1")
    if int(args.shard_size) < 1:
        raise ValueError("--shard-size must be >= 1")
    if int(args.tick_skip) < 1:
        raise ValueError("--tick-skip must be >= 1")
    if not math.isfinite(float(args.oversample_aerial)) or float(args.oversample_aerial) < 0.0:
        raise ValueError("--oversample-aerial must be finite and >= 0")
    if float(args.pause_gap_s) <= 0.0:
        raise ValueError("--pause-gap-s must be > 0")
    if float(args.min_duration_s) < 0.0:
        raise ValueError("--min-duration-s must be >= 0")

    cars_per_env = C.mode_to_cars(args.mode)
    floats = C.floats_per_state(cars_per_env)
    tick_skip = int(args.tick_skip)
    dt = float(tick_skip) / float(C.TICK_RATE)
    resample_hz = float(C.TICK_RATE) / float(tick_skip)
    shard_size = int(args.shard_size)
    oversample_aerial = float(args.oversample_aerial)
    oversample = RE.default_oversample(oversample_aerial)
    thresholds = dict(C.THRESHOLDS)

    all_resolved = resolve_inputs(args.input)
    requested_paths = all_resolved[: int(args.limit)] if args.limit is not None else list(all_resolved)
    if not requested_paths:
        raise ValueError("no input replay files selected")
    requested_keys = [str(p) for p in requested_paths]
    key_to_path = {str(p): p for p in requested_paths}

    rrrocket_exe = resolve_rrrocket(args.rrrocket)
    if any(p.suffix.lower() == ".replay" for p in requested_paths) and not rrrocket_exe:
        raise FileNotFoundError(
            "rrrocket executable not found: pass --rrrocket PATH, set RRROCKET, or put rrrocket on PATH"
        )
    rrrocket_version = rrrocket_version_from_path(rrrocket_exe)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        "mode": str(args.mode),
        "cars_per_env": int(cars_per_env),
        "floats_per_state": int(floats),
        "tick_skip": int(tick_skip),
        "pause_gap_s": float(args.pause_gap_s),
        "oversample_aerial": float(oversample_aerial),
        "shard_size": int(shard_size),
        "min_duration_s": float(args.min_duration_s),
        "format_version": DATASET_VERSION,
        "tool_version": TOOL_VERSION,
    }
    meta_config = {k: v for k, v in config.items() if k != "tool_version"}

    has_manifest = (out / "manifest.json").is_file()
    has_progress = (out / "progress.jsonl").is_file()
    resume = bool(args.resume or (has_progress and not has_manifest))

    progress_path = out / "progress.jsonl"
    shard_log_path = out / ".shard_log.jsonl"
    manifest_path = out / "manifest.json"

    records: dict[str, dict[str, Any]] = {}
    existing_shards: list[dict[str, Any]] = []
    fast_resume = False

    if resume:
        existing_config, entries = _read_progress(progress_path)
        if existing_config is None and has_manifest:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                existing_config = {
                    "mode": manifest.get("mode"),
                    "cars_per_env": manifest.get("cars_per_env"),
                    "floats_per_state": manifest.get("floats_per_state"),
                    "tick_skip": manifest.get("tick_skip"),
                    "pause_gap_s": manifest.get(
                        "pause_gap_s", (manifest.get("stats") or {}).get("pause_gap_s", RE.PAUSE_GAP_S)
                    ),
                    "oversample_aerial": manifest.get(
                        "oversample_aerial",
                        (manifest.get("oversample") or {}).get("aerial_dense", oversample_aerial),
                    ),
                    "shard_size": manifest.get(
                        "shard_size", (manifest.get("stats") or {}).get("shard_size", shard_size)
                    ),
                    "min_duration_s": manifest.get(
                        "min_duration_s",
                        (manifest.get("stats") or {}).get("min_duration_s", DEFAULT_MIN_DURATION_S),
                    ),
                    "format_version": manifest.get("version", DATASET_VERSION),
                }
            except Exception:
                existing_config = None
        if existing_config is not None:
            mismatches = {}
            for k, v in meta_config.items():
                if existing_config.get(k) != v:
                    mismatches[k] = (existing_config.get(k), v)
            if mismatches:
                raise RuntimeError(
                    "existing output directory was produced with different parameters "
                    f"({mismatches}); rerun without --resume or use another --out"
                )

        raw_records: dict[str, dict[str, Any]] = {}
        for entry in entries:
            key = entry.get("path")
            if key:
                raw_records[str(key)] = dict(entry)

        log_shards, log_mappings = _read_shard_log(shard_log_path)
        shard_map: dict[str, dict[str, Any]] = {}
        if has_manifest:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for s in manifest.get("shards", []):
                    if isinstance(s, dict) and s.get("file"):
                        shard_map[str(s["file"])] = dict(s)
            except Exception:
                pass
        for s in log_shards:
            shard_map[str(s["file"])] = dict(s)
        for key, mapping in log_mappings.items():
            if key in raw_records:
                rec = raw_records[key]
                rec.update(mapping)
                rec.pop("fragment", None)

        # Validate existing records against current requested files.
        valid_existing: dict[str, dict[str, Any]] = {}
        for key in requested_keys:
            rec = raw_records.get(key)
            if rec is None:
                continue
            path = key_to_path[key]
            try:
                st = path.stat()
            except OSError:
                continue
            if int(rec.get("size", -1)) != int(st.st_size):
                continue
            if rec.get("status") == "ok":
                if rec.get("shard"):
                    if not (out / str(rec["shard"])).is_file():
                        continue
                elif rec.get("fragment"):
                    if not (out / str(rec["fragment"])).is_file():
                        continue
                else:
                    continue
            elif rec.get("status") != "rejected":
                continue
            valid_existing[key] = rec

        # Fast no-op resume: manifest exists and every requested replay is
        # already finalised in progress.jsonl with no extra recorded inputs.
        if (
            has_manifest
            and len(valid_existing) == len(requested_keys)
            and set(raw_records.keys()) == set(requested_keys)
            and all(
                rec.get("status") == "rejected" or bool(rec.get("shard"))
                for rec in valid_existing.values()
            )
        ):
            try:
                existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                recorded_shards = existing_manifest.get("shards", [])
                if all((out / str(s.get("file"))).is_file() for s in recorded_shards):
                    if existing_manifest.get("content_sha256") == _content_sha256(recorded_shards):
                        return existing_manifest
            except (OSError, json.JSONDecodeError, TypeError, KeyError):
                pass

        # Fast partial incremental resume requires valid existing records to be
        # exactly a prefix of the sorted requested list (and no other valid
        # records from unrelated inputs).
        all_valid_keys = []
        for key, rec in raw_records.items():
            path = Path(key)
            try:
                st = path.stat()
            except OSError:
                continue
            if int(rec.get("size", -1)) != int(st.st_size):
                continue
            if rec.get("status") == "ok":
                if rec.get("shard"):
                    if not (out / str(rec["shard"])).is_file():
                        continue
                elif rec.get("fragment"):
                    if not (out / str(rec["fragment"])).is_file():
                        continue
                else:
                    continue
            elif rec.get("status") != "rejected":
                continue
            all_valid_keys.append(key)

        prefix: list[str] = []
        for key in requested_keys:
            if key in valid_existing:
                prefix.append(key)
            else:
                break

        if valid_existing:
            extra_valid = [k for k in all_valid_keys if k not in valid_existing]
            prefix_is_exact = (
                len(prefix) == len(valid_existing)
                and not extra_valid
                and not has_manifest
            )
            if prefix_is_exact:
                # Verify shard files referenced by committed records exist and
                # form a contiguous sequence from shard 0.
                referenced_shards = sorted(
                    {
                        str(rec["shard"])
                        for rec in valid_existing.values()
                        if rec.get("status") == "ok" and rec.get("shard")
                    }
                )
                missing_refs = [s for s in referenced_shards if not (out / s).is_file()]
                if not missing_refs:
                    # Build shard metadata list (from log/manifest/derived).
                    existing_shards = []
                    for sfile in referenced_shards:
                        if sfile in shard_map:
                            existing_shards.append(dict(shard_map[sfile]))
                        else:
                            existing_shards.append(_shard_file_entry(out, sfile))
                    # Ensure no stale shard files we would ignore.
                    shard_dir = out / "shards"
                    actual_files = (
                        sorted(f"shards/{p.name}" for p in shard_dir.glob("*.rld1"))
                        if shard_dir.is_dir()
                        else []
                    )
                    if actual_files == referenced_shards:
                        expected_names = [
                            f"shards/shard_{i:05d}.rld1" for i in range(len(referenced_shards))
                        ]
                        if referenced_shards == expected_names:
                            fast_resume = True
            records = {
                k: v
                for k, v in valid_existing.items()
            }
        else:
            records = {}

        if not records:
            # Nothing recoverable: start clean.
            _cleanup_output(out)
            resume = False
            has_manifest = False
            has_progress = False
            records = {}
            existing_shards = []
            fast_resume = False
    else:
        _cleanup_output(out)

    # Directory preparation.  Existing fragments must survive during resume
    # because pending processed replays are stored there until shard flush;
    # old shards must survive during a general rebuild until the final swap.
    tmp_dir = out / ".shards_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (out / ".fragments").mkdir(parents=True, exist_ok=True)
    if not resume:
        if (out / "shards").exists():
            shutil.rmtree(out / "shards")
        (out / "shards").mkdir(parents=True, exist_ok=True)
        (out / "glr").mkdir(parents=True, exist_ok=True)
        shard_log_path.unlink(missing_ok=True)
        # Fresh progress with meta line.
        progress_path.unlink(missing_ok=True)
        _append_json_line(
            progress_path,
            {
                "status": "meta",
                "config": config,
                "tool": TOOL_NAME,
                "tool_version": TOOL_VERSION,
            },
            fsync=True,
        )
        direct_shards = True
    elif fast_resume:
        direct_shards = True
        (out / "shards").mkdir(parents=True, exist_ok=True)
        if not progress_path.is_file():
            _append_json_line(
                progress_path,
                {
                    "status": "meta",
                    "config": config,
                    "tool": TOOL_NAME,
                    "tool_version": TOOL_VERSION,
                },
                fsync=True,
            )
    else:
        direct_shards = False
        tmp_dir = out / ".shards_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        (out / "glr").mkdir(parents=True, exist_ok=True)
        if not progress_path.is_file():
            _append_json_line(
                progress_path,
                {
                    "status": "meta",
                    "config": config,
                    "tool": TOOL_NAME,
                    "tool_version": TOOL_VERSION,
                },
                fsync=True,
            )

    shard_dir = out / "shards"
    target_shard_dir = shard_dir if direct_shards else (out / ".shards_tmp")
    buf = _new_buffer()
    shards: list[dict[str, Any]] = list(existing_shards) if fast_resume else []
    next_shard_index = len(shards)
    rebuild_mappings: dict[str, dict[str, Any]] = {}
    shard_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}

    # Determine pending keys.
    if fast_resume:
        prefix_len = 0
        for key in requested_keys:
            if key in records:
                prefix_len += 1
            else:
                break
        # Load pending fragment records (processed but not yet in a shard).
        for key in requested_keys[:prefix_len]:
            rec = records[key]
            if rec.get("status") == "ok" and not rec.get("shard"):
                res = _load_result_from_record(out, records, key, shard_cache)
                _add_to_buffer(buf, res, key)
        pending_keys = requested_keys[prefix_len:]
    elif resume:
        pending_keys = [k for k in requested_keys if k not in records]
    else:
        pending_keys = list(requested_keys)

    progress_seq = 0
    for rec in records.values():
        frag = rec.get("fragment")
        if frag:
            m = re.match(r"\.fragments/(\d+)_", str(frag))
            if m:
                progress_seq = max(progress_seq, int(m.group(1)) + 1)
    pending_iter = _iter_pending_results(
        pending_keys,
        {
            "mode": config["mode"],
            "cars_per_env": int(cars_per_env),
            "tick_skip": int(tick_skip),
            "pause_gap_s": float(args.pause_gap_s),
            "oversample_aerial": float(oversample_aerial),
            "min_duration_s": float(args.min_duration_s),
            "rrrocket_exe": rrrocket_exe,
            "rrrocket_timeout": float(args.rrrocket_timeout),
        },
        int(args.workers),
    )

    def _flush_now() -> None:
        nonlocal buf, next_shard_index
        shard_entry, mappings = _flush_shard(
            out,
            target_shard_dir,
            next_shard_index,
            buf,
            config,
        )
        next_shard_index += 1
        shards.append(shard_entry)
        if direct_shards:
            _apply_direct_shard_flush(out, records, shard_entry, mappings, shard_log_path)
        else:
            for mapping in mappings:
                rebuild_mappings[mapping["path"]] = mapping
        buf = _new_buffer()

    if fast_resume and buf["num_states"] >= shard_size:
        _flush_now()

    try:
        for key in requested_keys:
            if fast_resume and key in records:
                continue
            if key in records and not (fast_resume and key in pending_keys):
                # Existing valid record loaded on demand (general rebuild).
                res = _load_result_from_record(out, records, key, shard_cache)
                _add_to_buffer(buf, res, key)
            else:
                got_key, res = next(pending_iter)
                if got_key != key:
                    raise AssertionError(f"pending result order mismatch: {got_key} != {key}")
                if res.get("status") == "ok":
                    progress_seq += 1
                    replay_hash = int(res["replay_hash_u64"])
                    frag_rel = _write_fragment(out, progress_seq, replay_hash, res, config)
                    rec = _record_from_result(res, key, frag_rel)
                    records[key] = rec
                    _append_json_line(progress_path, rec)
                    _add_to_buffer(buf, res, key)
                else:
                    rec = {
                        "status": "rejected",
                        "path": key,
                        "size": res.get("size"),
                        "mtime_ns": res.get("mtime_ns"),
                        "reason": res.get("reason", "rejected"),
                        "message": res.get("message", ""),
                    }
                    records[key] = rec
                    _append_json_line(progress_path, rec)
            if buf["num_states"] >= shard_size:
                _flush_now()
    finally:
        pending_iter.close()

    if buf["num_states"] > 0:
        _flush_now()

    # General rebuild: swap freshly built shards into place and update records.
    if not direct_shards:
        tmp_dir = out / ".shards_tmp"
        old_dir = out / "shards"
        backup = out / f".shards_old_{os.getpid()}"
        if old_dir.exists():
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(old_dir, backup)
            os.replace(tmp_dir, old_dir)
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(tmp_dir, old_dir)
        for key, mapping in rebuild_mappings.items():
            rec = records.get(key)
            if rec is None:
                continue
            for field in (
                "shard",
                "shard_state_start",
                "shard_state_end",
                "shard_episode_start",
                "shard_episode_end",
            ):
                rec[field] = mapping[field]
            frag = rec.get("fragment")
            if frag:
                try:
                    (out / frag).unlink()
                except FileNotFoundError:
                    pass
                rec.pop("fragment", None)

    # Stats + manifest.
    processed_count = 0
    rejected_count = 0
    rejection_reasons: dict[str, int] = {}
    rejected_list: list[dict[str, Any]] = []
    total_states = 0
    total_episodes = 0
    category_totals = {name: 0 for name in C.CATEGORY_NAMES}
    phase_totals = {name: 0 for name in C.PHASE_NAMES}

    for key in requested_keys:
        rec = records[key]
        if rec.get("status") == "rejected":
            rejected_count += 1
            reason = str(rec.get("reason") or "rejected")
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            rejected_list.append(
                {
                    "file": key,
                    "reason": reason,
                    "message": str(rec.get("message") or ""),
                }
            )
            continue
        processed_count += 1
        total_states += int(rec.get("num_states", 0))
        total_episodes += int(rec.get("num_episodes", 0))
        cats, phases = _record_stats(rec)
        for name in C.CATEGORY_NAMES:
            category_totals[name] += cats[name]
        for name in C.PHASE_NAMES:
            phase_totals[name] += phases[name]

    # Ensure final shard entries are complete and sorted.
    shards_sorted: list[dict[str, Any]] = []
    for entry in sorted(shards, key=lambda s: str(s["file"])):
        if all(k in entry for k in ("file", "num_states", "num_episodes", "sha256", "bytes")):
            shards_sorted.append(entry)
        else:
            shards_sorted.append(_shard_file_entry(out, str(entry["file"])))
    shards = shards_sorted

    glr_exports: list[dict[str, Any]] = []
    if not args.no_glr:
        glr_exports = _export_glr(out, records, requested_keys, cars_per_env, str(args.mode))

    content_sha256 = _content_sha256(shards)
    created_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    manifest: dict[str, Any] = {
        "format": DATASET_FORMAT,
        "version": DATASET_VERSION,
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "mode": str(args.mode),
        "cars_per_env": int(cars_per_env),
        "floats_per_state": int(floats),
        "tick_skip": int(tick_skip),
        "dt": float(dt),
        "resample_hz": float(resample_hz),
        "pause_gap_s": float(args.pause_gap_s),
        "min_duration_s": float(args.min_duration_s),
        "shard_size": int(shard_size),
        "category_names": list(C.CATEGORY_NAMES),
        "category_bits": {k: int(v) for k, v in C.CATEGORY_BITS.items()},
        "thresholds": thresholds,
        "oversample": oversample,
        "oversample_aerial": float(oversample_aerial),
        "phase_names": list(C.PHASE_NAMES),
        "seed": int(args.seed),
        "created_utc": created_utc,
        "rrrocket": {
            "path": rrrocket_exe,
            "version": rrrocket_version,
        },
        "source_inputs": {
            "arguments": list(args.input),
            "resolved_files": [str(p) for p in all_resolved],
            "total_resolved": len(all_resolved),
            "selected": len(requested_keys),
            "limit": args.limit,
        },
        "stats": {
            "replays_processed": processed_count,
            "replays_rejected": rejected_count,
            "rejection_reasons": rejection_reasons,
            "rejected": rejected_list,
            "total_states": total_states,
            "total_episodes": total_episodes,
            "category_counts": category_totals,
            "phase_counts": phase_totals,
            "shards_count": len(shards),
            "inputs_total": len(all_resolved),
            "inputs_selected": len(requested_keys),
            "glr_curated_states": int(sum(g["total_states"] for g in glr_exports)),
        },
        "shards": shards,
        "content_sha256": content_sha256,
        "glr_exports": glr_exports,
    }

    # Rewrite progress in final deterministic form, then manifest atomically.
    _write_progress_final(
        progress_path,
        {
            "status": "meta",
            "config": config,
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
        },
        records,
        requested_keys,
    )
    C.write_json_atomic(manifest_path, manifest)

    # Cleanup transient files.
    frag_dir = out / ".fragments"
    if frag_dir.exists():
        shutil.rmtree(frag_dir, ignore_errors=True)
    tmp_dir = out / ".shards_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    shard_log_path.unlink(missing_ok=True)
    old_index = out / ".shards_index.json"
    old_index.unlink(missing_ok=True)
    if (out / "glr").is_dir() and not any((out / "glr").iterdir()):
        (out / "glr").rmdir()
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        manifest = run_dataset(args)
    except (ValueError, FileNotFoundError, RuntimeError, RE.ReplayRejected) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    stats = manifest["stats"]
    print(
        f"RLD1 dataset: {args.out} mode={manifest['mode']} "
        f"processed={stats['replays_processed']} rejected={stats['replays_rejected']} "
        f"states={stats['total_states']} episodes={stats['total_episodes']} "
        f"shards={len(manifest['shards'])}"
    )
    if stats["rejection_reasons"]:
        reasons = ", ".join(f"{k}={v}" for k, v in sorted(stats["rejection_reasons"].items()))
        print(f"  rejections: {reasons}")
    for ge in manifest.get("glr_exports", []):
        print(
            f"  glr: {ge['file']} states={ge['total_states']} "
            f"buckets={ge['bucket_counts']} bytes={ge['bytes']}"
        )
    print(f"  content_sha256={manifest['content_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
