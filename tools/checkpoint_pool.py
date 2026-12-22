#!/usr/bin/env python3
"""Checkpoint pool manifest tool for GigaLearn-CUDA (Phase 5C W3).

Manages the external opponent pool manifest (``pool.json``, schema version 1,
see ``docs/PHASE5C_CONTRACTS.md`` section 5.1 / 7).  Entries point either to a
checkpoint directory (``POLICY.pt`` + optional ``SHARED_HEAD.pt`` + optional
``TRAIN_STATE.json``) or to a BC ``.npz`` policy bundle (uncompressed ZIP with
a stored ``metadata`` entry).

Subcommands
-----------
``validate --pool <pool.json> [--active-mode MODE] [--json]``
    Validate manifest structure, entry ids/weights/elo, path existence, and
    checkpoint metadata (``TRAIN_STATE.json`` for directories, embedded
    ``metadata`` JSON for ``.npz``).  Compares the manifest ``mode``, entry
    metadata ``mode`` (when present) and ``--active-mode``.

``build --pool <pool.json> [--mode MODE] [--entry SPEC] [--entries JSON/FILE]``
``      [--entries-json JSON/FILE] [--from-runs DIR ...] [--force] [--json]``
    Create a new manifest from explicit entries (``--entry
    id=path[:weight[:elo[:tag]]]`` repeatable, ``--entries`` /
    ``--entries-json``) and/or auto-discovered checkpoints under
    ``--from-runs``.  Auto-discovery scans recursively for directories with
    ``POLICY.pt`` + ``TRAIN_STATE.json`` and for valid policy ``*.npz``
    bundles, dedupes by resolved path, derives stable unique ids from the
    relative path/step, reads ELO from ``STATS.json`` / ``SKILL_RATINGS.json``
    (or a checkpoint-local ``EVAL_REPORT.json``; default ``1000.0``) and
    tags/sources from directory names.

``add --pool <pool.json> --id ID --path PATH [--weight 1.0] [--elo 1000.0]``
``    [--tag TAG] [--source SRC] [--force] [--json]``
    Validate and append (or replace with ``--force``) a single entry; writes
    the manifest atomically.

``list --pool <pool.json> [--json]``
    List entries (id, mode, path, weight, elo, tag, exists, ...).

``promote --pool <pool.json> --runs-dir DIR [--top N] [--min-freestyle F]``
``        [--min-elo E] [--dry-run] [--force] [--json]``
    Promote the best checkpoints of training runs into the pool.  Criteria:

    * Candidates: checkpoint directories containing ``POLICY.pt`` (internal
      ``guard_anchor/`` directories are excluded) and valid policy ``*.npz``
      bundles found recursively under ``--runs-dir``, compatible with the
      manifest ``mode`` / expected ``obs_dim``.
    * Metrics: finite ``guard_freestyle_score``, ``elo`` and
      ``guard_winrate`` from the nearest ``metrics.jsonl`` (the row matching
      the checkpoint ``global_steps`` is preferred; otherwise the latest row
      with guard metrics), checkpoint-local ``STATS.json`` /
      ``SKILL_RATINGS.json`` ELO (takes precedence for a specific version),
      and optional ``EVAL_REPORT.json`` / ``eval_report.json`` /
      ``GUARD_EVAL.json``.  Missing ELO defaults to ``1000.0``; missing
      ``guard_freestyle_score`` ranks below any finite score.
    * Ranking: descending ``guard_freestyle_score``, then descending ``elo``,
      then ascending candidate id.
    * Filters: ``--min-freestyle F`` keeps candidates with a finite
      ``guard_freestyle_score >= F``; ``--min-elo E`` keeps ``elo >= E``;
      ``--top N`` selects at most the N highest-ranked passing candidates.
    * Selected entries are added with ids ``<run>_<step>`` (a ``_2``, ``_3``
      ... suffix is appended on id collision unless ``--force`` replaces the
      colliding id) and tag ``<run>`` / source = relative path under
      ``--runs-dir``.  Candidates whose resolved path is already in the pool
      are skipped.  Unless ``--dry-run`` is passed, the manifest is written
      atomically.

Only the Python standard library is required (numpy is not needed to read or
validate manifests/checkpoints).  All functions are importable for tests.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import struct
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Frozen contract constants (docs/PHASE5C_CONTRACTS.md section 5.1 / 7)
# ---------------------------------------------------------------------------
MANIFEST_VERSION = 1
POLICY_NPZ_FORMAT = "gigalearn-cuda-policy-npz"
POLICY_NPZ_VERSION = 1
NUM_ACTIONS = 90
OBS_HEADER_DIM = 51
PLAYER_OBS_DIM = 19
MODE_TO_CARS: dict[str, int] = {"1v0": 1, "1v1": 2, "2v2": 4, "3v3": 6}
ACTIVATIONS: tuple[str, ...] = ("relu", "leaky_relu", "tanh", "sigmoid", "silu", "gelu")
DEFAULT_WEIGHT = 1.0
DEFAULT_ELO = 1000.0
DEFAULT_MODE = "1v1"

_JUNK_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)

__all__ = [
    "ACTIVATIONS",
    "DEFAULT_ELO",
    "DEFAULT_MODE",
    "DEFAULT_WEIGHT",
    "MANIFEST_VERSION",
    "MODE_TO_CARS",
    "NUM_ACTIONS",
    "POLICY_NPZ_FORMAT",
    "POLICY_NPZ_VERSION",
    "CheckpointInfo",
    "CheckpointMetadata",
    "EntryValidation",
    "PoolError",
    "PromoteCandidate",
    "ValidationReport",
    "add_entry",
    "build_arg_parser",
    "build_pool",
    "discover_checkpoints",
    "format_validation_report",
    "inspect_checkpoint",
    "list_entries",
    "load_manifest",
    "main",
    "make_manifest_path",
    "parse_entry_spec",
    "promote_pool",
    "read_npz_metadata",
    "resolve_entry_path",
    "save_manifest_atomic",
    "validate_manifest",
]


class PoolError(Exception):
    """User-facing error for invalid manifests, checkpoints or arguments."""


# ---------------------------------------------------------------------------
# Small typed helpers
# ---------------------------------------------------------------------------
def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_float(value: Any) -> float | None:
    if not _is_number(value):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token!r} is not allowed")


def json_loads_strict(text: str, label: str) -> Any:
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise PoolError(f"{label}: invalid JSON: {exc}") from exc


def _load_json_file(path: Path, label: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PoolError(f"{label}: cannot read {path}: {exc}") from exc
    return json_loads_strict(text, f"{label} ({path})")


def normalize_mode(value: Any, label: str, *, required: bool = True) -> str | None:
    if value is None:
        if required:
            raise PoolError(f"{label}: missing mode")
        return None
    if not isinstance(value, str):
        raise PoolError(f"{label}: mode must be a string, got {value!r}")
    mode = value.strip().lower()
    if not mode:
        if required:
            raise PoolError(f"{label}: mode must be non-empty")
        return None
    if mode not in MODE_TO_CARS:
        expected = ", ".join(sorted(MODE_TO_CARS))
        raise PoolError(f"{label}: unsupported mode {value!r} (expected one of {expected})")
    return mode


def obs_dim_for_mode(mode: str) -> int:
    return OBS_HEADER_DIM + PLAYER_OBS_DIM * MODE_TO_CARS[mode]


def _slugify(text: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower()
    return slug or "entry"


def _unique_id(base: str, used: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _path_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _split_entry_fields(text: str) -> list[str]:
    """Split ``path[:weight[:elo[:tag]]]`` without breaking Windows drive letters."""
    parts = text.split(":")
    if (
        len(parts) >= 2
        and len(parts[0]) == 1
        and parts[0].isalpha()
        and (parts[1] == "" or parts[1][:1] in ("\\", "/"))
    ):
        parts = [parts[0] + ":" + parts[1], *parts[2:]]
    return parts


def _parse_float_arg(text: str, label: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise PoolError(f"{label}: expected a number, got {text!r}") from exc
    if not math.isfinite(value):
        raise PoolError(f"{label}: must be finite, got {text!r}")
    return value


# ---------------------------------------------------------------------------
# Manifest IO / path resolution
# ---------------------------------------------------------------------------
def resolve_entry_path(pool_path: str | os.PathLike[str], entry_path: str | os.PathLike[str]) -> Path:
    """Resolve an entry path relative to the manifest directory (or absolute)."""
    pool_abs = Path(pool_path).resolve()
    candidate = Path(entry_path)
    if not candidate.is_absolute():
        candidate = pool_abs.parent / candidate
    return candidate.resolve()


def resolve_cli_path(manifest_dir: Path, raw_path: str) -> Path:
    """Resolve a CLI-provided path: cwd-relative first, then manifest-relative."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate.resolve()
    manifest_candidate = manifest_dir / candidate
    if manifest_candidate.exists():
        return manifest_candidate.resolve()
    return cwd_candidate.resolve()


def make_manifest_path(pool_path: str | os.PathLike[str], target_path: str | os.PathLike[str]) -> str:
    """Return a portable manifest path (relative to the manifest dir when possible)."""
    pool_abs = Path(pool_path).resolve()
    target_abs = Path(target_path).resolve()
    try:
        rel = os.path.relpath(target_abs, pool_abs.parent)
    except ValueError:
        # Different drive on Windows: fall back to an absolute POSIX-style path.
        return target_abs.as_posix()
    return Path(rel).as_posix()


def load_manifest(pool_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a ``pool.json`` manifest; raises :class:`PoolError` on IO/JSON errors."""
    path = Path(pool_path)
    if not path.exists():
        raise PoolError(f"pool manifest not found: {path}")
    if not path.is_file():
        raise PoolError(f"pool manifest is not a file: {path}")
    data = _load_json_file(path, "pool manifest")
    if not isinstance(data, dict):
        raise PoolError(f"pool manifest {path}: root must be a JSON object")
    return data


def save_manifest_atomic(pool_path: str | os.PathLike[str], manifest: Mapping[str, Any]) -> None:
    """Write ``pool.json`` atomically (temp file in the same dir + fsync + replace)."""
    out = Path(pool_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, out)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Checkpoint metadata parsing (.npz + directory checkpoints)
# ---------------------------------------------------------------------------
@dataclass
class CheckpointMetadata:
    """Normalized policy topology metadata from TRAIN_STATE.json or .npz."""

    obs_dim: int
    num_actions: int
    policy_layer_sizes: list[int]
    activation: str
    layer_norm: bool
    residual: bool
    shared_head: bool
    shared_head_layers: list[int]
    mode: str | None = None
    global_steps: int | None = None
    update: int | None = None
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "policy_layer_sizes": list(self.policy_layer_sizes),
            "activation": self.activation,
            "layer_norm": self.layer_norm,
            "residual": self.residual,
            "shared_head": self.shared_head,
            "shared_head_layers": list(self.shared_head_layers),
            "mode": self.mode,
            "global_steps": self.global_steps,
            "update": self.update,
            "source": self.source,
        }

    def to_topology_dict(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "policy_layer_sizes": list(self.policy_layer_sizes),
            "activation": self.activation,
            "layer_norm": self.layer_norm,
            "residual": self.residual,
            "shared_head": self.shared_head,
            "shared_head_layers": list(self.shared_head_layers),
        }


@dataclass
class CheckpointInfo:
    """Result of inspecting a checkpoint directory or ``.npz`` bundle."""

    kind: str  # "dir" | "npz"
    path: Path
    metadata: CheckpointMetadata | None
    has_policy: bool = True
    has_shared_head_file: bool = False


def _parse_npy_uint8_1d(raw: bytes, label: str) -> bytes:
    """Extract payload bytes from a 1-D uint8 ``.npy`` blob (stdlib only)."""
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise PoolError(f"{label}: entry is not a NumPy .npy array")
    major, minor = raw[6], raw[7]
    if major == 1:
        header_len = struct.unpack_from("<H", raw, 8)[0]
        header_start = 10
        encoding = "latin1"
    elif major in (2, 3):
        if len(raw) < 12:
            raise PoolError(f"{label}: truncated .npy header")
        header_len = struct.unpack_from("<I", raw, 8)[0]
        header_start = 12
        encoding = "latin1" if major == 2 else "utf-8"
    else:
        raise PoolError(f"{label}: unsupported .npy version {major}.{minor}")
    header_end = header_start + header_len
    if header_end > len(raw):
        raise PoolError(f"{label}: truncated .npy header")
    header_text = raw[header_start:header_end].decode(encoding, errors="replace")
    try:
        header = ast.literal_eval(header_text.strip())
    except (SyntaxError, ValueError) as exc:
        raise PoolError(f"{label}: invalid .npy header: {exc}") from exc
    if not isinstance(header, dict):
        raise PoolError(f"{label}: invalid .npy header object")
    descr = header.get("descr")
    if descr not in ("|u1", "<u1", "uint8", "B"):
        raise PoolError(f"{label}: metadata array must be uint8, got dtype {descr!r}")
    if header.get("fortran_order") is not False:
        raise PoolError(f"{label}: metadata array must be C-contiguous (fortran_order=False)")
    shape = header.get("shape")
    if not (isinstance(shape, tuple) and len(shape) == 1 and _is_int(shape[0]) and shape[0] >= 0):
        raise PoolError(f"{label}: metadata array must be 1-D, got shape {shape!r}")
    count = int(shape[0])
    payload = raw[header_end:]
    if len(payload) < count:
        raise PoolError(f"{label}: truncated metadata array payload")
    return payload[:count]


def read_npz_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read the embedded JSON metadata from a policy ``.npz`` bundle (stdlib only)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise PoolError(f"{file_path}: .npz file does not exist")
    try:
        with zipfile.ZipFile(file_path, "r") as archive:
            infos = {info.filename: info for info in archive.infolist()}
            for info in infos.values():
                if info.compress_type != zipfile.ZIP_STORED:
                    raise PoolError(
                        f"{file_path}: entry '{info.filename}' is compressed; "
                        "policy .npz bundles must be uncompressed (ZIP_STORED)"
                    )
            meta_info = infos.get("metadata.npy") or infos.get("metadata")
            if meta_info is None:
                raise PoolError(f"{file_path}: .npz bundle is missing the 'metadata' entry")
            raw_entry = archive.read(meta_info)
    except zipfile.BadZipFile as exc:
        raise PoolError(f"{file_path}: not a valid .npz/ZIP archive: {exc}") from exc
    except OSError as exc:
        raise PoolError(f"{file_path}: cannot read .npz archive: {exc}") from exc

    if raw_entry.startswith(b"\x93NUMPY"):
        payload = _parse_npy_uint8_1d(raw_entry, f"{file_path} metadata")
    elif meta_info.filename == "metadata.npy":
        raise PoolError(f"{file_path}: 'metadata.npy' entry is not a valid .npy array")
    else:
        payload = raw_entry
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PoolError(f"{file_path}: metadata entry is not valid UTF-8: {exc}") from exc
    meta = json_loads_strict(text, f"{file_path} metadata")
    if not isinstance(meta, dict):
        raise PoolError(f"{file_path}: metadata JSON root must be an object")
    return meta


def _parse_int_list(
    value: Any,
    field_name: str,
    errors: list[str],
    *,
    required: bool,
    allow_empty: bool = False,
) -> list[int]:
    if value is None:
        if required:
            errors.append(f"missing required field '{field_name}'")
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        errors.append(f"{field_name} must be a list of integers, got {value!r}")
        return []
    result: list[int] = []
    for item in value:
        if not _is_int(item) or int(item) <= 0:
            errors.append(f"{field_name} entries must be positive integers, got {item!r}")
            return []
        result.append(int(item))
    if not result and not allow_empty:
        errors.append(f"{field_name} must not be empty")
    return result


def _parse_activation(value: Any, errors: list[str], *, required: bool) -> str:
    if value is None:
        if required:
            errors.append("missing required field 'activation'")
        return ""
    if not isinstance(value, str):
        errors.append(f"activation must be a string, got {value!r}")
        return ""
    activation = value.strip().lower()
    if activation not in ACTIVATIONS:
        errors.append(
            f"unsupported activation {value!r} (expected one of {', '.join(ACTIVATIONS)})"
        )
        return ""
    return activation


def _parse_bool_field(
    meta: Mapping[str, Any],
    key: str,
    errors: list[str],
    *,
    required: bool,
    default: bool = False,
) -> bool | None:
    if key not in meta:
        if required:
            errors.append(f"missing required field '{key}'")
            return None
        return default
    value = meta[key]
    if not isinstance(value, bool):
        errors.append(f"{key} must be a boolean, got {value!r}")
        return None
    return value


def _parse_layer_norm(meta: Mapping[str, Any], errors: list[str], *, required: bool) -> bool | None:
    has_ln = "layer_norm" in meta
    has_add = "add_layer_norm" in meta
    if not has_ln and not has_add:
        if required:
            errors.append("missing required field 'layer_norm' (or 'add_layer_norm')")
        return None
    values: list[bool] = []
    for key, present in (("layer_norm", has_ln), ("add_layer_norm", has_add)):
        if not present:
            continue
        value = meta[key]
        if not isinstance(value, bool):
            errors.append(f"{key} must be a boolean, got {value!r}")
            return None
        values.append(value)
    if len(values) == 2 and values[0] != values[1]:
        errors.append("layer_norm and add_layer_norm disagree")
        return None
    return values[0]


def _validate_obs_dim(meta: Mapping[str, Any], mode: str | None, errors: list[str]) -> int:
    if "obs_dim" not in meta:
        errors.append("missing required field 'obs_dim'")
        return 0
    obs_dim = meta["obs_dim"]
    if not _is_int(obs_dim) or int(obs_dim) <= 0:
        errors.append(f"obs_dim must be a positive integer, got {obs_dim!r}")
        return 0
    value = int(obs_dim)
    if mode is not None:
        expected = obs_dim_for_mode(mode)
        if value != expected:
            errors.append(f"obs_dim {value} does not match mode '{mode}' (expected {expected})")
    return value


def _validate_num_actions(meta: Mapping[str, Any], errors: list[str]) -> int:
    if "num_actions" not in meta:
        errors.append("missing required field 'num_actions'")
        return 0
    value = meta["num_actions"]
    if not _is_int(value) or int(value) != NUM_ACTIONS:
        errors.append(f"num_actions must be {NUM_ACTIONS}, got {value!r}")
        return 0
    return int(value)


def _parse_npz_metadata_fields(meta: Mapping[str, Any], label: str) -> CheckpointMetadata:
    errors: list[str] = []
    if not isinstance(meta, Mapping):
        raise PoolError(f"{label}: metadata must be a JSON object")

    fmt = meta.get("format")
    if fmt != POLICY_NPZ_FORMAT:
        errors.append(f"unexpected metadata format {fmt!r} (expected '{POLICY_NPZ_FORMAT}')")
    version = meta.get("version")
    if not _is_int(version) or int(version) != POLICY_NPZ_VERSION:
        errors.append(f"unsupported metadata version {version!r} (expected {POLICY_NPZ_VERSION})")

    mode: str | None = None
    if "mode" in meta and meta["mode"] is not None:
        try:
            mode = normalize_mode(meta["mode"], label, required=False)
        except PoolError as exc:
            errors.append(str(exc).replace(f"{label}: ", ""))

    obs_dim = _validate_obs_dim(meta, mode, errors)
    num_actions = _validate_num_actions(meta, errors)
    layer_sizes = _parse_int_list(
        meta.get("policy_layer_sizes"), "policy_layer_sizes", errors, required=True
    )
    activation = _parse_activation(meta.get("activation"), errors, required=True)
    layer_norm = _parse_layer_norm(meta, errors, required=True)
    residual = _parse_bool_field(meta, "residual", errors, required=False, default=False)
    shared_head = _parse_bool_field(meta, "shared_head", errors, required=False, default=False)
    shared_head_layers = _parse_int_list(
        meta.get("shared_head_layers"),
        "shared_head_layers",
        errors,
        required=False,
        allow_empty=True,
    )
    if "add_output_layer" in meta:
        value = meta["add_output_layer"]
        if not isinstance(value, bool):
            errors.append(f"add_output_layer must be a boolean, got {value!r}")
        elif not value:
            errors.append("add_output_layer=false is not supported")
    if "normalize_obs" in meta:
        value = meta["normalize_obs"]
        if not isinstance(value, bool):
            errors.append(f"normalize_obs must be a boolean, got {value!r}")
        elif value:
            errors.append("normalize_obs=true is not supported for pool checkpoints")

    if errors:
        raise PoolError(f"{label}: " + "; ".join(errors))
    assert layer_norm is not None and residual is not None and shared_head is not None
    return CheckpointMetadata(
        obs_dim=obs_dim,
        num_actions=num_actions,
        policy_layer_sizes=layer_sizes,
        activation=activation,
        layer_norm=layer_norm,
        residual=residual,
        shared_head=shared_head,
        shared_head_layers=shared_head_layers,
        mode=mode,
        source="npz metadata",
    )


def _optional_nonneg_int(
    meta: Mapping[str, Any], key: str, errors: list[str]
) -> int | None:
    if key not in meta:
        return None
    value = meta[key]
    if not _is_int(value) or int(value) < 0:
        errors.append(f"{key} must be a non-negative integer, got {value!r}")
        return None
    return int(value)


def _parse_train_state_fields(meta: Mapping[str, Any], label: str) -> CheckpointMetadata:
    errors: list[str] = []
    if not isinstance(meta, Mapping):
        raise PoolError(f"{label}: TRAIN_STATE.json root must be a JSON object")

    update = _optional_nonneg_int(meta, "update", errors)
    global_steps = _optional_nonneg_int(meta, "global_steps", errors)
    _optional_nonneg_int(meta, "env_steps", errors)

    mode: str | None = None
    if "mode" not in meta:
        errors.append("missing required field 'mode'")
    else:
        try:
            mode = normalize_mode(meta.get("mode"), label, required=True)
        except PoolError as exc:
            errors.append(str(exc).replace(f"{label}: ", ""))

    obs_dim = _validate_obs_dim(meta, mode, errors)
    num_actions = _validate_num_actions(meta, errors)
    activation = _parse_activation(meta.get("activation"), errors, required=True)
    layer_norm = _parse_layer_norm(meta, errors, required=True)
    residual = _parse_bool_field(meta, "residual", errors, required=False, default=False)
    has_shared_head = _parse_bool_field(
        meta, "has_shared_head", errors, required=True, default=False
    )
    shared_head_layers = _parse_int_list(
        meta.get("shared_head_layers"),
        "shared_head_layers",
        errors,
        required=True,
        allow_empty=True,
    )
    if has_shared_head is True and not shared_head_layers:
        errors.append("has_shared_head is true but shared_head_layers is missing or empty")

    hidden_dim = meta.get("hidden_dim")
    hidden_dim_i = 0
    if not _is_int(hidden_dim) or int(hidden_dim) <= 0:
        errors.append(f"hidden_dim must be a positive integer, got {hidden_dim!r}")
    else:
        hidden_dim_i = int(hidden_dim)

    layers = meta.get("layers")
    layers_i = 0
    if not _is_int(layers) or int(layers) <= 0:
        errors.append(f"layers must be a positive integer, got {layers!r}")
    else:
        layers_i = int(layers)

    if "policy_layer_sizes" in meta:
        layer_sizes = _parse_int_list(
            meta.get("policy_layer_sizes"), "policy_layer_sizes", errors, required=True
        )
        if layer_sizes and layers_i > 0 and len(layer_sizes) != layers_i:
            errors.append(
                f"policy_layer_sizes length {len(layer_sizes)} does not match layers={layers_i}"
            )
        if layer_sizes and hidden_dim_i > 0 and layer_sizes[0] != hidden_dim_i:
            errors.append(
                f"policy_layer_sizes[0]={layer_sizes[0]} does not match hidden_dim={hidden_dim_i}"
            )
    elif layers_i > 0 and hidden_dim_i > 0:
        layer_sizes = [hidden_dim_i] * layers_i
    else:
        layer_sizes = []

    if errors:
        raise PoolError(f"{label}: " + "; ".join(errors))
    assert layer_norm is not None and residual is not None and has_shared_head is not None
    return CheckpointMetadata(
        obs_dim=obs_dim,
        num_actions=num_actions,
        policy_layer_sizes=layer_sizes,
        activation=activation,
        layer_norm=layer_norm,
        residual=residual,
        shared_head=has_shared_head,
        shared_head_layers=shared_head_layers,
        mode=mode,
        global_steps=global_steps,
        update=update,
        source="TRAIN_STATE.json",
    )


def inspect_checkpoint(path: str | os.PathLike[str]) -> CheckpointInfo:
    """Validate a checkpoint directory or ``.npz`` bundle and parse metadata."""
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise PoolError(f"path does not exist: {checkpoint_path}")
    if checkpoint_path.is_dir():
        policy_path = checkpoint_path / "POLICY.pt"
        if not policy_path.is_file():
            raise PoolError(
                f"{checkpoint_path}: directory checkpoint requires POLICY.pt"
            )
        shared_path = checkpoint_path / "SHARED_HEAD.pt"
        has_shared_file = shared_path.is_file()
        state_path = checkpoint_path / "TRAIN_STATE.json"
        metadata: CheckpointMetadata | None = None
        if state_path.exists():
            if not state_path.is_file():
                raise PoolError(f"{checkpoint_path}: TRAIN_STATE.json is not a file")
            raw_state = _load_json_file(state_path, f"{checkpoint_path} TRAIN_STATE.json")
            metadata = _parse_train_state_fields(
                raw_state, f"{checkpoint_path} TRAIN_STATE.json"
            )
            if metadata.shared_head and not has_shared_file:
                raise PoolError(
                    f"{checkpoint_path}: TRAIN_STATE.json declares shared_head=true "
                    "but SHARED_HEAD.pt is missing"
                )
            if not metadata.shared_head and has_shared_file:
                raise PoolError(
                    f"{checkpoint_path}: SHARED_HEAD.pt is present but TRAIN_STATE.json "
                    "declares has_shared_head=false"
                )
        return CheckpointInfo(
            kind="dir",
            path=checkpoint_path.resolve(),
            metadata=metadata,
            has_policy=True,
            has_shared_head_file=has_shared_file,
        )
    if checkpoint_path.is_file() and checkpoint_path.suffix.lower() == ".npz":
        raw_meta = read_npz_metadata(checkpoint_path)
        metadata = _parse_npz_metadata_fields(raw_meta, f"{checkpoint_path} metadata")
        return CheckpointInfo(
            kind="npz",
            path=checkpoint_path.resolve(),
            metadata=metadata,
            has_policy=True,
            has_shared_head_file=metadata.shared_head,
        )
    raise PoolError(
        f"unsupported checkpoint path (expected a directory with POLICY.pt or a .npz file): "
        f"{checkpoint_path}"
    )


# ---------------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------------
@dataclass
class EntryValidation:
    """Validation result for one manifest entry."""

    id: str
    path: str
    resolved_path: str
    weight: float
    elo: float
    tag: str
    source: str
    exists: bool
    kind: str
    mode: str | None
    metadata: dict[str, Any] | None
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": self.path,
            "resolved_path": self.resolved_path,
            "weight": self.weight,
            "elo": self.elo,
            "tag": self.tag,
            "source": self.source,
            "exists": self.exists,
            "kind": self.kind,
            "mode": self.mode,
            "metadata": self.metadata,
            "errors": list(self.errors),
            "ok": not self.errors,
        }


@dataclass
class ValidationReport:
    """Validation result for a whole ``pool.json`` manifest."""

    pool_path: str
    version: int | None
    mode: str | None
    active_mode: str | None
    entries: list[EntryValidation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and all(entry.ok for entry in self.entries)

    def all_errors(self) -> list[str]:
        out = list(self.errors)
        for entry in self.entries:
            for error in entry.errors:
                out.append(f"entry '{entry.id}': {error}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "pool": self.pool_path,
            "version": self.version,
            "mode": self.mode,
            "active_mode": self.active_mode,
            "entry_count": len(self.entries),
            "errors": list(self.errors),
            "entries": [entry.to_dict() for entry in self.entries],
        }


def _parse_entry_common(
    raw: Mapping[str, Any], label: str, *, default_id: str = ""
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not isinstance(raw, Mapping):
        return (
            {
                "id": default_id,
                "path": "",
                "weight": DEFAULT_WEIGHT,
                "elo": DEFAULT_ELO,
                "tag": "",
                "source": "",
                "topology": None,
            },
            [f"{label}: entry must be a JSON object"],
        )

    id_raw = raw.get("id")
    if not isinstance(id_raw, str) or not id_raw.strip():
        errors.append("id must be a non-empty string")
        entry_id = default_id
    else:
        entry_id = id_raw.strip()

    path_raw = raw.get("path")
    if not isinstance(path_raw, str) or not path_raw.strip():
        errors.append("path must be a non-empty string")
        entry_path = ""
    else:
        entry_path = path_raw.strip()

    weight = DEFAULT_WEIGHT
    if "weight" in raw:
        value = raw["weight"]
        if not _is_number(value) or not math.isfinite(float(value)):
            errors.append(f"weight must be a finite number, got {value!r}")
        elif float(value) < 0.0:
            errors.append(f"weight must be >= 0, got {value!r}")
        else:
            weight = float(value)

    elo = DEFAULT_ELO
    if "elo" in raw:
        value = raw["elo"]
        if not _is_number(value) or not math.isfinite(float(value)):
            errors.append(f"elo must be a finite number, got {value!r}")
        else:
            elo = float(value)

    tag = ""
    if "tag" in raw:
        value = raw["tag"]
        if not isinstance(value, str):
            errors.append(f"tag must be a string, got {value!r}")
        else:
            tag = value

    source = ""
    if "source" in raw:
        value = raw["source"]
        if not isinstance(value, str):
            errors.append(f"source must be a string, got {value!r}")
        else:
            source = value

    topology = raw.get("topology")
    if topology is not None and not isinstance(topology, Mapping):
        errors.append("topology must be a JSON object when present")
        topology = None

    return (
        {
            "id": entry_id,
            "path": entry_path,
            "weight": weight,
            "elo": elo,
            "tag": tag,
            "source": source,
            "topology": dict(topology) if isinstance(topology, Mapping) else None,
        },
        errors,
    )


def _inspect_manifest_entry(
    raw: Any,
    index: int,
    pool_abs: Path,
    manifest_mode: str | None,
    active_mode: str | None,
) -> EntryValidation:
    placeholder = f"<entry {index}>"
    parsed, errors = _parse_entry_common(raw, f"entry {index}", default_id=placeholder)
    entry_id = parsed["id"] or placeholder
    raw_path = parsed["path"]
    resolved_path = ""
    exists = False
    kind = "missing"
    entry_mode: str | None = None
    metadata_dict: dict[str, Any] | None = None

    if raw_path:
        resolved = resolve_entry_path(pool_abs, raw_path)
        resolved_path = str(resolved)
        exists = resolved.exists()
        if not exists:
            errors.append(f"path does not exist: {resolved}")
        else:
            try:
                info = inspect_checkpoint(resolved)
                kind = info.kind
                if info.metadata is not None:
                    metadata_dict = info.metadata.to_dict()
                    entry_mode = info.metadata.mode
                    if entry_mode and manifest_mode and entry_mode != manifest_mode:
                        errors.append(
                            f"entry mode '{entry_mode}' does not match manifest mode "
                            f"'{manifest_mode}'"
                        )
                    if entry_mode and active_mode and entry_mode != active_mode:
                        errors.append(
                            f"entry mode '{entry_mode}' does not match active mode "
                            f"'{active_mode}'"
                        )
                    if manifest_mode is not None:
                        expected = obs_dim_for_mode(manifest_mode)
                        if info.metadata.obs_dim != expected:
                            errors.append(
                                f"obs_dim {info.metadata.obs_dim} does not match manifest "
                                f"mode '{manifest_mode}' (expected {expected})"
                            )
                    if active_mode is not None:
                        expected = obs_dim_for_mode(active_mode)
                        if info.metadata.obs_dim != expected:
                            errors.append(
                                f"obs_dim {info.metadata.obs_dim} does not match active "
                                f"mode '{active_mode}' (expected {expected})"
                            )
            except PoolError as exc:
                errors.append(str(exc))
                if resolved.is_dir():
                    kind = "dir"
                elif resolved.suffix.lower() == ".npz":
                    kind = "npz"
                else:
                    kind = "unknown"

    return EntryValidation(
        id=entry_id,
        path=raw_path,
        resolved_path=resolved_path,
        weight=parsed["weight"],
        elo=parsed["elo"],
        tag=parsed["tag"],
        source=parsed["source"],
        exists=exists,
        kind=kind,
        mode=entry_mode,
        metadata=metadata_dict,
        errors=errors,
    )


def _validate_manifest_object(
    pool_abs: Path,
    manifest: Any,
    active_mode: str | None = None,
) -> ValidationReport:
    errors: list[str] = []
    active_norm: str | None = None
    if active_mode is not None:
        try:
            active_norm = normalize_mode(active_mode, "--active-mode", required=True)
        except PoolError as exc:
            errors.append(str(exc))

    if not isinstance(manifest, Mapping):
        return ValidationReport(
            pool_path=str(pool_abs),
            version=None,
            mode=None,
            active_mode=active_norm if active_norm is not None else active_mode,
            entries=[],
            errors=errors + ["manifest root must be a JSON object"],
        )

    version: int | None = None
    version_raw = manifest.get("version")
    if not _is_int(version_raw) or int(version_raw) != MANIFEST_VERSION:
        errors.append(f"manifest version must be {MANIFEST_VERSION}, got {version_raw!r}")
    else:
        version = int(version_raw)

    mode_norm: str | None = None
    if "mode" not in manifest:
        errors.append("manifest missing required field 'mode'")
    else:
        try:
            mode_norm = normalize_mode(manifest.get("mode"), "manifest", required=True)
        except PoolError as exc:
            errors.append(str(exc))

    if mode_norm is not None and active_norm is not None and mode_norm != active_norm:
        errors.append(
            f"manifest mode '{mode_norm}' does not match active mode '{active_norm}'"
        )

    entries_raw = manifest.get("entries")
    if not isinstance(entries_raw, list):
        errors.append("manifest field 'entries' must be a list")
        entries_raw = []

    entry_validations: list[EntryValidation] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(entries_raw):
        validation = _inspect_manifest_entry(
            raw, index, pool_abs, mode_norm, active_norm
        )
        if validation.id and validation.id != f"<entry {index}>":
            if validation.id in seen_ids:
                validation.errors.insert(0, f"duplicate entry id '{validation.id}'")
            else:
                seen_ids.add(validation.id)
        entry_validations.append(validation)

    return ValidationReport(
        pool_path=str(pool_abs),
        version=version,
        mode=mode_norm,
        active_mode=active_norm if active_norm is not None else active_mode,
        entries=entry_validations,
        errors=errors,
    )


def validate_manifest(
    pool_path: str | os.PathLike[str],
    active_mode: str | None = None,
    *,
    manifest: Mapping[str, Any] | None = None,
) -> ValidationReport:
    """Validate a ``pool.json`` manifest and all referenced checkpoints."""
    pool_abs = Path(pool_path).resolve()
    if manifest is None:
        try:
            manifest = load_manifest(pool_abs)
        except PoolError as exc:
            return ValidationReport(
                pool_path=str(pool_abs),
                version=None,
                mode=None,
                active_mode=active_mode,
                entries=[],
                errors=[str(exc)],
            )
    return _validate_manifest_object(pool_abs, manifest, active_mode)


def format_validation_report(report: ValidationReport) -> str:
    lines = [f"Pool: {report.pool_path}"]
    mode_line = f"Mode: {report.mode or '<invalid>'}"
    if report.active_mode is not None:
        mode_line += f" (active: {report.active_mode})"
    lines.append(mode_line)
    lines.append(f"Version: {report.version if report.version is not None else '<invalid>'}")
    lines.append(f"Entries: {len(report.entries)}")
    for entry in report.entries:
        status = "OK" if entry.ok else "FAIL"
        line = (
            f"  [{status}] {entry.id}  kind={entry.kind}  path={entry.path}  "
            f"weight={entry.weight:g}  elo={entry.elo:g}"
        )
        if entry.mode:
            line += f"  mode={entry.mode}"
        if entry.metadata:
            line += (
                f"  obs_dim={entry.metadata.get('obs_dim')}  "
                f"layers={entry.metadata.get('policy_layer_sizes')}"
            )
        lines.append(line)
        for error in entry.errors:
            lines.append(f"         error: {error}")
    for error in report.errors:
        lines.append(f"ERROR: {error}")
    error_count = len(report.all_errors())
    if report.ok:
        lines.append(f"Result: OK ({len(report.entries)}/{len(report.entries)} entries valid)")
    else:
        lines.append(f"Result: FAILED ({error_count} error(s))")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry specs / ELO helpers / discovery
# ---------------------------------------------------------------------------
def parse_entry_spec(spec: str) -> dict[str, Any]:
    """Parse ``id=path[:weight[:elo[:tag]]]`` (Windows drive letters supported)."""
    if "=" not in spec:
        raise PoolError(f"invalid entry spec {spec!r}: expected ID=PATH[:WEIGHT[:ELO[:TAG]]]")
    entry_id, rest = spec.split("=", 1)
    entry_id = entry_id.strip()
    if not entry_id:
        raise PoolError(f"invalid entry spec {spec!r}: id is empty")
    fields = _split_entry_fields(rest)
    if not fields or not fields[0].strip():
        raise PoolError(f"invalid entry spec {spec!r}: path is empty")
    if len(fields) > 4:
        raise PoolError(
            f"invalid entry spec {spec!r}: too many ':'-separated fields "
            "(expected ID=PATH[:WEIGHT[:ELO[:TAG]]])"
        )
    path = fields[0].strip()
    weight = DEFAULT_WEIGHT
    elo = DEFAULT_ELO
    tag = ""
    if len(fields) >= 2 and fields[1].strip():
        weight = _parse_float_arg(fields[1].strip(), f"weight in entry spec {spec!r}")
        if weight < 0.0:
            raise PoolError(f"weight in entry spec {spec!r} must be >= 0")
    if len(fields) >= 3 and fields[2].strip():
        elo = _parse_float_arg(fields[2].strip(), f"elo in entry spec {spec!r}")
    if len(fields) >= 4:
        tag = fields[3]
    return {"id": entry_id, "path": path, "weight": weight, "elo": elo, "tag": tag}


def parse_entries_value(value: str, *, allow_specs: bool = True) -> list[dict[str, Any]]:
    """Parse ``--entries`` / ``--entries-json``: inline JSON, JSON file or specs."""
    text = value.strip()
    if not text:
        return []
    if text.startswith("[") or text.startswith("{"):
        data = json_loads_strict(text, "entries JSON")
    elif Path(text).is_file():
        data = _load_json_file(Path(text), "entries JSON")
    elif allow_specs:
        specs = [part.strip() for part in text.split(",") if part.strip()]
        return [parse_entry_spec(spec) for spec in specs]
    else:
        raise PoolError(f"entries JSON is not inline JSON or an existing file: {value!r}")

    if isinstance(data, dict):
        if "entries" in data:
            items = data["entries"]
            if not isinstance(items, list):
                raise PoolError("entries JSON object field 'entries' must be a list")
        elif "id" in data or "path" in data:
            items = [data]
        else:
            raise PoolError(
                "entries JSON object must contain an 'entries' list or be a single entry"
            )
    elif isinstance(data, list):
        items = data
    else:
        raise PoolError("entries JSON must be an array or object")

    result: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if isinstance(item, str):
            result.append(parse_entry_spec(item))
        elif isinstance(item, Mapping):
            result.append(dict(item))
        else:
            raise PoolError(f"entries JSON item {index} must be an object or entry spec string")
    return result


def _extract_elo_from_ratings(ratings: Any, mode: str | None) -> float | None:
    if not isinstance(ratings, Mapping):
        return None
    if mode is not None and mode in ratings:
        value = _finite_float(ratings[mode])
        if value is not None:
            return value
    for key in sorted(ratings.keys(), key=str):
        value = _finite_float(ratings[key])
        if value is not None:
            return value
    return None


def _read_stats_json(directory: Path) -> dict[str, Any] | None:
    stats_path = directory / "STATS.json"
    if not stats_path.is_file():
        return None
    try:
        data = _load_json_file(stats_path, "STATS.json")
    except PoolError:
        return None
    return data if isinstance(data, dict) else None


def read_checkpoint_elo(checkpoint_path: Path, mode: str | None = None) -> float | None:
    """Read ELO from ``STATS.json`` (``skill_ratings``) or ``SKILL_RATINGS.json``."""
    path = Path(checkpoint_path)
    if path.is_dir():
        stats = _read_stats_json(path)
        if stats is not None:
            elo = _extract_elo_from_ratings(stats.get("skill_ratings"), mode)
            if elo is not None:
                return elo
        ratings_path = path / "SKILL_RATINGS.json"
        if ratings_path.is_file():
            try:
                ratings = _load_json_file(ratings_path, "SKILL_RATINGS.json")
            except PoolError:
                ratings = None
            elo = _extract_elo_from_ratings(ratings, mode)
            if elo is not None:
                return elo
        for name in ("EVAL_REPORT.json", "eval_report.json", "GUARD_EVAL.json"):
            report_path = path / name
            if not report_path.is_file():
                continue
            try:
                report = _load_json_file(report_path, name)
            except PoolError:
                continue
            if isinstance(report, Mapping):
                elo = _finite_float(report.get("elo"))
                if elo is not None:
                    return elo
    return None


@dataclass
class DiscoveredCheckpoint:
    """Checkpoint found by recursive auto-discovery."""

    path: Path
    kind: str
    relative_path: str
    metadata: CheckpointMetadata | None


def discover_checkpoints(
    root: str | os.PathLike[str], warnings: list[str] | None = None
) -> list[DiscoveredCheckpoint]:
    """Recursively find checkpoint dirs (POLICY.pt+TRAIN_STATE.json) and valid .npz."""
    root_path = Path(root).resolve()
    if not root_path.exists() or not root_path.is_dir():
        raise PoolError(f"--from-runs path is not a directory: {root_path}")
    found: list[DiscoveredCheckpoint] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        current = Path(dirpath)
        dirnames[:] = sorted(name for name in dirnames if name not in _JUNK_DIR_NAMES)
        if "POLICY.pt" in filenames:
            dirnames[:] = []  # do not descend into a checkpoint directory
            if "TRAIN_STATE.json" not in filenames:
                if warnings is not None:
                    warnings.append(
                        f"skipped {current}: POLICY.pt without TRAIN_STATE.json"
                    )
                continue
            try:
                info = inspect_checkpoint(current)
            except PoolError as exc:
                if warnings is not None:
                    warnings.append(f"skipped {current}: {exc}")
                continue
            rel = current.relative_to(root_path).as_posix()
            if rel == ".":
                rel = current.name
            found.append(DiscoveredCheckpoint(current, "dir", rel, info.metadata))
            continue
        for name in sorted(filenames):
            if not name.lower().endswith(".npz"):
                continue
            file_path = current / name
            try:
                info = inspect_checkpoint(file_path)
            except PoolError as exc:
                if warnings is not None:
                    warnings.append(f"skipped {file_path}: {exc}")
                continue
            rel = file_path.relative_to(root_path).as_posix()
            found.append(DiscoveredCheckpoint(file_path, "npz", rel, info.metadata))
    found.sort(key=lambda item: item.relative_path)
    return found


def _derive_discovered_id(checkpoint: DiscoveredCheckpoint) -> str:
    rel_path = Path(checkpoint.relative_path)
    if checkpoint.kind == "npz":
        parts = list(rel_path.parts)
        stem = Path(parts[-1]).stem
        if stem.lower() == "policy" and len(parts) > 1:
            parts = parts[:-1]
        else:
            parts = [*parts[:-1], stem]
    else:
        parts = list(rel_path.parts)
    return _slugify("_".join(parts))


# ---------------------------------------------------------------------------
# build / add / list
# ---------------------------------------------------------------------------
def build_pool(
    pool_path: str | os.PathLike[str],
    *,
    mode: str | None = None,
    entries: Sequence[Mapping[str, Any] | str] | None = None,
    from_runs: Sequence[str | os.PathLike[str]] | None = None,
    force: bool = False,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Create a new ``pool.json`` manifest (atomic) from explicit/discovered entries."""
    pool_abs = Path(pool_path).resolve()
    if pool_abs.exists():
        if pool_abs.is_dir():
            raise PoolError(f"pool path is a directory: {pool_abs}")
        if not force:
            raise PoolError(
                f"pool manifest already exists: {pool_abs} (use --force to overwrite)"
            )

    prepared: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    seen_paths: dict[str, str] = {}
    detected_modes: set[str] = set()

    for index, raw in enumerate(entries or [], start=1):
        if isinstance(raw, str):
            raw = parse_entry_spec(raw)
        if not isinstance(raw, Mapping):
            raise PoolError(f"explicit entry #{index} must be an object or ID=PATH spec")
        parsed, errors = _parse_entry_common(raw, f"explicit entry #{index}")
        if errors:
            raise PoolError(f"invalid explicit entry #{index}: " + "; ".join(errors))
        if parsed["id"] in used_ids:
            raise PoolError(f"duplicate explicit entry id '{parsed['id']}'")
        resolved = resolve_cli_path(pool_abs.parent, parsed["path"])
        try:
            info = inspect_checkpoint(resolved)
        except PoolError as exc:
            raise PoolError(f"entry '{parsed['id']}': {exc}") from exc
        key = _path_key(resolved)
        if key in seen_paths:
            if warnings is not None:
                warnings.append(
                    f"skipped explicit entry '{parsed['id']}': path already included as "
                    f"'{seen_paths[key]}' ({resolved})"
                )
            continue
        used_ids.add(parsed["id"])
        seen_paths[key] = parsed["id"]
        if info.metadata is not None and info.metadata.mode:
            detected_modes.add(info.metadata.mode)
        prepared.append(
            {
                "id": parsed["id"],
                "resolved_path": resolved,
                "info": info,
                "weight": parsed["weight"],
                "elo": parsed["elo"],
                "tag": parsed["tag"],
                "source": parsed["source"],
                "explicit_topology": parsed["topology"],
            }
        )

    for runs_root in from_runs or []:
        root = Path(runs_root).resolve()
        if not root.exists() or not root.is_dir():
            raise PoolError(f"--from-runs path is not a directory: {root}")
        for discovered in discover_checkpoints(root, warnings=warnings):
            key = _path_key(discovered.path)
            if key in seen_paths:
                if warnings is not None:
                    warnings.append(
                        f"skipped discovered {discovered.path}: already included as "
                        f"'{seen_paths[key]}'"
                    )
                continue
            base_id = _derive_discovered_id(discovered)
            entry_id = _unique_id(base_id, used_ids)
            parts = Path(discovered.relative_path).parts
            if len(parts) > 1:
                tag = parts[0]
            else:
                tag = "bc" if discovered.kind == "npz" else "checkpoint"
            meta = discovered.metadata
            elo = read_checkpoint_elo(
                discovered.path, meta.mode if meta is not None else None
            )
            if elo is None:
                elo = DEFAULT_ELO
            used_ids.add(entry_id)
            seen_paths[key] = entry_id
            if meta is not None and meta.mode:
                detected_modes.add(meta.mode)
            prepared.append(
                {
                    "id": entry_id,
                    "resolved_path": discovered.path,
                    "info": CheckpointInfo(
                        kind=discovered.kind,
                        path=discovered.path,
                        metadata=meta,
                        has_policy=True,
                        has_shared_head_file=bool(meta.shared_head) if meta else False,
                    ),
                    "weight": DEFAULT_WEIGHT,
                    "elo": float(elo),
                    "tag": tag,
                    "source": discovered.relative_path,
                    "explicit_topology": None,
                }
            )

    if not prepared:
        raise PoolError(
            "no pool entries: provide --entry/--entries or --from-runs with "
            "discoverable checkpoints"
        )

    if mode is not None:
        manifest_mode = normalize_mode(mode, "--mode", required=True)
        assert manifest_mode is not None
    else:
        if len(detected_modes) > 1:
            raise PoolError(
                f"cannot infer mode: checkpoints report conflicting modes "
                f"{sorted(detected_modes)}; pass --mode"
            )
        manifest_mode = next(iter(detected_modes)) if detected_modes else DEFAULT_MODE

    expected_obs = obs_dim_for_mode(manifest_mode)
    manifest_entries: list[dict[str, Any]] = []
    for item in prepared:
        meta: CheckpointMetadata | None = item["info"].metadata
        if meta is not None:
            if meta.mode and meta.mode != manifest_mode:
                raise PoolError(
                    f"entry '{item['id']}': entry mode '{meta.mode}' does not match "
                    f"manifest mode '{manifest_mode}'"
                )
            if meta.obs_dim != expected_obs:
                raise PoolError(
                    f"entry '{item['id']}': obs_dim {meta.obs_dim} does not match manifest "
                    f"mode '{manifest_mode}' (expected {expected_obs})"
                )
        entry: dict[str, Any] = {
            "id": item["id"],
            "path": make_manifest_path(pool_abs, item["resolved_path"]),
            "weight": float(item["weight"]),
            "elo": float(item["elo"]),
            "tag": item["tag"],
            "source": item["source"],
        }
        if meta is not None:
            entry["topology"] = meta.to_topology_dict()
        elif item["explicit_topology"] is not None:
            entry["topology"] = item["explicit_topology"]
        manifest_entries.append(entry)

    manifest: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "mode": manifest_mode,
        "entries": manifest_entries,
    }
    report = _validate_manifest_object(pool_abs, manifest, None)
    if not report.ok:
        raise PoolError(
            "built manifest failed validation:\n" + "\n".join(report.all_errors())
        )
    save_manifest_atomic(pool_abs, manifest)
    return manifest


def add_entry(
    pool_path: str | os.PathLike[str],
    *,
    entry_id: str,
    entry_path: str,
    weight: float = DEFAULT_WEIGHT,
    elo: float = DEFAULT_ELO,
    tag: str = "",
    source: str = "",
    force: bool = False,
) -> dict[str, Any]:
    """Validate and add (or replace with ``force``) one entry in an existing manifest."""
    pool_abs = Path(pool_path).resolve()
    if not pool_abs.exists():
        raise PoolError(
            f"pool manifest not found: {pool_abs} (create it with build first)"
        )
    if not pool_abs.is_file():
        raise PoolError(f"pool manifest is not a file: {pool_abs}")
    manifest = load_manifest(pool_abs)
    report = _validate_manifest_object(pool_abs, manifest, None)
    if not report.ok:
        raise PoolError(
            "existing pool manifest is invalid:\n" + "\n".join(report.all_errors())
        )
    assert report.mode is not None

    raw = {
        "id": entry_id,
        "path": entry_path,
        "weight": weight,
        "elo": elo,
        "tag": tag,
        "source": source,
    }
    parsed, errors = _parse_entry_common(raw, "new entry")
    if errors:
        raise PoolError("invalid new entry: " + "; ".join(errors))
    resolved = resolve_cli_path(pool_abs.parent, parsed["path"])
    try:
        info = inspect_checkpoint(resolved)
    except PoolError as exc:
        raise PoolError(f"entry '{parsed['id']}': {exc}") from exc
    meta = info.metadata
    if meta is not None:
        if meta.mode and meta.mode != report.mode:
            raise PoolError(
                f"entry '{parsed['id']}': entry mode '{meta.mode}' does not match "
                f"manifest mode '{report.mode}'"
            )
        expected = obs_dim_for_mode(report.mode)
        if meta.obs_dim != expected:
            raise PoolError(
                f"entry '{parsed['id']}': obs_dim {meta.obs_dim} does not match manifest "
                f"mode '{report.mode}' (expected {expected})"
            )

    entries = manifest["entries"]
    existing_index: int | None = None
    for index, existing in enumerate(entries):
        if str(existing.get("id", "")).strip() == parsed["id"]:
            existing_index = index
            break
    if existing_index is not None and not force:
        raise PoolError(
            f"duplicate entry id '{parsed['id']}' in {pool_abs} "
            "(use --force to replace)"
        )

    new_key = _path_key(resolved)
    for index, existing in enumerate(entries):
        if index == existing_index:
            continue
        other_path = resolve_entry_path(pool_abs, str(existing.get("path", "")))
        if _path_key(other_path) == new_key and not force:
            raise PoolError(
                f"path {resolved} is already present in pool as '{existing.get('id')}' "
                "(use --force to add anyway)"
            )

    new_entry: dict[str, Any] = {
        "id": parsed["id"],
        "path": make_manifest_path(pool_abs, resolved),
        "weight": parsed["weight"],
        "elo": parsed["elo"],
        "tag": parsed["tag"],
        "source": parsed["source"],
    }
    if meta is not None:
        new_entry["topology"] = meta.to_topology_dict()

    if existing_index is not None:
        entries[existing_index] = new_entry
    else:
        entries.append(new_entry)

    final_report = _validate_manifest_object(pool_abs, manifest, None)
    if not final_report.ok:
        raise PoolError(
            "updated manifest failed validation:\n"
            + "\n".join(final_report.all_errors())
        )
    save_manifest_atomic(pool_abs, manifest)
    return manifest


def list_entries(pool_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Return a lightweight listing of manifest entries (with existence check)."""
    pool_abs = Path(pool_path).resolve()
    report = validate_manifest(pool_abs)
    if report.errors:
        raise PoolError("invalid pool manifest: " + "; ".join(report.errors))
    entries: list[dict[str, Any]] = []
    for entry in report.entries:
        entries.append(
            {
                "id": entry.id,
                "mode": report.mode,
                "entry_mode": entry.mode,
                "path": entry.path,
                "resolved_path": entry.resolved_path,
                "weight": entry.weight,
                "elo": entry.elo,
                "tag": entry.tag,
                "source": entry.source,
                "exists": entry.exists,
                "kind": entry.kind,
                "ok": entry.ok,
                "errors": list(entry.errors),
            }
        )
    return {
        "pool": str(pool_abs),
        "version": report.version,
        "mode": report.mode,
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# promote: rank run checkpoints and append them to the pool manifest
# ---------------------------------------------------------------------------
@dataclass
class PromoteCandidate:
    """A checkpoint candidate discovered under ``--runs-dir``."""

    id: str
    path: Path
    kind: str
    mode: str | None
    metadata: CheckpointMetadata | None
    run: str
    step: str
    freestyle_score: float | None
    elo: float
    guard_winrate: float | None
    global_steps: int | None
    update: int | None
    tag: str
    source: str
    metrics_source: str = ""
    filter_reasons: list[str] = field(default_factory=list)
    rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "path": str(self.path),
            "kind": self.kind,
            "mode": self.mode,
            "run": self.run,
            "step": self.step,
            "guard_freestyle_score": self.freestyle_score,
            "elo": self.elo,
            "guard_winrate": self.guard_winrate,
            "global_steps": self.global_steps,
            "update": self.update,
            "tag": self.tag,
            "source": self.source,
            "metrics_source": self.metrics_source,
            "passed_filters": not self.filter_reasons,
            "filter_reasons": list(self.filter_reasons),
            "rank": self.rank,
        }


def _read_metrics_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _extract_row_metrics(row: Mapping[str, Any]) -> dict[str, Any]:
    freestyle = _finite_float(row.get("guard_freestyle_score"))
    elo = _finite_float(row.get("elo"))
    winrate = _finite_float(row.get("guard_winrate"))
    gs = row.get("global_steps")
    global_steps = int(gs) if _is_int(gs) and int(gs) >= 0 else None
    upd = row.get("update")
    update = int(upd) if _is_int(upd) and int(upd) >= 0 else None
    return {
        "freestyle_score": freestyle,
        "elo": elo,
        "guard_winrate": winrate,
        "global_steps": global_steps,
        "update": update,
    }


def _merge_metrics_rows(metrics_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "freestyle_score": None,
        "elo": None,
        "guard_winrate": None,
        "global_steps": None,
        "update": None,
    }
    for metrics in metrics_list:
        for key in ("freestyle_score", "elo", "guard_winrate"):
            if metrics.get(key) is not None:
                merged[key] = metrics[key]
        for key in ("global_steps", "update"):
            if metrics.get(key) is not None:
                merged[key] = metrics[key]
    return merged


def _select_metrics_from_rows(
    rows: Sequence[Mapping[str, Any]], target_steps: int | None
) -> tuple[dict[str, Any], str]:
    parsed = [_extract_row_metrics(row) for row in rows]
    empty: dict[str, Any] = {
        "freestyle_score": None,
        "elo": None,
        "guard_winrate": None,
        "global_steps": None,
        "update": None,
    }
    if not parsed:
        return empty, ""
    matched = "latest"
    result = dict(empty)
    if target_steps is not None:
        step_rows = [m for m in parsed if m.get("global_steps") == target_steps]
        if step_rows:
            result = _merge_metrics_rows(step_rows)
            matched = "step"
    has_any = (
        result["freestyle_score"] is not None
        or result["elo"] is not None
        or result["guard_winrate"] is not None
    )
    if not has_any:
        guard_rows = [m for m in parsed if m.get("freestyle_score") is not None]
        if guard_rows:
            result = _merge_metrics_rows(guard_rows)
            matched = "latest"
        else:
            metric_rows = [
                m
                for m in parsed
                if m.get("elo") is not None or m.get("guard_winrate") is not None
            ]
            if metric_rows:
                result = _merge_metrics_rows(metric_rows)
                matched = "latest"
            else:
                return empty, ""
    elif result["elo"] is None:
        elo_rows = [m for m in parsed if m.get("elo") is not None]
        if elo_rows:
            result["elo"] = elo_rows[-1]["elo"]
            if matched == "step":
                matched = "step+latest"
    return result, matched


def _walk_promote_candidates(
    runs_root: Path, skipped: list[dict[str, Any]]
) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(runs_root):
        current = Path(dirpath)
        pruned: list[str] = []
        for name in sorted(dirnames):
            if name in _JUNK_DIR_NAMES:
                continue
            if name == "guard_anchor":
                skipped.append(
                    {
                        "path": str((current / name).resolve()),
                        "reason": "internal guard_anchor checkpoint is excluded",
                    }
                )
                continue
            pruned.append(name)
        dirnames[:] = pruned
        if "POLICY.pt" in filenames:
            dirnames[:] = []
            out.append((current, "dir"))
            continue
        for name in sorted(filenames):
            if name.lower().endswith(".npz"):
                out.append((current / name, "npz"))
    return out


def _derive_promote_step(
    path: Path, kind: str, metadata: CheckpointMetadata | None, stats: Mapping[str, Any] | None
) -> str:
    if metadata is not None and metadata.global_steps is not None:
        return str(metadata.global_steps)
    if kind == "dir":
        if path.name.isdigit():
            return path.name
        if stats is not None:
            gs = stats.get("global_steps")
            if _is_int(gs) and int(gs) >= 0:
                return str(int(gs))
        return path.name
    return path.stem


def _derive_promote_run(
    path: Path, kind: str, runs_root: Path, metrics_path: Path | None
) -> str:
    if metrics_path is not None and metrics_path.parent != runs_root:
        return metrics_path.parent.name
    rel = path.relative_to(runs_root)
    if len(rel.parts) > 1:
        return rel.parts[0]
    if kind == "dir":
        return path.name
    return runs_root.name


def _build_promote_candidate(
    path: Path,
    kind: str,
    runs_root: Path,
    pool_mode: str,
    skipped: list[dict[str, Any]],
    metrics_cache: dict[str, list[dict[str, Any]]],
) -> PromoteCandidate | None:
    try:
        info = inspect_checkpoint(path)
    except PoolError as exc:
        skipped.append({"path": str(path), "reason": str(exc)})
        return None
    meta = info.metadata
    expected_obs = obs_dim_for_mode(pool_mode)
    if meta is not None:
        if meta.mode and meta.mode != pool_mode:
            skipped.append(
                {
                    "path": str(path),
                    "reason": f"mode '{meta.mode}' does not match pool mode '{pool_mode}'",
                }
            )
            return None
        if meta.obs_dim != expected_obs:
            skipped.append(
                {
                    "path": str(path),
                    "reason": (
                        f"obs_dim {meta.obs_dim} does not match pool mode '{pool_mode}' "
                        f"(expected {expected_obs})"
                    ),
                }
            )
            return None

    stats_data: dict[str, Any] | None = None
    if kind == "dir":
        stats_data = _read_stats_json(path)

    target_steps: int | None = None
    if meta is not None and meta.global_steps is not None:
        target_steps = meta.global_steps
    elif stats_data is not None:
        gs = stats_data.get("global_steps")
        if _is_int(gs) and int(gs) >= 0:
            target_steps = int(gs)

    metrics_path: Path | None = None
    search_start = path if kind == "dir" else path.parent
    for ancestor in (search_start, *search_start.parents):
        candidate_metrics = ancestor / "metrics.jsonl"
        if candidate_metrics.is_file():
            metrics_path = candidate_metrics
            break
        if ancestor == runs_root:
            break

    metrics: dict[str, Any] = {
        "freestyle_score": None,
        "elo": None,
        "guard_winrate": None,
        "global_steps": None,
        "update": None,
    }
    metrics_source = ""
    if metrics_path is not None:
        cache_key = str(metrics_path.resolve())
        rows = metrics_cache.get(cache_key)
        if rows is None:
            rows = _read_metrics_rows(metrics_path)
            metrics_cache[cache_key] = rows
        metrics, matched = _select_metrics_from_rows(rows, target_steps)
        if matched:
            metrics_source = f"{metrics_path} ({matched})"

    local_eval: Mapping[str, Any] | None = None
    if kind == "dir":
        for name in ("EVAL_REPORT.json", "eval_report.json", "GUARD_EVAL.json"):
            eval_path = path / name
            if not eval_path.is_file():
                continue
            try:
                data = _load_json_file(eval_path, name)
            except PoolError:
                data = None
            if isinstance(data, Mapping):
                local_eval = data
                metrics_source = (
                    f"{metrics_source}; {eval_path.name}" if metrics_source else eval_path.name
                )
                break

    freestyle: float | None = None
    winrate: float | None = None
    eval_elo: float | None = None
    if local_eval is not None:
        freestyle = _finite_float(local_eval.get("guard_freestyle_score"))
        winrate = _finite_float(local_eval.get("guard_winrate"))
        eval_elo = _finite_float(local_eval.get("elo"))
    if freestyle is None:
        freestyle = metrics.get("freestyle_score")
    if winrate is None:
        winrate = metrics.get("guard_winrate")

    stats_elo: float | None = None
    if stats_data is not None:
        stats_elo = _extract_elo_from_ratings(stats_data.get("skill_ratings"), pool_mode)
    if stats_elo is None:
        stats_elo = read_checkpoint_elo(path, pool_mode)
    elo: float
    if stats_elo is not None:
        elo = float(stats_elo)
        if not metrics_source:
            metrics_source = "STATS.json/SKILL_RATINGS.json"
    elif eval_elo is not None:
        elo = float(eval_elo)
    elif metrics.get("elo") is not None:
        elo = float(metrics["elo"])
    else:
        elo = DEFAULT_ELO

    rel = path.relative_to(runs_root).as_posix()
    step = _derive_promote_step(path, kind, meta, stats_data)
    run = _derive_promote_run(path, kind, runs_root, metrics_path)
    base_id = f"{_slugify(run)}_{_slugify(step)}"
    global_steps = meta.global_steps if meta is not None else None
    if global_steps is None and stats_data is not None:
        gs = stats_data.get("global_steps")
        if _is_int(gs) and int(gs) >= 0:
            global_steps = int(gs)
    update = meta.update if meta is not None else None
    if update is None and stats_data is not None:
        upd = stats_data.get("update")
        if _is_int(upd) and int(upd) >= 0:
            update = int(upd)

    return PromoteCandidate(
        id=base_id,
        path=path.resolve(),
        kind=kind,
        mode=meta.mode if meta is not None else None,
        metadata=meta,
        run=run,
        step=step,
        freestyle_score=freestyle,
        elo=elo,
        guard_winrate=winrate,
        global_steps=global_steps,
        update=update,
        tag=run,
        source=rel,
        metrics_source=metrics_source,
    )


def promote_pool(
    pool_path: str | os.PathLike[str],
    runs_dir: str | os.PathLike[str],
    *,
    top: int | None = None,
    min_freestyle: float | None = None,
    min_elo: float | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Rank checkpoints under ``runs_dir`` and promote the best into ``pool_path``.

    See the module docstring for the exact candidate/metrics/ranking/filter
    criteria.  With ``dry_run=True`` the manifest is not modified.
    """
    if top is not None and (not _is_int(top) or int(top) < 1):
        raise PoolError(f"--top must be an integer >= 1, got {top!r}")
    if min_freestyle is not None and _finite_float(min_freestyle) is None:
        raise PoolError(f"--min-freestyle must be finite, got {min_freestyle!r}")
    if min_elo is not None and _finite_float(min_elo) is None:
        raise PoolError(f"--min-elo must be finite, got {min_elo!r}")

    pool_abs = Path(pool_path).resolve()
    if not pool_abs.exists():
        raise PoolError(
            f"pool manifest not found: {pool_abs} (create it with build first)"
        )
    manifest = load_manifest(pool_abs)
    report = _validate_manifest_object(pool_abs, manifest, None)
    if not report.ok:
        raise PoolError(
            "existing pool manifest is invalid:\n" + "\n".join(report.all_errors())
        )
    assert report.mode is not None
    pool_mode = report.mode

    runs_root = Path(runs_dir).resolve()
    if not runs_root.exists() or not runs_root.is_dir():
        raise PoolError(f"--runs-dir path is not a directory: {runs_root}")

    skipped: list[dict[str, Any]] = []
    metrics_cache: dict[str, list[dict[str, Any]]] = {}
    candidates: list[PromoteCandidate] = []
    for path, kind in _walk_promote_candidates(runs_root, skipped):
        candidate = _build_promote_candidate(
            path, kind, runs_root, pool_mode, skipped, metrics_cache
        )
        if candidate is not None:
            candidates.append(candidate)

    for candidate in candidates:
        reasons: list[str] = []
        if min_freestyle is not None:
            if candidate.freestyle_score is None:
                reasons.append(
                    f"missing guard_freestyle_score (required >= {float(min_freestyle):g})"
                )
            elif candidate.freestyle_score < float(min_freestyle):
                reasons.append(
                    f"guard_freestyle_score {candidate.freestyle_score:g} < "
                    f"{float(min_freestyle):g}"
                )
        if min_elo is not None and candidate.elo < float(min_elo):
            reasons.append(f"elo {candidate.elo:g} < {float(min_elo):g}")
        candidate.filter_reasons = reasons

    candidates.sort(
        key=lambda item: (
            -(item.freestyle_score if item.freestyle_score is not None else -math.inf),
            -item.elo,
            item.id,
        )
    )
    passing = [item for item in candidates if not item.filter_reasons]
    for rank, candidate in enumerate(passing, start=1):
        candidate.rank = rank
    selected = passing[: int(top)] if top is not None else passing

    entries = manifest["entries"]
    existing_by_path: dict[str, str] = {}
    existing_by_id: dict[str, int] = {}
    existing_ids: set[str] = set()
    for index, entry in enumerate(entries):
        entry_id = str(entry.get("id", "")).strip()
        existing_by_id[entry_id] = index
        existing_ids.add(entry_id)
        existing_by_path[
            _path_key(resolve_entry_path(pool_abs, str(entry.get("path", ""))))
        ] = entry_id

    added: list[dict[str, Any]] = []
    already_in_pool: list[dict[str, Any]] = []
    selected_reports: list[dict[str, Any]] = []
    for candidate in selected:
        record = candidate.to_dict()
        key = _path_key(candidate.path)
        if key in existing_by_path:
            record["pool_id"] = existing_by_path[key]
            record["status"] = "already_in_pool"
            already_in_pool.append(record)
            selected_reports.append(record)
            continue
        base_id = candidate.id
        final_id = base_id
        replaced_index: int | None = None
        if final_id in existing_ids:
            if force and final_id in existing_by_id:
                replaced_index = existing_by_id[final_id]
            else:
                suffix = 2
                while f"{base_id}_{suffix}" in existing_ids:
                    suffix += 1
                final_id = f"{base_id}_{suffix}"
        new_entry: dict[str, Any] = {
            "id": final_id,
            "path": make_manifest_path(pool_abs, candidate.path),
            "weight": DEFAULT_WEIGHT,
            "elo": float(candidate.elo),
            "tag": candidate.tag,
            "source": candidate.source,
        }
        if candidate.metadata is not None:
            new_entry["topology"] = candidate.metadata.to_topology_dict()
        status = "replaced" if replaced_index is not None else "added"
        record["pool_id"] = final_id
        record["status"] = f"would_{status}" if dry_run else status
        selected_reports.append(record)
        if not dry_run:
            added_record = dict(new_entry)
            added_record["status"] = status
            added.append(added_record)
            if replaced_index is not None:
                old_entry = entries[replaced_index]
                old_key = _path_key(
                    resolve_entry_path(pool_abs, str(old_entry.get("path", "")))
                )
                existing_by_path.pop(old_key, None)
                entries[replaced_index] = new_entry
                existing_by_id[final_id] = replaced_index
            else:
                entries.append(new_entry)
                existing_by_id[final_id] = len(entries) - 1
        existing_ids.add(final_id)
        existing_by_path[key] = final_id

    if not dry_run and added:
        final_report = _validate_manifest_object(pool_abs, manifest, None)
        if not final_report.ok:
            raise PoolError(
                "updated manifest failed validation:\n"
                + "\n".join(final_report.all_errors())
            )
        save_manifest_atomic(pool_abs, manifest)

    return {
        "dry_run": bool(dry_run),
        "written": bool(not dry_run and added),
        "pool": str(pool_abs),
        "mode": pool_mode,
        "runs_dir": str(runs_root),
        "criteria": {
            "top": top,
            "min_freestyle": min_freestyle,
            "min_elo": min_elo,
        },
        "candidates": [item.to_dict() for item in candidates],
        "selected": selected_reports,
        "added": added,
        "already_in_pool": already_in_pool,
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# Human-readable formatters
# ---------------------------------------------------------------------------
def _format_entry_brief(entry: Mapping[str, Any]) -> str:
    return (
        f"{entry.get('id')}: {entry.get('path')} "
        f"(weight={float(entry.get('weight', DEFAULT_WEIGHT)):g}, "
        f"elo={float(entry.get('elo', DEFAULT_ELO)):g}, tag={entry.get('tag', '')!r})"
    )


def format_listing(data: Mapping[str, Any]) -> str:
    lines = [
        f"Pool: {data['pool']}",
        f"Mode: {data['mode']}",
        f"Entries: {len(data['entries'])}",
    ]
    if data["entries"]:
        lines.append(
            f"{'ID':<24} {'MODE':<6} {'WEIGHT':>7} {'ELO':>9} {'TAG':<16} {'EXISTS':<6} PATH"
        )
        for entry in data["entries"]:
            exists = "yes" if entry["exists"] else "NO"
            lines.append(
                f"{str(entry['id']):<24} {str(entry['mode'] or ''):<6} "
                f"{float(entry['weight']):>7g} {float(entry['elo']):>9.2f} "
                f"{(entry['tag'] or '-'):<16} {exists:<6} {entry['path']}"
            )
    return "\n".join(lines)


def format_promote_report(report: Mapping[str, Any]) -> str:
    criteria = report["criteria"]
    lines = [
        f"Pool: {report['pool']} (mode={report['mode']})",
        f"Runs dir: {report['runs_dir']}",
        "Criteria: "
        f"top={criteria['top'] if criteria['top'] is not None else 'all'}, "
        f"min_freestyle={criteria['min_freestyle'] if criteria['min_freestyle'] is not None else 'none'}, "
        f"min_elo={criteria['min_elo'] if criteria['min_elo'] is not None else 'none'}",
    ]
    passing = [c for c in report["candidates"] if c["passed_filters"]]
    if passing:
        lines.append(
            f"{'RANK':<5} {'ID':<28} {'FREESTYLE':>10} {'ELO':>9} {'WINRATE':>8}  PATH"
        )
        for candidate in passing:
            freestyle = (
                f"{candidate['guard_freestyle_score']:.4f}"
                if candidate["guard_freestyle_score"] is not None
                else "n/a"
            )
            winrate = (
                f"{candidate['guard_winrate']:.4f}"
                if candidate["guard_winrate"] is not None
                else "n/a"
            )
            lines.append(
                f"{candidate['rank']:<5} {candidate['id']:<28} {freestyle:>10} "
                f"{candidate['elo']:>9.2f} {winrate:>8}  {candidate['path']}"
            )
    else:
        lines.append("No candidates passed the criteria.")
    filtered = [c for c in report["candidates"] if not c["passed_filters"]]
    for candidate in filtered:
        lines.append(
            f"  filtered out {candidate['id']}: {'; '.join(candidate['filter_reasons'])}"
        )
    for item in report["skipped"]:
        lines.append(f"  skipped {item['path']}: {item['reason']}")
    for record in report["selected"]:
        status = record.get("status", "selected")
        if status == "already_in_pool":
            lines.append(
                f"  {record['id']}: already in pool as '{record['pool_id']}' (skipped)"
            )
        else:
            lines.append(
                f"  {record['id']}: {status} as '{record['pool_id']}' "
                f"(elo={record['elo']:g})"
            )
    if report["dry_run"]:
        lines.append(
            f"Dry run: {len(report['selected'])} candidate(s) selected; manifest not modified."
        )
    elif report["added"]:
        lines.append(
            f"Promoted {len(report['added'])} candidate(s) into {report['pool']}."
        )
    else:
        lines.append("No candidates added to the pool.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cmd_validate(args: argparse.Namespace) -> int:
    report = validate_manifest(args.pool, active_mode=args.active_mode)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_validation_report(report))
    return 0 if report.ok else 1


def _cmd_build(args: argparse.Namespace) -> int:
    explicit: list[dict[str, Any]] = []
    for spec in args.entry or []:
        explicit.append(parse_entry_spec(spec))
    for value in args.entries or []:
        explicit.extend(parse_entries_value(value, allow_specs=True))
    for value in args.entries_json or []:
        explicit.extend(parse_entries_value(value, allow_specs=False))
    from_runs = [item for group in (args.from_runs or []) for item in group]
    warnings: list[str] = []
    manifest = build_pool(
        args.pool,
        mode=args.mode,
        entries=explicit,
        from_runs=from_runs,
        force=args.force,
        warnings=warnings,
    )
    pool_abs = Path(args.pool).resolve()
    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "pool": str(pool_abs),
                    "manifest": manifest,
                    "warnings": warnings,
                },
                indent=2,
            )
        )
    else:
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        print(f"Wrote pool manifest: {pool_abs}")
        print(f"Mode: {manifest['mode']}")
        print(f"Entries: {len(manifest['entries'])}")
        for entry in manifest["entries"]:
            print(f"  - {_format_entry_brief(entry)}")
    return 0


def _cmd_add(args: argparse.Namespace) -> int:
    manifest = add_entry(
        args.pool,
        entry_id=args.id,
        entry_path=args.path,
        weight=args.weight,
        elo=args.elo,
        tag=args.tag,
        source=args.source,
        force=args.force,
    )
    pool_abs = Path(args.pool).resolve()
    if args.json:
        print(
            json.dumps(
                {"ok": True, "pool": str(pool_abs), "manifest": manifest}, indent=2
            )
        )
    else:
        print(f"Updated pool manifest: {pool_abs}")
        print(f"Mode: {manifest['mode']}")
        print(f"Entries: {len(manifest['entries'])}")
        for entry in manifest["entries"]:
            print(f"  - {_format_entry_brief(entry)}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    data = list_entries(args.pool)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(format_listing(data))
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    report = promote_pool(
        args.pool,
        args.runs_dir,
        top=args.top,
        min_freestyle=args.min_freestyle,
        min_elo=args.min_elo,
        dry_run=args.dry_run,
        force=args.force,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_promote_report(report))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="checkpoint_pool.py",
        description=(
            "Manage and validate the GigaLearn-CUDA external opponent pool manifest "
            "(pool.json, version 1)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_validate = subparsers.add_parser(
        "validate",
        help="Validate a pool manifest and all referenced checkpoints.",
        description=(
            "Validate manifest version/mode/entries, unique ids, finite weight/elo, "
            "path existence, and checkpoint metadata (.pt TRAIN_STATE.json / .npz "
            "metadata). Compares manifest mode, entry metadata mode (when present) "
            "and --active-mode."
        ),
    )
    p_validate.add_argument("--pool", required=True, help="Path to pool.json.")
    p_validate.add_argument(
        "--active-mode",
        default=None,
        help="Active trainer mode (e.g. 1v1, 2v2, 3v3) to compare against.",
    )
    p_validate.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_validate.set_defaults(func=_cmd_validate)

    p_build = subparsers.add_parser(
        "build",
        help="Create a new pool manifest from explicit entries and/or runs.",
        description=(
            "Create a new pool.json manifest (atomic write; fails if the file "
            "exists unless --force). Explicit entries may be given via --entry "
            "ID=PATH[:WEIGHT[:ELO[:TAG]]] (repeatable), --entries (inline JSON, "
            "JSON file, or comma-separated specs) or --entries-json. Auto-discovery "
            "with --from-runs scans for directories with POLICY.pt + TRAIN_STATE.json "
            "and valid policy *.npz bundles, dedupes resolved paths, derives ids from "
            "relative path/step, reads ELO from STATS.json/SKILL_RATINGS.json "
            "(default 1000.0) and tags/sources from directory names."
        ),
    )
    p_build.add_argument("--pool", required=True, help="Path to pool.json to create.")
    p_build.add_argument(
        "--mode",
        default=None,
        help="Manifest mode (1v0|1v1|2v2|3v3); inferred from metadata when omitted.",
    )
    p_build.add_argument(
        "--entry",
        action="append",
        default=[],
        metavar="ID=PATH[:WEIGHT[:ELO[:TAG]]]",
        help="Explicit entry spec (repeatable).",
    )
    p_build.add_argument(
        "--entries",
        action="append",
        default=[],
        metavar="JSON|FILE|SPECS",
        help=(
            "Inline JSON array/object, path to a JSON file, or comma-separated "
            "ID=PATH specs (repeatable)."
        ),
    )
    p_build.add_argument(
        "--entries-json",
        action="append",
        default=[],
        metavar="JSON|FILE",
        help="Inline JSON array/object or path to a JSON file (repeatable).",
    )
    p_build.add_argument(
        "--from-runs",
        action="append",
        nargs="+",
        default=[],
        metavar="DIR",
        help="Directory (or directories) to scan recursively for checkpoints.",
    )
    p_build.add_argument(
        "--force", action="store_true", help="Overwrite an existing pool manifest."
    )
    p_build.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_build.set_defaults(func=_cmd_build)

    p_add = subparsers.add_parser(
        "add",
        help="Validate and add one checkpoint entry to an existing manifest.",
        description=(
            "Validate one checkpoint entry and update the pool manifest atomically. "
            "Duplicate ids (or duplicate paths) are rejected unless --force is given "
            "(with --force, a duplicate id replaces the existing entry)."
        ),
    )
    p_add.add_argument("--pool", required=True, help="Path to existing pool.json.")
    p_add.add_argument("--id", required=True, help="Unique non-empty entry id.")
    p_add.add_argument(
        "--path",
        required=True,
        help="Checkpoint directory (POLICY.pt) or policy .npz path.",
    )
    p_add.add_argument(
        "--weight", type=float, default=DEFAULT_WEIGHT, help="Sampling weight (>= 0)."
    )
    p_add.add_argument(
        "--elo", type=float, default=DEFAULT_ELO, help="Entry ELO rating (finite)."
    )
    p_add.add_argument("--tag", default="", help="Optional tag.")
    p_add.add_argument("--source", default="", help="Optional source description.")
    p_add.add_argument(
        "--force", action="store_true", help="Replace an entry with the same id."
    )
    p_add.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_add.set_defaults(func=_cmd_add)

    p_list = subparsers.add_parser(
        "list", help="List entries in a pool manifest."
    )
    p_list.add_argument("--pool", required=True, help="Path to pool.json.")
    p_list.add_argument("--json", action="store_true", help="Emit JSON listing.")
    p_list.set_defaults(func=_cmd_list)

    p_promote = subparsers.add_parser(
        "promote",
        help="Rank run checkpoints by guard_freestyle_score/ELO and add them to a pool.",
        description=(
            "Rank checkpoints under --runs-dir by guard_freestyle_score then elo, "
            "filter with --min-freestyle/--min-elo, select the top N, and append "
            "them to the pool manifest with ids <run>_<step> (unless --dry-run). "
            "Metrics come from the nearest metrics.jsonl (row matching checkpoint "
            "global_steps when possible, else latest guard row), STATS.json / "
            "SKILL_RATINGS.json ELO and optional EVAL_REPORT.json. Missing ELO "
            "defaults to 1000.0; missing freestyle ranks last."
        ),
    )
    p_promote.add_argument("--pool", required=True, help="Path to existing pool.json.")
    p_promote.add_argument(
        "--runs-dir", required=True, help="Training runs directory to scan recursively."
    )
    p_promote.add_argument(
        "--top",
        type=int,
        default=None,
        help="Maximum number of candidates to promote (default: all passing).",
    )
    p_promote.add_argument(
        "--min-freestyle",
        type=float,
        default=None,
        help="Require finite guard_freestyle_score >= F.",
    )
    p_promote.add_argument(
        "--min-elo", type=float, default=None, help="Require elo >= E."
    )
    p_promote.add_argument(
        "--dry-run",
        action="store_true",
        help="Report ranked candidates without modifying the manifest.",
    )
    p_promote.add_argument(
        "--force",
        action="store_true",
        help="Replace a colliding id instead of appending a numeric suffix.",
    )
    p_promote.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_promote.set_defaults(func=_cmd_promote)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except PoolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
