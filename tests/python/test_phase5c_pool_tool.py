"""Tests for Phase 5C W3-pool-tool: tools/checkpoint_pool.py."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
TOOL = TOOLS_DIR / "checkpoint_pool.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import checkpoint_pool as cp  # noqa: E402

MODE_CARS = {"1v0": 1, "1v1": 2, "2v2": 4, "3v3": 6}


# ---------------------------------------------------------------------------
# Synthetic checkpoint fixtures (stdlib only)
# ---------------------------------------------------------------------------
def _obs_dim(mode: str) -> int:
    return 51 + 19 * MODE_CARS[mode]


def _npy_uint8(payload: bytes) -> bytes:
    header = f"{{'descr': '|u1', 'fortran_order': False, 'shape': ({len(payload)},), }}"
    pad = (64 - ((10 + len(header) + 1) % 64)) % 64
    header_bytes = (header + " " * pad + "\n").encode("latin1")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_bytes)) + header_bytes + payload


def _npz_metadata(mode: str | None = "1v1", **overrides: Any) -> dict[str, Any]:
    obs_dim = _obs_dim(mode) if mode is not None else 89
    meta: dict[str, Any] = {
        "format": "gigalearn-cuda-policy-npz",
        "version": 1,
        "obs_dim": obs_dim,
        "num_actions": 90,
        "policy_layer_sizes": [64, 64],
        "activation": "silu",
        "layer_norm": True,
        "residual": True,
        "shared_head": False,
        "shared_head_layers": [],
        "mode": mode,
    }
    meta.update(overrides)
    return meta


def _write_policy_npz(
    path: Path,
    metadata: dict[str, Any] | None = None,
    *,
    raw_metadata: bytes | None = None,
    metadata_compress: int = zipfile.ZIP_STORED,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if raw_metadata is None:
        meta = _npz_metadata() if metadata is None else metadata
        raw_metadata = json.dumps(meta, sort_keys=True).encode("utf-8")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(
            "metadata.npy",
            _npy_uint8(raw_metadata),
            compress_type=metadata_compress,
        )
        zf.writestr("policy.0.weight.npy", _npy_uint8(b"\x00" * 8))
    return path


def _write_train_state_dir(
    directory: Path,
    *,
    mode: str = "1v1",
    obs_dim: int | None = None,
    num_actions: int = 90,
    layers: tuple[int, ...] = (64, 64),
    activation: str = "silu",
    layer_norm: bool = True,
    residual: bool = True,
    shared_head: bool = False,
    shared_head_layers: tuple[int, ...] = (),
    global_steps: int = 1000,
    update: int = 10,
    write_policy: bool = True,
    write_shared_head: bool | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if write_policy:
        (directory / "POLICY.pt").write_bytes(b"dummy-policy-bytes")
    if write_shared_head is None:
        write_shared_head = shared_head
    if write_shared_head:
        (directory / "SHARED_HEAD.pt").write_bytes(b"dummy-shared-head-bytes")
    state: dict[str, Any] = {
        "update": update,
        "global_steps": global_steps,
        "env_steps": global_steps * 2,
        "total_touches": 0,
        "total_goals": 0,
        "mode": mode,
        "obs_dim": _obs_dim(mode) if obs_dim is None else obs_dim,
        "num_actions": num_actions,
        "hidden_dim": layers[0],
        "layers": len(layers),
        "policy_layer_sizes": list(layers),
        "critic_layer_sizes": [128, 128],
        "activation": activation,
        "optim": "adamw",
        "add_layer_norm": layer_norm,
        "residual": residual,
        "has_shared_head": shared_head,
        "shared_head_layers": list(shared_head_layers),
        "normalize_obs": False,
        "normalize_rewards": False,
    }
    if extra:
        state.update(extra)
    (directory / "TRAIN_STATE.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8"
    )
    return directory


def _write_manifest(pool: Path, manifest: Any) -> Path:
    pool.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(manifest, str):
        pool.write_text(manifest, encoding="utf-8")
    else:
        pool.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return pool


def _run_cli(*args: Any, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), *[str(a) for a in args]],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )


def _validate_cli(pool: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return _run_cli("validate", "--pool", pool, *extra)


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------
def test_validate_ok_pt_and_npz(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    _write_policy_npz(pool_dir / "bc" / "policy.npz")
    _write_train_state_dir(pool_dir / "ckpt_1000", mode="1v1", global_steps=1000)
    version_only = pool_dir / "versions" / "500"
    version_only.mkdir(parents=True)
    (version_only / "POLICY.pt").write_bytes(b"dummy")
    _write_train_state_dir(
        pool_dir / "shared",
        mode="1v1",
        shared_head=True,
        shared_head_layers=(32,),
    )
    pool = _write_manifest(
        pool_dir / "pool.json",
        {
            "version": 1,
            "mode": "1v1",
            "entries": [
                {
                    "id": "bc_stage1",
                    "path": "bc/policy.npz",
                    "weight": 2.0,
                    "elo": 1050.0,
                    "tag": "bc",
                    "source": "stage1",
                },
                {
                    "id": "ckpt_1000",
                    "path": "ckpt_1000",
                    "weight": 1.0,
                    "elo": 1100.0,
                    "tag": "s2",
                    "source": "run",
                },
                {"id": "version_only", "path": "versions/500"},
                {"id": "shared", "path": "shared", "weight": 0.5, "elo": 1000.0},
            ],
        },
    )

    result = _validate_cli(pool, "--active-mode", "1v1", "--json")
    assert result.returncode == 0, result.stderr + result.stdout
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["version"] == 1
    assert data["mode"] == "1v1"
    assert data["active_mode"] == "1v1"
    assert data["entry_count"] == 4
    by_id = {entry["id"]: entry for entry in data["entries"]}
    assert by_id["bc_stage1"]["kind"] == "npz"
    assert by_id["bc_stage1"]["exists"] is True
    assert by_id["bc_stage1"]["mode"] == "1v1"
    assert by_id["bc_stage1"]["metadata"]["obs_dim"] == 89
    assert by_id["bc_stage1"]["metadata"]["activation"] == "silu"
    assert by_id["ckpt_1000"]["kind"] == "dir"
    assert by_id["ckpt_1000"]["metadata"]["global_steps"] == 1000
    assert by_id["ckpt_1000"]["metadata"]["policy_layer_sizes"] == [64, 64]
    assert by_id["version_only"]["kind"] == "dir"
    assert by_id["version_only"]["metadata"] is None
    assert by_id["shared"]["metadata"]["shared_head"] is True
    assert by_id["shared"]["metadata"]["shared_head_layers"] == [32]

    human = _validate_cli(pool)
    assert human.returncode == 0
    assert "Result: OK" in human.stdout
    assert "bc_stage1" in human.stdout

    report = cp.validate_manifest(pool, active_mode="1v1")
    assert report.ok
    assert len(report.entries) == 4
    assert cp.load_manifest(pool)["mode"] == "1v1"


def test_validate_mode_mismatch(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    _write_train_state_dir(pool_dir / "ckpt_1v1", mode="1v1")
    _write_train_state_dir(pool_dir / "ckpt_2v2", mode="2v2")
    _write_policy_npz(pool_dir / "bc_2v2.npz", _npz_metadata("2v2"))
    _write_policy_npz(pool_dir / "bc_nomode_2v2.npz", _npz_metadata(None, obs_dim=127))

    # Manifest mode 1v1 vs active mode 2v2.
    pool_ok = _write_manifest(
        pool_dir / "pool_ok.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "ckpt", "path": "ckpt_1v1"}]},
    )
    result = _validate_cli(pool_ok, "--active-mode", "2v2", "--json")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert data["ok"] is False
    assert any("does not match active mode '2v2'" in err for err in data["errors"])

    # Entry TRAIN_STATE mode 2v2 in a 1v1 manifest.
    pool_bad_dir = _write_manifest(
        pool_dir / "pool_bad_dir.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "bad", "path": "ckpt_2v2"}]},
    )
    result = _validate_cli(pool_bad_dir, "--json")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert data["ok"] is False
    errors = data["entries"][0]["errors"]
    assert any("entry mode '2v2' does not match manifest mode '1v1'" in err for err in errors)
    assert any("does not match active mode" not in err for err in errors)

    # Entry metadata mode 2v2 vs --active-mode 1v1 (manifest mode 1v1 too).
    result = _validate_cli(pool_bad_dir, "--active-mode", "1v1", "--json")
    data = json.loads(result.stdout)
    assert result.returncode != 0
    assert any(
        "entry mode '2v2' does not match active mode '1v1'" in err
        for err in data["entries"][0]["errors"]
    )

    # Entry npz metadata mode 2v2 in a 1v1 manifest.
    pool_bad_npz = _write_manifest(
        pool_dir / "pool_bad_npz.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "bc", "path": "bc_2v2.npz"}]},
    )
    result = _validate_cli(pool_bad_npz, "--json")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert any("entry mode '2v2'" in err for err in data["entries"][0]["errors"])

    # Entry npz without mode but with obs_dim for 2v2 in a 1v1 manifest.
    pool_bad_obs = _write_manifest(
        pool_dir / "pool_bad_obs.json",
        {
            "version": 1,
            "mode": "1v1",
            "entries": [{"id": "bc", "path": "bc_nomode_2v2.npz"}],
        },
    )
    result = _validate_cli(pool_bad_obs, "--json")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert any("obs_dim 127 does not match manifest mode '1v1'" in err for err in data["entries"][0]["errors"])

    # Invalid --active-mode is reported as an error.
    result = _validate_cli(pool_ok, "--active-mode", "4v4", "--json")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert any("unsupported mode '4v4'" in err for err in data["errors"])


def test_validate_bad_schema(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    _write_train_state_dir(pool_dir / "ckpt", mode="1v1")

    bad_cases: list[tuple[str, Any, str]] = [
        (
            "version.json",
            {"version": 2, "mode": "1v1", "entries": []},
            "manifest version must be 1",
        ),
        (
            "no_mode.json",
            {"version": 1, "entries": []},
            "missing required field 'mode'",
        ),
        (
            "bad_mode.json",
            {"version": 1, "mode": "4v4", "entries": []},
            "unsupported mode",
        ),
        (
            "entries_not_list.json",
            {"version": 1, "mode": "1v1", "entries": {"id": "x"}},
            "'entries' must be a list",
        ),
        (
            "dup_id.json",
            {
                "version": 1,
                "mode": "1v1",
                "entries": [
                    {"id": "same", "path": "ckpt"},
                    {"id": "same", "path": "ckpt"},
                ],
            },
            "duplicate entry id 'same'",
        ),
        (
            "empty_id.json",
            {
                "version": 1,
                "mode": "1v1",
                "entries": [{"id": "   ", "path": "ckpt"}],
            },
            "id must be a non-empty string",
        ),
        (
            "neg_weight.json",
            {
                "version": 1,
                "mode": "1v1",
                "entries": [{"id": "a", "path": "ckpt", "weight": -0.5}],
            },
            "weight must be >= 0",
        ),
        (
            "neg_elo.json",
            {
                "version": 1,
                "mode": "1v1",
                "entries": [{"id": "a", "path": "ckpt", "elo": -10.0}],
            },
            None,  # negative ELO is allowed; only non-finite is rejected
        ),
        (
            "nan_elo.json",
            '{"version": 1, "mode": "1v1", "entries": '
            '[{"id": "a", "path": "ckpt", "elo": NaN}]}',
            "invalid JSON",
        ),
        (
            "bad_weight_type.json",
            {
                "version": 1,
                "mode": "1v1",
                "entries": [{"id": "a", "path": "ckpt", "weight": "1.0"}],
            },
            "weight must be a finite number",
        ),
    ]

    for filename, payload, expected_substring in bad_cases:
        pool = _write_manifest(pool_dir / filename, payload)
        report = cp.validate_manifest(pool)
        if expected_substring is None:
            assert report.ok, f"{filename}: {report.all_errors()}"
            continue
        assert not report.ok, filename
        combined = " | ".join(report.all_errors())
        assert expected_substring in combined, f"{filename}: {combined}"
        result = _validate_cli(pool)
        assert result.returncode != 0, filename
        assert "Result: FAILED" in result.stdout or "error:" in result.stderr

    # Non-finite elo (1e999 parses to inf) via direct object.
    pool = _write_manifest(
        pool_dir / "inf_elo.json",
        '{"version": 1, "mode": "1v1", "entries": '
        '[{"id": "a", "path": "ckpt", "elo": 1e999}]}',
    )
    result = _validate_cli(pool, "--json")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert any("elo must be a finite number" in err for err in data["entries"][0]["errors"])


def test_validate_missing_path_and_bad_checkpoints(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()

    # Missing manifest.
    result = _validate_cli(pool_dir / "missing.json", "--json")
    assert result.returncode != 0
    data = json.loads(result.stdout)
    assert data["ok"] is False
    assert any("pool manifest not found" in err for err in data["errors"])

    # Missing entry path.
    pool = _write_manifest(
        pool_dir / "missing_entry.json",
        {
            "version": 1,
            "mode": "1v1",
            "entries": [{"id": "ghost", "path": "does_not_exist"}],
        },
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("path does not exist" in err for err in report.entries[0].errors)

    # Directory without POLICY.pt.
    no_policy = pool_dir / "no_policy"
    no_policy.mkdir()
    (no_policy / "TRAIN_STATE.json").write_text("{}", encoding="utf-8")
    pool = _write_manifest(
        pool_dir / "no_policy.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "n", "path": "no_policy"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("requires POLICY.pt" in err for err in report.entries[0].errors)

    # TRAIN_STATE declares shared head but SHARED_HEAD.pt is missing.
    missing_shared = _write_train_state_dir(
        pool_dir / "missing_shared",
        shared_head=True,
        shared_head_layers=(32,),
        write_shared_head=False,
    )
    pool = _write_manifest(
        pool_dir / "missing_shared.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "s", "path": "missing_shared"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("SHARED_HEAD.pt is missing" in err for err in report.entries[0].errors)

    # SHARED_HEAD.pt present while TRAIN_STATE says has_shared_head=false.
    extra_shared = _write_train_state_dir(
        pool_dir / "extra_shared",
        shared_head=False,
        write_shared_head=True,
    )
    pool = _write_manifest(
        pool_dir / "extra_shared.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "s", "path": "extra_shared"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("has_shared_head=false" in err for err in report.entries[0].errors)

    # Bad TRAIN_STATE (wrong activation / missing fields).
    bad_state = _write_train_state_dir(
        pool_dir / "bad_state", activation="bogus", extra={"num_actions": 12}
    )
    pool = _write_manifest(
        pool_dir / "bad_state.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "b", "path": "bad_state"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    joined = " ".join(report.entries[0].errors)
    assert "unsupported activation" in joined
    assert "num_actions must be 90" in joined

    # npz: not a zip.
    not_zip = pool_dir / "not_zip.npz"
    not_zip.write_bytes(b"definitely not a zip")
    pool = _write_manifest(
        pool_dir / "not_zip.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "z", "path": "not_zip.npz"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("not a valid .npz/ZIP archive" in err for err in report.entries[0].errors)

    # npz: compressed metadata entry.
    compressed = _write_policy_npz(
        pool_dir / "compressed.npz",
        _npz_metadata("1v1"),
        metadata_compress=zipfile.ZIP_DEFLATED,
    )
    pool = _write_manifest(
        pool_dir / "compressed.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "z", "path": "compressed.npz"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("must be uncompressed" in err for err in report.entries[0].errors)

    # npz: wrong format.
    wrong_format = _write_policy_npz(
        pool_dir / "wrong_format.npz", _npz_metadata("1v1", format="other-format")
    )
    pool = _write_manifest(
        pool_dir / "wrong_format.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "z", "path": "wrong_format.npz"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("unexpected metadata format" in err for err in report.entries[0].errors)

    # npz: missing required fields.
    missing_field = _write_policy_npz(
        pool_dir / "missing_field.npz",
        {"format": "gigalearn-cuda-policy-npz", "version": 1, "obs_dim": 89},
    )
    pool = _write_manifest(
        pool_dir / "missing_field.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "z", "path": "missing_field.npz"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    joined = " ".join(report.entries[0].errors)
    assert "missing required field 'num_actions'" in joined
    assert "missing required field 'policy_layer_sizes'" in joined

    # npz: invalid UTF-8 metadata.
    bad_utf8 = _write_policy_npz(pool_dir / "bad_utf8.npz", raw_metadata=b"\xff\xfe\x00")
    pool = _write_manifest(
        pool_dir / "bad_utf8.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "z", "path": "bad_utf8.npz"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("not valid UTF-8" in err for err in report.entries[0].errors)

    # npz: shared_head must be a boolean.
    bad_shared = _write_policy_npz(
        pool_dir / "bad_shared.npz",
        _npz_metadata("1v1", shared_head="yes"),
    )
    pool = _write_manifest(
        pool_dir / "bad_shared.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "z", "path": "bad_shared.npz"}]},
    )
    report = cp.validate_manifest(pool)
    assert not report.ok
    assert any("shared_head must be a boolean" in err for err in report.entries[0].errors)

    # npz: shared_head=true without shared_head_layers is accepted (optional in npz).
    shared_npz = _write_policy_npz(
        pool_dir / "shared_npz.npz",
        {
            key: value
            for key, value in _npz_metadata("1v1", shared_head=True).items()
            if key != "shared_head_layers"
        },
    )
    pool = _write_manifest(
        pool_dir / "shared_npz.json",
        {"version": 1, "mode": "1v1", "entries": [{"id": "z", "path": shared_npz.name}]},
    )
    report = cp.validate_manifest(pool)
    assert report.ok, report.all_errors()


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def _make_runs_tree(tmp_path: Path) -> Path:
    runs = tmp_path / "runs"

    v1000 = _write_train_state_dir(
        runs / "stage2_1v1" / "versions" / "1000",
        mode="1v1",
        global_steps=1000,
        update=10,
    )
    (v1000 / "STATS.json").write_text(
        json.dumps(
            {
                "global_steps": 1000,
                "update": 10,
                "skill_ratings": {"1v1": 1125.5},
            }
        ),
        encoding="utf-8",
    )

    v2000 = _write_train_state_dir(
        runs / "stage2_1v1" / "versions" / "2000",
        mode="1v1",
        global_steps=2000,
        update=20,
    )
    (v2000 / "STATS.json").write_text(
        json.dumps(
            {
                "global_steps": 2000,
                "update": 20,
                "skill_ratings": {"1v1": 1150.0},
            }
        ),
        encoding="utf-8",
    )

    _write_policy_npz(runs / "bc_stage1" / "policy.npz", _npz_metadata("1v1"))

    best = _write_train_state_dir(
        runs / "run_with_shared" / "best",
        mode="1v1",
        global_steps=1500,
        update=15,
        shared_head=True,
        shared_head_layers=(32,),
    )
    (best / "SKILL_RATINGS.json").write_text(
        json.dumps({"1v1": 1200.0}), encoding="utf-8"
    )

    # Broken npz and POLICY.pt without TRAIN_STATE.json -> skipped with warnings.
    bad_dir = runs / "broken"
    bad_dir.mkdir(parents=True)
    (bad_dir / "bad.npz").write_bytes(b"not a zip")
    nostate = runs / "nostate"
    nostate.mkdir(parents=True)
    (nostate / "POLICY.pt").write_bytes(b"dummy")
    return runs


def test_build_from_runs_discovers_dedupes_and_reads_elo(tmp_path: Path) -> None:
    runs = _make_runs_tree(tmp_path)
    pool = tmp_path / "pool" / "pool.json"
    warnings: list[str] = []

    manifest = cp.build_pool(pool, mode="1v1", from_runs=[runs], warnings=warnings)
    assert pool.is_file()
    assert manifest["version"] == 1
    assert manifest["mode"] == "1v1"
    ids = [entry["id"] for entry in manifest["entries"]]
    assert len(ids) == len(set(ids)) == 4
    by_id = {entry["id"]: entry for entry in manifest["entries"]}

    assert "bc_stage1" in by_id
    assert "run_with_shared_best" in by_id
    assert "stage2_1v1_versions_1000" in by_id
    assert "stage2_1v1_versions_2000" in by_id

    assert by_id["bc_stage1"]["elo"] == 1000.0
    assert by_id["bc_stage1"]["weight"] == 1.0
    assert by_id["bc_stage1"]["tag"] == "bc_stage1"
    assert by_id["bc_stage1"]["source"] == "bc_stage1/policy.npz"
    assert by_id["bc_stage1"]["topology"]["obs_dim"] == 89

    assert by_id["run_with_shared_best"]["elo"] == 1200.0
    assert by_id["run_with_shared_best"]["tag"] == "run_with_shared"
    assert by_id["run_with_shared_best"]["source"] == "run_with_shared/best"
    assert by_id["run_with_shared_best"]["topology"]["shared_head"] is True

    assert by_id["stage2_1v1_versions_1000"]["elo"] == 1125.5
    assert by_id["stage2_1v1_versions_2000"]["elo"] == 1150.0
    assert by_id["stage2_1v1_versions_2000"]["tag"] == "stage2_1v1"
    assert (
        by_id["stage2_1v1_versions_2000"]["source"]
        == "stage2_1v1/versions/2000"
    )
    # Paths are stored relative to the manifest directory.
    assert not Path(by_id["stage2_1v1_versions_2000"]["path"]).is_absolute()
    assert by_id["stage2_1v1_versions_2000"]["path"].startswith("../runs/")

    assert any("bad.npz" in warning for warning in warnings)
    assert any("POLICY.pt without TRAIN_STATE.json" in warning for warning in warnings)

    report = cp.validate_manifest(pool, active_mode="1v1")
    assert report.ok, report.all_errors()

    # Re-running build without --force fails and leaves the manifest untouched.
    original = pool.read_bytes()
    with pytest.raises(cp.PoolError, match="already exists"):
        cp.build_pool(pool, mode="1v1", from_runs=[runs])
    assert pool.read_bytes() == original

    # CLI build with --force overwrites; mode can be inferred from metadata.
    result = _run_cli("build", "--pool", pool, "--from-runs", runs, "--force", "--json")
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["ok"] is True
    assert data["manifest"]["mode"] == "1v1"
    assert len(data["manifest"]["entries"]) == 4


def test_build_dedupes_same_resolved_path(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    ckpt = _write_train_state_dir(runs / "run1" / "versions" / "1000", global_steps=1000)
    pool = tmp_path / "pool" / "pool.json"
    warnings: list[str] = []

    manifest = cp.build_pool(
        pool,
        mode="1v1",
        entries=[
            {"id": "explicit_first", "path": str(ckpt), "weight": 0.5, "elo": 1111.0},
            {"id": "explicit_dup", "path": str(ckpt)},
        ],
        from_runs=[runs],
        warnings=warnings,
    )
    assert [entry["id"] for entry in manifest["entries"]] == ["explicit_first"]
    assert manifest["entries"][0]["weight"] == 0.5
    assert manifest["entries"][0]["elo"] == 1111.0
    assert any("already included as 'explicit_first'" in w for w in warnings)
    assert cp.validate_manifest(pool).ok


def test_build_explicit_entries_and_cli(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    npz = _write_policy_npz(pool_dir / "bc" / "policy.npz", _npz_metadata("1v1"))
    ckpt = _write_train_state_dir(pool_dir / "ckpt", mode="1v1")

    # Windows drive letters must survive the colon-separated entry spec.
    parsed = cp.parse_entry_spec(f"bc={npz}:0.25:1234.5:bc_tag")
    assert parsed["id"] == "bc"
    assert parsed["path"] == str(npz)
    assert parsed["weight"] == 0.25
    assert parsed["elo"] == 1234.5
    assert parsed["tag"] == "bc_tag"

    pool = pool_dir / "pool.json"
    result = _run_cli(
        "build",
        "--pool",
        pool,
        "--mode",
        "1v1",
        "--entry",
        f"bc={npz}:0.25:1234.5:bc_tag",
        "--entry",
        f"ckpt={ckpt}",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    entries = {entry["id"]: entry for entry in data["manifest"]["entries"]}
    assert set(entries) == {"bc", "ckpt"}
    assert entries["bc"]["weight"] == 0.25
    assert entries["bc"]["elo"] == 1234.5
    assert entries["bc"]["tag"] == "bc_tag"
    assert entries["ckpt"]["weight"] == 1.0
    assert entries["ckpt"]["elo"] == 1000.0
    assert cp.validate_manifest(pool).ok

    # --entries accepts inline JSON and JSON files.
    entries_file = tmp_path / "entries.json"
    entries_file.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "id": "from_file",
                        "path": str(npz),
                        "weight": 2.0,
                        "elo": 1400.0,
                        "tag": "file",
                        "source": "json_file",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pool2 = pool_dir / "pool2.json"
    result = _run_cli(
        "build",
        "--pool",
        pool2,
        "--mode",
        "1v1",
        "--entries-json",
        str(entries_file),
        "--json",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert len(data["manifest"]["entries"]) == 1
    assert data["manifest"]["entries"][0]["id"] == "from_file"
    assert data["manifest"]["entries"][0]["elo"] == 1400.0

    pool3 = pool_dir / "pool3.json"
    inline_json = json.dumps(
        [{"id": "inline", "path": str(ckpt), "weight": 0.1, "elo": 999.0}]
    )
    result = _run_cli(
        "build", "--pool", pool3, "--mode", "1v1", "--entries", inline_json, "--json"
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["manifest"]["entries"][0]["id"] == "inline"
    assert data["manifest"]["entries"][0]["weight"] == 0.1

    # Bad entry specs fail cleanly.
    bad = _run_cli("build", "--pool", pool_dir / "bad.json", "--mode", "1v1", "--entry", "no_equals")
    assert bad.returncode != 0
    assert "error:" in bad.stderr
    bad = _run_cli(
        "build", "--pool", pool_dir / "bad2.json", "--mode", "1v1", "--entry", f"x={ckpt}:-1"
    )
    assert bad.returncode != 0
    assert ">= 0" in bad.stderr


def test_build_conflicting_modes_and_duplicate_ids(tmp_path: Path) -> None:
    dir1 = _write_train_state_dir(tmp_path / "a" / "ckpt", mode="1v1")
    dir2 = _write_train_state_dir(tmp_path / "b" / "ckpt", mode="2v2")

    with pytest.raises(cp.PoolError, match="conflicting modes"):
        cp.build_pool(
            tmp_path / "conflict.json",
            entries=[{"id": "a", "path": str(dir1)}, {"id": "b", "path": str(dir2)}],
        )
    assert not (tmp_path / "conflict.json").exists()

    with pytest.raises(cp.PoolError, match="does not match manifest mode"):
        cp.build_pool(
            tmp_path / "mismatch.json",
            mode="1v1",
            entries=[{"id": "b", "path": str(dir2)}],
        )
    assert not (tmp_path / "mismatch.json").exists()

    with pytest.raises(cp.PoolError, match="duplicate explicit entry id"):
        cp.build_pool(
            tmp_path / "dup.json",
            mode="1v1",
            entries=[{"id": "same", "path": str(dir1)}, {"id": "same", "path": str(dir1)}],
        )

    with pytest.raises(cp.PoolError, match="no pool entries"):
        cp.build_pool(tmp_path / "empty.json", mode="1v1")


# ---------------------------------------------------------------------------
# add / list
# ---------------------------------------------------------------------------
def test_add_list_force_and_atomic(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    ckpt = _write_train_state_dir(pool_dir / "ckpt", mode="1v1")
    npz = _write_policy_npz(pool_dir / "bc" / "policy.npz", _npz_metadata("1v1"))
    npz2 = _write_policy_npz(pool_dir / "bc2" / "policy.npz", _npz_metadata("1v1"))
    npz_2v2 = _write_policy_npz(pool_dir / "bc_2v2.npz", _npz_metadata("2v2"))
    pool = pool_dir / "pool.json"
    cp.build_pool(pool, mode="1v1", entries=[{"id": "ckpt", "path": str(ckpt)}])

    # add via CLI
    result = _run_cli(
        "add",
        "--pool",
        pool,
        "--id",
        "bc2",
        "--path",
        str(npz),
        "--weight",
        "0.75",
        "--elo",
        "1300",
        "--tag",
        "bc",
        "--source",
        "manual",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    entries = {entry["id"]: entry for entry in data["manifest"]["entries"]}
    assert set(entries) == {"ckpt", "bc2"}
    assert entries["bc2"]["weight"] == 0.75
    assert entries["bc2"]["elo"] == 1300.0
    assert entries["bc2"]["tag"] == "bc"
    assert entries["bc2"]["source"] == "manual"
    assert cp.validate_manifest(pool, active_mode="1v1").ok

    # list --json and human output
    result = _run_cli("list", "--pool", pool, "--json")
    assert result.returncode == 0, result.stderr
    listing = json.loads(result.stdout)
    assert listing["mode"] == "1v1"
    assert len(listing["entries"]) == 2
    by_id = {entry["id"]: entry for entry in listing["entries"]}
    assert by_id["bc2"]["exists"] is True
    assert by_id["bc2"]["mode"] == "1v1"
    assert by_id["bc2"]["weight"] == 0.75
    assert by_id["bc2"]["elo"] == 1300.0
    assert by_id["bc2"]["tag"] == "bc"
    assert by_id["ckpt"]["exists"] is True
    human = _run_cli("list", "--pool", pool)
    assert human.returncode == 0
    assert "bc2" in human.stdout
    assert "yes" in human.stdout

    before = pool.read_bytes()

    # duplicate id rejected without --force
    result = _run_cli(
        "add", "--pool", pool, "--id", "bc2", "--path", str(npz2), "--elo", "1500"
    )
    assert result.returncode != 0
    assert "duplicate entry id 'bc2'" in result.stderr
    assert pool.read_bytes() == before

    # duplicate path under a new id rejected without --force
    result = _run_cli("add", "--pool", pool, "--id", "bc_alias", "--path", str(npz))
    assert result.returncode != 0
    assert "already present in pool as 'bc2'" in result.stderr
    assert pool.read_bytes() == before

    # duplicate id with --force replaces the entry in place
    result = _run_cli(
        "add",
        "--pool",
        pool,
        "--id",
        "bc2",
        "--path",
        str(npz2),
        "--weight",
        "0.5",
        "--elo",
        "1500",
        "--tag",
        "bc2",
        "--force",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    entries = data["manifest"]["entries"]
    assert [entry["id"] for entry in entries] == ["ckpt", "bc2"]
    assert entries[1]["elo"] == 1500.0
    assert entries[1]["weight"] == 0.5
    assert entries[1]["path"] == "bc2/policy.npz"

    # missing path / mode mismatch leave manifest unchanged
    before = pool.read_bytes()
    result = _run_cli("add", "--pool", pool, "--id", "ghost", "--path", str(pool_dir / "nope"))
    assert result.returncode != 0
    assert "does not exist" in result.stderr
    assert pool.read_bytes() == before

    result = _run_cli("add", "--pool", pool, "--id", "wrong", "--path", str(npz_2v2))
    assert result.returncode != 0
    assert "does not match manifest mode '1v1'" in result.stderr
    assert pool.read_bytes() == before

    result = _run_cli("add", "--pool", pool, "--id", "neg", "--path", str(npz), "--weight", "-1")
    assert result.returncode != 0
    assert "weight must be >= 0" in result.stderr
    assert pool.read_bytes() == before

    # No leftover temp files from atomic writes.
    leftovers = [p.name for p in pool_dir.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


# ---------------------------------------------------------------------------
# promote
# ---------------------------------------------------------------------------
def _make_promote_runs(tmp_path: Path) -> tuple[Path, Path]:
    runs = tmp_path / "runs"

    run_a = runs / "run_a"
    _write_train_state_dir(
        run_a / "versions" / "1000", mode="1v1", global_steps=1000, update=10
    )
    (run_a / "versions" / "1000" / "STATS.json").write_text(
        json.dumps({"global_steps": 1000, "update": 10, "skill_ratings": {"1v1": 1180.0}}),
        encoding="utf-8",
    )
    _write_train_state_dir(
        run_a / "versions" / "2000", mode="1v1", global_steps=2000, update=20
    )
    (run_a / "versions" / "2000" / "STATS.json").write_text(
        json.dumps({"global_steps": 2000, "update": 20, "skill_ratings": {"1v1": 1250.0}}),
        encoding="utf-8",
    )
    guard_anchor = run_a / "guard_anchor"
    guard_anchor.mkdir(parents=True)
    (guard_anchor / "POLICY.pt").write_bytes(b"anchor")
    (run_a / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"update": 5, "global_steps": 500, "elo": 1100.0}),
                json.dumps(
                    {
                        "update": 10,
                        "global_steps": 1000,
                        "elo": 1180.0,
                        "guard_winrate": 0.5,
                        "guard_freestyle_score": 2.5,
                    }
                ),
                json.dumps(
                    {
                        "update": 20,
                        "global_steps": 2000,
                        "elo": 1250.0,
                        "guard_winrate": 0.6,
                        "guard_freestyle_score": 4.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    run_b = runs / "run_b"
    best = _write_train_state_dir(
        run_b / "best", mode="1v1", global_steps=500, update=5
    )
    (best / "SKILL_RATINGS.json").write_text(
        json.dumps({"1v1": 1300.0}), encoding="utf-8"
    )
    (run_b / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "update": 5,
                        "global_steps": 500,
                        "elo": 1300.0,
                        "guard_winrate": 0.65,
                        "guard_freestyle_score": 4.0,
                    }
                ),
                json.dumps({"update": 6, "global_steps": 600, "elo": 1290.0}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # No metrics -> freestyle missing, default ELO 1000.
    _write_train_state_dir(
        runs / "run_c" / "versions" / "300", mode="1v1", global_steps=300, update=3
    )

    # Incompatible mode -> skipped.
    _write_train_state_dir(
        runs / "run_d" / "versions" / "400", mode="2v2", global_steps=400, update=4
    )

    # Valid npz without metrics -> freestyle missing, default ELO 1000.
    _write_policy_npz(runs / "run_e" / "bc" / "policy.npz", _npz_metadata("1v1"))

    # Eval report supplies freestyle/winrate/elo when metrics.jsonl is absent.
    run_f = _write_train_state_dir(
        runs / "run_f" / "versions" / "700", mode="1v1", global_steps=700, update=7
    )
    (run_f / "EVAL_REPORT.json").write_text(
        json.dumps(
            {
                "guard_freestyle_score": 3.5,
                "guard_winrate": 0.55,
                "elo": 1210.0,
            }
        ),
        encoding="utf-8",
    )

    pool_dir = tmp_path / "pool"
    base_npz = _write_policy_npz(pool_dir / "base" / "policy.npz", _npz_metadata("1v1"))
    pool = pool_dir / "pool.json"
    cp.build_pool(
        pool,
        mode="1v1",
        entries=[
            {"id": "base_bc", "path": str(base_npz), "weight": 1.0, "elo": 1000.0}
        ],
    )
    return pool, runs


def test_promote_ranking_filters_dry_run_and_add(tmp_path: Path) -> None:
    pool, runs = _make_promote_runs(tmp_path)
    before = pool.read_bytes()

    # Dry-run with min_freestyle and top: ranks by freestyle then elo.
    result = _run_cli(
        "promote",
        "--pool",
        pool,
        "--runs-dir",
        runs,
        "--top",
        "3",
        "--min-freestyle",
        "3.0",
        "--dry-run",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["dry_run"] is True
    assert report["written"] is False
    assert [c["id"] for c in report["selected"]] == [
        "run_b_500",
        "run_a_2000",
        "run_f_700",
    ]
    assert [c["rank"] for c in report["selected"]] == [1, 2, 3]
    selected = {c["id"]: c for c in report["selected"]}
    assert selected["run_b_500"]["guard_freestyle_score"] == 4.0
    assert selected["run_b_500"]["elo"] == 1300.0
    assert selected["run_b_500"]["guard_winrate"] == 0.65
    assert selected["run_b_500"]["source"] == "run_b/best"
    assert selected["run_a_2000"]["guard_freestyle_score"] == 4.0
    assert selected["run_a_2000"]["elo"] == 1250.0
    assert selected["run_f_700"]["guard_freestyle_score"] == 3.5
    assert selected["run_f_700"]["elo"] == 1210.0
    assert report["added"] == []
    assert pool.read_bytes() == before

    # Filtered out candidates carry reasons; incompatible/guard_anchor are skipped.
    filtered = {
        c["id"]: c["filter_reasons"]
        for c in report["candidates"]
        if not c["passed_filters"]
    }
    assert "run_a_1000" in filtered
    assert any("2.5" in reason for reason in filtered["run_a_1000"])
    assert any("missing guard_freestyle_score" in reason for reason in filtered["run_c_300"])
    assert any("missing guard_freestyle_score" in reason for reason in filtered["run_e_policy"])
    skipped_text = " | ".join(item["reason"] for item in report["skipped"])
    assert "guard_anchor" in skipped_text
    assert "does not match pool mode '1v1'" in skipped_text
    assert any("run_d" in item["path"] for item in report["skipped"])

    # Without filters, all compatible candidates are ranked (missing freestyle last).
    result = _run_cli(
        "promote", "--pool", pool, "--runs-dir", runs, "--dry-run", "--json"
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    ranked_ids = [c["id"] for c in report["selected"]]
    assert ranked_ids[:4] == [
        "run_b_500",
        "run_a_2000",
        "run_f_700",
        "run_a_1000",
    ]
    assert set(ranked_ids) == {
        "run_b_500",
        "run_a_2000",
        "run_f_700",
        "run_a_1000",
        "run_c_300",
        "run_e_policy",
    }
    assert ranked_ids[-2:] == ["run_c_300", "run_e_policy"]
    assert report["selected"][-1]["guard_freestyle_score"] is None
    assert pool.read_bytes() == before

    # Both filters combine.
    result = _run_cli(
        "promote",
        "--pool",
        pool,
        "--runs-dir",
        runs,
        "--min-freestyle",
        "4.0",
        "--min-elo",
        "1260",
        "--dry-run",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert [c["id"] for c in report["selected"]] == ["run_b_500"]

    # Human dry-run output.
    human = _run_cli(
        "promote",
        "--pool",
        pool,
        "--runs-dir",
        runs,
        "--top",
        "2",
        "--min-freestyle",
        "3.0",
        "--dry-run",
    )
    assert human.returncode == 0
    assert "Dry run" in human.stdout
    assert "run_b_500" in human.stdout

    # Actual promote appends the top 2 passing candidates.
    result = _run_cli(
        "promote",
        "--pool",
        pool,
        "--runs-dir",
        runs,
        "--top",
        "2",
        "--min-freestyle",
        "3.0",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["dry_run"] is False
    assert report["written"] is True
    assert [entry["id"] for entry in report["added"]] == ["run_b_500", "run_a_2000"]
    assert report["added"][0]["elo"] == 1300.0
    assert report["added"][0]["tag"] == "run_b"
    assert report["added"][0]["source"] == "run_b/best"
    assert report["added"][1]["tag"] == "run_a"
    assert report["added"][1]["source"] == "run_a/versions/2000"

    manifest = cp.load_manifest(pool)
    ids = [entry["id"] for entry in manifest["entries"]]
    assert ids == ["base_bc", "run_b_500", "run_a_2000"]
    assert cp.validate_manifest(pool, active_mode="1v1").ok
    added_by_id = {entry["id"]: entry for entry in manifest["entries"]}
    assert added_by_id["run_b_500"]["path"].startswith("../runs/")
    assert added_by_id["run_b_500"]["topology"]["obs_dim"] == 89
    assert added_by_id["run_b_500"]["weight"] == 1.0

    # Re-running promote skips already-promoted paths (idempotent).
    before_rerun = pool.read_bytes()
    result = _run_cli(
        "promote",
        "--pool",
        pool,
        "--runs-dir",
        runs,
        "--top",
        "2",
        "--min-freestyle",
        "3.0",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["added"] == []
    assert report["written"] is False
    assert {c["pool_id"] for c in report["already_in_pool"]} == {
        "run_b_500",
        "run_a_2000",
    }
    assert pool.read_bytes() == before_rerun
    assert len(cp.load_manifest(pool)["entries"]) == 3


def test_promote_id_collision_suffix_and_force(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    base = _write_policy_npz(pool_dir / "base" / "policy.npz", _npz_metadata("1v1"))
    other = _write_policy_npz(pool_dir / "other" / "policy.npz", _npz_metadata("1v1"))
    runs = tmp_path / "runs"
    run_b = runs / "run_b"
    _write_train_state_dir(run_b / "best", mode="1v1", global_steps=500, update=5)
    (run_b / "metrics.jsonl").write_text(
        json.dumps(
            {
                "update": 5,
                "global_steps": 500,
                "elo": 1300.0,
                "guard_winrate": 0.65,
                "guard_freestyle_score": 4.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    pool = pool_dir / "pool.json"
    cp.build_pool(
        pool,
        mode="1v1",
        entries=[
            {"id": "run_b_500", "path": str(base)},
            {"id": "other", "path": str(other)},
        ],
    )

    # Collision without --force appends a numeric suffix.
    report = cp.promote_pool(pool, runs, top=1)
    assert [entry["id"] for entry in report["added"]] == ["run_b_500_2"]
    ids = [entry["id"] for entry in cp.load_manifest(pool)["entries"]]
    assert ids == ["run_b_500", "other", "run_b_500_2"]

    # With --force, a colliding id replaces the existing entry.
    pool2 = pool_dir / "pool2.json"
    cp.build_pool(
        pool2,
        mode="1v1",
        entries=[
            {"id": "run_b_500", "path": str(base)},
            {"id": "other", "path": str(other)},
        ],
    )
    report = cp.promote_pool(pool2, runs, top=1, force=True)
    assert [entry["id"] for entry in report["added"]] == ["run_b_500"]
    assert report["added"][0]["status"] == "replaced"
    manifest = cp.load_manifest(pool2)
    ids = [entry["id"] for entry in manifest["entries"]]
    assert ids == ["run_b_500", "other"]
    assert manifest["entries"][0]["elo"] == 1300.0
    assert manifest["entries"][0]["path"].startswith("../runs/")
    assert cp.validate_manifest(pool2).ok


def test_promote_errors_and_dry_run_validation(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    base = _write_policy_npz(pool_dir / "base" / "policy.npz", _npz_metadata("1v1"))
    pool = pool_dir / "pool.json"
    cp.build_pool(pool, mode="1v1", entries=[{"id": "base", "path": str(base)}])

    result = _run_cli("promote", "--pool", pool, "--runs-dir", tmp_path / "missing_runs")
    assert result.returncode != 0
    assert "is not a directory" in result.stderr

    result = _run_cli(
        "promote", "--pool", pool, "--runs-dir", tmp_path, "--top", "0"
    )
    assert result.returncode != 0
    assert "--top" in result.stderr

    result = _run_cli(
        "promote", "--pool", tmp_path / "missing_pool.json", "--runs-dir", tmp_path
    )
    assert result.returncode != 0
    assert "pool manifest not found" in result.stderr


# ---------------------------------------------------------------------------
# atomic write / CLI help
# ---------------------------------------------------------------------------
def test_atomic_write_leaves_no_temp_and_preserves_on_failure(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    ckpt = _write_train_state_dir(pool_dir / "ckpt", mode="1v1")
    pool = pool_dir / "pool.json"

    manifest = {
        "version": 1,
        "mode": "1v1",
        "entries": [{"id": "ckpt", "path": "ckpt", "weight": 1.0, "elo": 1000.0}],
    }
    cp.save_manifest_atomic(pool, manifest)
    assert json.loads(pool.read_text(encoding="utf-8")) == manifest
    assert [p.name for p in pool_dir.iterdir() if p.name.endswith(".tmp")] == []

    before = pool.read_bytes()
    # Failed build with --force (invalid path) must not overwrite existing file.
    with pytest.raises(cp.PoolError):
        cp.build_pool(
            pool,
            mode="1v1",
            entries=[{"id": "bad", "path": str(tmp_path / "nope")}],
            force=True,
        )
    assert pool.read_bytes() == before
    assert [p.name for p in pool_dir.iterdir() if p.name.endswith(".tmp")] == []

    # Invalid explicit entry JSON payload does not write anything.
    bad_pool = pool_dir / "new.json"
    result = _run_cli(
        "build",
        "--pool",
        bad_pool,
        "--mode",
        "1v1",
        "--entries",
        "[{not json",
    )
    assert result.returncode != 0
    assert not bad_pool.exists()
    assert [p.name for p in pool_dir.iterdir() if p.name.endswith(".tmp")] == []


def test_cli_help_for_all_subcommands() -> None:
    result = _run_cli("--help")
    assert result.returncode == 0
    for sub in ("validate", "build", "add", "list", "promote"):
        assert sub in result.stdout
        sub_result = _run_cli(sub, "--help")
        assert sub_result.returncode == 0, sub
        assert "usage:" in sub_result.stdout

    # main() is importable and returns non-zero for bad usage errors.
    assert cp.main(["validate", "--pool", "does-not-exist.json"]) == 1
