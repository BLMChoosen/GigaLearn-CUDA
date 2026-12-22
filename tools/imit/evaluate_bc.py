#!/usr/bin/env python3
"""Offline evaluation CLI for BC / imitation checkpoints (Phase 5B W3).

Loads a ``policy.npz`` (or checkpoint directory produced by ``train_bc.py``),
reports held-out validation metrics on RLD1 replay states + PSL1 pseudo-labels
(accuracy, top-3, CE/NLL, per-category metrics, confidence/entropy statistics
and predicted action distributions) and optionally merges a simulator
``--eval-only --eval-report`` JSON under ``report["simulator"]``.

Usage::

    python tools/imit/evaluate_bc.py --checkpoint build/imit_smoke/bc \
        --dataset build/imit_smoke --pseudo build/imit_smoke/psl \
        --out report.json [--sim-report sim_eval.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

try:
    from . import bc_model, contracts
except ImportError:  # pragma: no cover - script execution fallback
    import bc_model  # type: ignore[no-redef]
    import contracts  # type: ignore[no-redef]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GigaLearn-CUDA Phase 5B offline BC evaluation report"
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint directory (policy.npz + manifest.json) or direct policy.npz path",
    )
    parser.add_argument("--dataset", default=None, help="RLD1 dataset dir (defaults to checkpoint manifest)")
    parser.add_argument("--pseudo", default=None, help="PSL1 pseudo-label dir (defaults to checkpoint manifest)")
    parser.add_argument("--out", required=True, help="Output JSON report path")
    parser.add_argument("--batch-size", type=int, default=None, help="Evaluation batch size")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap evaluated rows")
    parser.add_argument(
        "--split",
        default="val",
        choices=("val", "train", "all"),
        help="Which deterministic split to evaluate (default val)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="Minimum |confidence| filter on valid rows (default 0.0 = no extra filter)",
    )
    parser.add_argument("--label-smoothing", type=float, default=None, help="Loss label smoothing for metrics")
    parser.add_argument(
        "--sim-report",
        default=None,
        help="Optional simulator --eval-only --eval-report JSON to merge under report['simulator']",
    )
    return parser


def resolve_device(name: str) -> torch.device:
    text = str(name).strip().lower()
    if text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(text)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid device {name!r}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA device {name!r} requested but torch.cuda.is_available() is false")
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device type {device.type!r}; expected cpu or cuda")
    return device


def resolve_checkpoint(checkpoint_arg: str) -> dict[str, Any]:
    path = Path(checkpoint_arg)
    if path.is_dir():
        policy_path = path / "policy.npz"
        if not policy_path.is_file():
            raise FileNotFoundError(f"policy.npz not found in checkpoint directory: {path}")
        manifest_path = path / "manifest.json"
        metadata_path = path / "metadata.json"
        manifest = contracts.read_json(manifest_path) if manifest_path.is_file() else None
        companion_meta = contracts.read_json(metadata_path) if metadata_path.is_file() else None
        return {
            "path": str(path.resolve()),
            "policy_npz": policy_path,
            "manifest": manifest,
            "manifest_path": manifest_path if manifest_path.is_file() else None,
            "companion_meta": companion_meta,
            "metadata_path": metadata_path if metadata_path.is_file() else None,
            "state_path": (path / "bc_state.pt") if (path / "bc_state.pt").is_file() else None,
        }
    if path.is_file():
        if path.suffix.lower() != ".npz":
            raise ValueError(
                f"--checkpoint must be a directory or a .npz policy file, got {path}"
            )
        return {
            "path": str(path.resolve()),
            "policy_npz": path,
            "manifest": None,
            "manifest_path": None,
            "companion_meta": None,
            "metadata_path": None,
            "state_path": None,
        }
    raise FileNotFoundError(f"checkpoint path not found: {path}")


def _extract_path(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        p = value.get("path")
        if isinstance(p, str):
            return p
    return None


def _resolve_sim_report(path_text: str) -> tuple[Any, bool, list[str], str]:
    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(f"--sim-report file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    nonfinite = bc_model.recursive_nonfinite_paths(raw)
    return raw, len(nonfinite) == 0, nonfinite, contracts.sha256_file(path)


def run_evaluation(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    device = resolve_device(args.device)
    ckpt = resolve_checkpoint(args.checkpoint)
    model, meta = bc_model.load_from_policy_npz(ckpt["policy_npz"], map_location="cpu")
    model.to(device)
    model.eval()

    manifest = ckpt["manifest"] if isinstance(ckpt["manifest"], Mapping) else None
    config_cfg: Mapping[str, Any] = {}
    if manifest is not None and isinstance(manifest.get("config"), Mapping):
        config_cfg = manifest["config"]
    if not config_cfg and isinstance(meta.get("training_config"), Mapping):
        config_cfg = meta["training_config"]

    dataset_text = args.dataset or (_extract_path(manifest.get("dataset")) if manifest else None) or meta.get("dataset")
    pseudo_text = args.pseudo or (_extract_path(manifest.get("pseudo")) if manifest else None) or meta.get("pseudo")
    if not dataset_text or not pseudo_text:
        raise ValueError(
            "--dataset and --pseudo are required when the checkpoint has no manifest/metadata paths"
        )
    dataset_dir = Path(str(dataset_text))
    psl_dir = Path(str(pseudo_text))
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset directory not found: {dataset_dir}")
    if not psl_dir.exists():
        raise FileNotFoundError(f"pseudo-label directory not found: {psl_dir}")

    val_fraction = config_cfg.get("val_fraction", bc_model.DEFAULT_BC_CONFIG["val_fraction"])
    if not isinstance(val_fraction, (int, float)) or isinstance(val_fraction, bool):
        raise ValueError(f"invalid val_fraction in checkpoint config: {val_fraction!r}")
    val_fraction = float(val_fraction)
    if not math.isfinite(val_fraction) or val_fraction < 0.0 or val_fraction >= 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")

    oversample: dict[str, float] = dict(contracts.DEFAULT_OVERSAMPLE)
    raw_over: Any = None
    if isinstance(config_cfg.get("oversample"), Mapping):
        raw_over = config_cfg["oversample"]
    elif isinstance(meta.get("oversample"), Mapping):
        raw_over = meta["oversample"]
    if isinstance(raw_over, Mapping):
        for key, value in raw_over.items():
            if str(key) not in contracts.CATEGORY_NAMES:
                raise ValueError(f"unknown oversample category {key!r} in checkpoint config")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"invalid oversample[{key!r}] value {value!r}")
            f = float(value)
            if not math.isfinite(f) or f < 0.0:
                raise ValueError(f"invalid oversample[{key!r}] value {value!r}")
            oversample[str(key)] = f

    label_smoothing = args.label_smoothing
    if label_smoothing is None:
        raw_ls = meta.get("label_smoothing", config_cfg.get("label_smoothing", 0.0))
        if isinstance(raw_ls, bool) or not isinstance(raw_ls, (int, float)):
            raise ValueError(f"invalid label_smoothing value {raw_ls!r}")
        label_smoothing = float(raw_ls)
    if not math.isfinite(label_smoothing) or label_smoothing < 0.0 or label_smoothing >= 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")

    eval_cfg = config_cfg.get("eval") if isinstance(config_cfg.get("eval"), Mapping) else {}
    batch_size = args.batch_size if args.batch_size is not None else int(eval_cfg.get("batch_size", 1024))
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")
    top_n = int(eval_cfg.get("top_n", 10))
    if top_n < 1:
        raise ValueError(f"invalid eval.top_n in checkpoint config: {top_n}")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError(f"--max-samples must be >= 1, got {args.max_samples}")
    if not math.isfinite(args.min_confidence):
        raise ValueError("--min-confidence must be finite")

    obs_dim = int(meta["obs_dim"])
    mode = str(meta.get("mode", "")).strip().lower()
    if mode not in contracts.MODE_TO_CARS:
        raise ValueError(f"checkpoint metadata mode {meta.get('mode')!r} is unsupported")
    cars_per_env = contracts.mode_to_cars(mode)

    pairs, ds_manifest, psl_manifest = bc_model.discover_shard_pairs(dataset_dir, psl_dir)
    if not pairs:
        raise ValueError("dataset contains no shard pairs")
    ds_fp = bc_model.fingerprint_dataset(dataset_dir, "rld1")
    psl_fp = bc_model.fingerprint_dataset(psl_dir, "psl1")

    metrics, loader_info = bc_model.evaluate_model_on_split(
        model,
        pairs,
        split=str(args.split),
        val_fraction=val_fraction,
        obs_dim=obs_dim,
        cars_per_env=cars_per_env,
        device=device,
        batch_size=int(batch_size),
        oversample=oversample,
        max_samples=args.max_samples,
        min_confidence=float(args.min_confidence),
        label_smoothing=label_smoothing,
        top_n=top_n,
    )

    sim_section: Any = None
    sim_finite: bool | None = None
    sim_nonfinite: list[str] = []
    sim_sha: str | None = None
    if args.sim_report is not None:
        raw_sim, sim_finite, sim_nonfinite, sim_sha = _resolve_sim_report(args.sim_report)
        sim_section = bc_model.to_jsonable(raw_sim)

    offline_finite = bool(metrics.get("finite", False))
    combined_finite = bool(offline_finite and (sim_finite if sim_finite is not None else True))
    runtime_sec = float(time.perf_counter() - t_start)

    policy_path: Path = ckpt["policy_npz"]
    manifest_path: Path | None = ckpt["manifest_path"]
    metadata_path: Path | None = ckpt["metadata_path"]
    checkpoint_section: dict[str, Any] = {
        "path": ckpt["path"],
        "policy_npz": str(policy_path.resolve()),
        "policy_npz_sha256": contracts.sha256_file(policy_path),
        "policy_npz_bytes": int(policy_path.stat().st_size),
        "metadata": meta,
        "manifest": manifest,
        "manifest_sha256": contracts.sha256_file(manifest_path) if manifest_path is not None else None,
        "metadata_json_sha256": contracts.sha256_file(metadata_path) if metadata_path is not None else None,
        "has_state_checkpoint": ckpt["state_path"] is not None,
    }

    dataset_hashes = {
        "manifest_sha256": ds_fp["manifest_sha256"],
        "shards": {s["file"]: s["sha256"] for s in ds_fp["shards"]},
    }
    psl_hashes = {
        "manifest_sha256": psl_fp["manifest_sha256"],
        "shards": {s["file"]: s["sha256"] for s in psl_fp["shards"]},
    }
    model_section = {
        "obs_dim": obs_dim,
        "num_actions": int(meta["num_actions"]),
        "policy_layer_sizes": [int(v) for v in meta["policy_layer_sizes"]],
        "activation": meta["activation"],
        "layer_norm": bool(meta["layer_norm"]),
        "residual": bool(meta["residual"]),
        "mode": mode,
        "param_count": int(model.num_parameters()),
        "device": device.type,
    }
    report: dict[str, Any] = {
        "tool": "evaluate_bc",
        "format": "gigalearn-bc-eval-report",
        "version": 1,
        "checkpoint": checkpoint_section,
        "model": model_section,
        "device": device.type,
        "split": str(args.split),
        "val_fraction": val_fraction,
        "max_samples": args.max_samples,
        "batch_size": int(batch_size),
        "min_confidence": float(args.min_confidence),
        "label_smoothing": float(label_smoothing),
        "oversample": oversample,
        "dataset": ds_fp,
        "pseudo": psl_fp,
        "dataset_hashes": dataset_hashes,
        "psl_hashes": psl_hashes,
        "rows": {
            "valid_rows": int(metrics.get("valid_rows", 0)),
            "nonfinite_rows": int(metrics.get("nonfinite_rows", 0)),
            "available_rows": int(loader_info.get("rows_available", 0)),
        },
        "metrics": metrics,
        "loader": loader_info,
        "simulator": sim_section,
        "simulator_finite": sim_finite,
        "simulator_nonfinite_paths": sim_nonfinite,
        "simulator_sha256": sim_sha,
        "offline_finite": offline_finite,
        "finite": combined_finite,
        "runtime_sec": runtime_sec,
    }
    report = bc_model.to_jsonable(report)
    report["finite"] = bool(combined_finite)
    report["offline_finite"] = bool(offline_finite)
    report["metrics"]["finite"] = bool(offline_finite)
    if sim_finite is not None:
        report["simulator_finite"] = bool(sim_finite)

    out_path = Path(args.out)
    contracts.write_json_atomic(out_path, report)

    print(
        f"[evaluate_bc] rows={metrics.get('valid_rows', 0)} "
        f"acc={metrics.get('accuracy', 0.0):.4f} top3={metrics.get('top3_accuracy', 0.0):.4f} "
        f"ce={metrics.get('ce', 0.0):.4f} finite={combined_finite} out={out_path}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return run_evaluation(args)
    except (ValueError, FileNotFoundError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"evaluate_bc: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
