#!/usr/bin/env python3
"""Behavioral Cloning (Stage 1 imitation) trainer for GigaLearn-CUDA (Phase 5B W3).

Trains a policy-only MLP mirroring the C++ ``Model`` topology on replay
observations (``DefaultObs`` port) with PSL1 pseudo-label soft targets,
category oversampling weights and deterministic shard streaming.

Usage::

    python tools/imit/train_bc.py --config configs/stage1_bc_1v1.json \
        --dataset build/imit_smoke --pseudo build/imit_smoke/psl \
        --out build/imit_smoke/bc [--steps 100] [--device cpu]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch

try:
    from . import bc_model, contracts
except ImportError:  # pragma: no cover - script execution fallback
    import bc_model  # type: ignore[no-redef]
    import contracts  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# CLI / config resolution
# ---------------------------------------------------------------------------
def parse_hidden_dims(text: str) -> list[int]:
    parts = [p.strip() for p in str(text).split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"--hidden-dims must be a comma-separated list of positive ints, got {text!r}")
    dims: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"invalid hidden dim {part!r} in --hidden-dims={text!r}") from exc
        if value <= 0:
            raise ValueError(f"hidden dims must be positive, got {value}")
        dims.append(value)
    return dims


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GigaLearn-CUDA Phase 5B behavioral cloning trainer (replay obs + PSL1)"
    )
    parser.add_argument("--config", required=True, help="BC JSON config (e.g. configs/stage1_bc_1v1.json)")
    parser.add_argument("--dataset", default=None, help="RLD1 dataset directory (manifest.json + shards/)")
    parser.add_argument("--pseudo", default=None, help="PSL1 pseudo-label directory aligned with RLD1 shards")
    parser.add_argument("--out", required=True, help="Output directory (policy.npz, metadata.json, bc_state.pt, ...)")
    parser.add_argument("--steps", type=int, default=None, help="Limit total optimizer steps")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--device", default="auto", help="auto|cpu|cuda")
    parser.add_argument(
        "--amp",
        default=None,
        choices=("none", "off", "fp32", "bf16"),
        help="AMP mode (bf16 only effective on CUDA)",
    )
    parser.add_argument("--hidden-dims", default=None, help="Override policy_layer_sizes (e.g. 64,64)")
    parser.add_argument("--activation", default=None, help="Override activation (relu|leaky_relu|tanh|sigmoid|silu|gelu)")
    parser.add_argument("--no-residual", action="store_true", help="Disable residual blocks")
    parser.add_argument("--no-layer-norm", action="store_true", help="Disable LayerNorm")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap valid rows per split (smoke tests)")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint dir or bc_state.pt")
    parser.add_argument("--min-confidence", type=float, default=None, help="Training label confidence threshold")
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


def resolve_amp(requested: str, device: torch.device) -> str:
    req = str(requested).strip().lower()
    if req in ("none", "off", "fp32"):
        return "none"
    if req == "bf16":
        return "bf16" if device.type == "cuda" else "none"
    raise ValueError(f"unsupported amp mode {requested!r}; only bf16 on CUDA or none is supported")


def load_config_with_overrides(args: argparse.Namespace) -> dict[str, Any]:
    raw = contracts.read_json(args.config)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{args.config}: BC config must be a JSON object")
    validated = bc_model.validate_bc_config(raw)
    overrides: dict[str, Any] = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.amp is not None:
        overrides["amp"] = args.amp
    if args.activation is not None:
        overrides["activation"] = args.activation
    if args.hidden_dims is not None:
        overrides["policy_layer_sizes"] = parse_hidden_dims(args.hidden_dims)
    if args.no_residual:
        overrides["residual"] = False
    if args.no_layer_norm:
        overrides["layer_norm"] = False
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.min_confidence is not None:
        overrides["min_confidence"] = args.min_confidence
    if args.steps is not None:
        overrides["max_steps"] = args.steps
    if overrides:
        validated = bc_model.validate_bc_config({**validated, **overrides})
    return validated


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------
def lr_for_step(
    step: int, planned_steps: int, base_lr: float, min_lr: float, schedule: str
) -> float:
    if schedule == "constant" or planned_steps <= 1:
        return float(base_lr)
    progress = min(max(float(step) / float(max(planned_steps - 1, 1)), 0.0), 1.0)
    if schedule == "cosine":
        return float(min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress)))
    return float(base_lr)


def _autocast_context(device: torch.device, amp: str) -> Any:
    if amp == "bf16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _cpu_clone(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: _cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone(v) for v in obj)
    return obj


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def make_optimizer(model: torch.nn.Module, cfg: Mapping[str, Any]) -> torch.optim.Optimizer:
    params = list(model.parameters())
    if cfg["optim"] == "adamw":
        return torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    if cfg["optim"] == "adam":
        return torch.optim.Adam(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    raise ValueError(f"unsupported optimizer {cfg['optim']!r}")


def summarize_metrics(metrics: Mapping[str, Any], *, include_categories: bool = True) -> dict[str, Any]:
    keep = (
        "num_rows",
        "valid_rows",
        "nonfinite_rows",
        "accuracy",
        "top1_accuracy",
        "top3_accuracy",
        "ce",
        "nll",
        "loss",
        "finite",
    )
    out: dict[str, Any] = {k: metrics.get(k) for k in keep if k in metrics}
    if "weighted" in metrics:
        out["weighted"] = dict(metrics["weighted"])
    if "unweighted" in metrics:
        out["unweighted"] = dict(metrics["unweighted"])
    if include_categories and "per_category" in metrics:
        cats: dict[str, Any] = {}
        for name, entry in metrics["per_category"].items():
            cats[name] = {
                "rows": entry["rows"],
                "accuracy": entry["accuracy"],
                "top3_accuracy": entry["top3_accuracy"],
                "ce": entry["ce"],
                "nll": entry["nll"],
            }
        out["per_category"] = cats
    return bc_model.to_jsonable(out)


def _empty_metrics(label_smoothing: float, top_n: int) -> dict[str, Any]:
    return bc_model.MetricsAccumulator(label_smoothing=label_smoothing, top_n=top_n).finalize()


def _model_config_matches(saved: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[str]:
    mismatches: list[str] = []
    for key in (
        "obs_dim",
        "num_actions",
        "policy_layer_sizes",
        "activation",
        "layer_norm",
        "residual",
        "mode",
    ):
        if key not in saved:
            continue
        a = saved[key]
        b = cfg[key]
        if key == "policy_layer_sizes":
            a = [int(v) for v in a]
            b = [int(v) for v in b]
        if a != b:
            mismatches.append(f"{key}: checkpoint={a!r} vs config={b!r}")
    return mismatches


def save_training_state(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: Mapping[str, Any],
    global_step: int,
    epochs_completed: int,
    history: list[dict[str, Any]],
    train_metrics: Mapping[str, Any],
    val_metrics: Mapping[str, Any],
    seed: int,
    dataset_path: Path,
    pseudo_path: Path,
) -> None:
    model_cfg = dict(model.config_dict())
    model_cfg["init"] = cfg["init"]
    state = {
        "format": "gigalearn-bc-state",
        "version": 1,
        "model_config": model_cfg,
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": _cpu_clone(optimizer.state_dict()),
        "global_step": int(global_step),
        "epochs_completed": int(epochs_completed),
        "history": bc_model.to_jsonable(history),
        "train_metrics": summarize_metrics(train_metrics, include_categories=False),
        "val_metrics": summarize_metrics(val_metrics, include_categories=True),
        "config": bc_model.to_jsonable(cfg),
        "seed": int(seed),
        "dataset_path": str(dataset_path.resolve()),
        "pseudo_path": str(pseudo_path.resolve()),
    }
    _atomic_torch_save(state, path)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def run_training(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    cfg = load_config_with_overrides(args)
    device = resolve_device(args.device)
    amp_requested = cfg["amp"]
    amp_actual = resolve_amp(amp_requested, device)
    if amp_requested == "bf16" and amp_actual == "none":
        print(
            "[train_bc] warning: amp=bf16 requested but device is not CUDA; using fp32",
            file=sys.stderr,
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- optional resume ------------------------------------------------------
    resume_state: Mapping[str, Any] | None = None
    dataset_arg = args.dataset
    pseudo_arg = args.pseudo
    if args.resume is not None:
        resume_path = Path(args.resume)
        state_file = resume_path / "bc_state.pt" if resume_path.is_dir() else resume_path
        if not state_file.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {state_file}")
        loaded = torch.load(state_file, map_location="cpu", weights_only=False)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"{state_file}: invalid bc_state.pt contents")
        resume_state = loaded
        if dataset_arg is None:
            dataset_arg = loaded.get("dataset_path")
        if pseudo_arg is None:
            pseudo_arg = loaded.get("pseudo_path")
    if dataset_arg is None or pseudo_arg is None:
        raise ValueError(
            "--dataset and --pseudo are required unless resuming from a checkpoint that records them"
        )
    dataset_dir = Path(dataset_arg)
    psl_dir = Path(pseudo_arg)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset directory not found: {dataset_dir}")
    if not psl_dir.exists():
        raise FileNotFoundError(f"pseudo-label directory not found: {psl_dir}")

    # -- determinism ----------------------------------------------------------
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed & 0x7FFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # -- model ----------------------------------------------------------------
    model = bc_model.BCPolicy(
        obs_dim=int(cfg["obs_dim"]),
        policy_layer_sizes=list(cfg["policy_layer_sizes"]),
        activation=cfg["activation"],
        layer_norm=bool(cfg["layer_norm"]),
        residual=bool(cfg["residual"]),
        num_actions=int(cfg["num_actions"]),
        mode=cfg["mode"],
        init=cfg["init"],
        seed=seed,
    )
    if resume_state is not None:
        saved_cfg = resume_state.get("model_config", {})
        if not isinstance(saved_cfg, Mapping):
            raise ValueError("resume bc_state.pt has invalid model_config")
        mismatches = _model_config_matches(saved_cfg, cfg)
        if mismatches:
            raise ValueError(
                "resume checkpoint model topology does not match config: " + "; ".join(mismatches)
            )
        state_dict = resume_state.get("model_state_dict")
        if not isinstance(state_dict, Mapping):
            raise ValueError("resume bc_state.pt missing model_state_dict")
        model.load_state_dict(state_dict, strict=True)
    model.to(device)
    optimizer = make_optimizer(model, cfg)

    global_step = 0
    start_epoch = 0
    epochs_completed = 0
    history: list[dict[str, Any]] = []
    last_train_metrics: Mapping[str, Any] | None = None
    val_metrics: Mapping[str, Any] | None = None
    val_info: Mapping[str, Any] | None = None
    if resume_state is not None:
        opt_state = resume_state.get("optimizer_state_dict")
        if isinstance(opt_state, Mapping):
            optimizer.load_state_dict(copy.deepcopy(opt_state))
        global_step = int(resume_state.get("global_step", 0))
        start_epoch = int(resume_state.get("epochs_completed", 0))
        epochs_completed = start_epoch
        history = [dict(h) for h in resume_state.get("history", []) if isinstance(h, Mapping)]
        saved_train = resume_state.get("train_metrics")
        if isinstance(saved_train, Mapping):
            last_train_metrics = saved_train

    oversample = dict(cfg["oversample"])
    eval_cfg = cfg["eval"]

    # -- dataset pairing + deterministic row counts ----------------------------
    pairs, ds_manifest, psl_manifest = bc_model.discover_shard_pairs(dataset_dir, psl_dir)
    if not pairs:
        raise ValueError("dataset contains no shard pairs")
    train_budget: int | None = args.max_samples
    val_budget: int | None = args.max_samples
    if train_budget is not None and int(train_budget) <= 0:
        raise ValueError("--max-samples must be >= 1")
    total_train = 0
    total_val = 0
    for pair in pairs:
        counts = bc_model.count_shard_rows(
            pair,
            val_fraction=float(cfg["val_fraction"]),
            cars_per_env=int(cfg["cars_per_env"]),
            train_min_confidence=float(cfg["min_confidence"]),
            oversample=oversample,
        )
        take_t = counts["train"] if train_budget is None else min(counts["train"], max(0, train_budget))
        if train_budget is not None:
            train_budget -= take_t
        total_train += take_t
        take_v = counts["val"] if val_budget is None else min(counts["val"], max(0, val_budget))
        if val_budget is not None:
            val_budget -= take_v
        total_val += take_v
    if total_train <= 0:
        raise ValueError(
            "no valid active training rows found (check phase==active, PSL valid flags, "
            "confidence threshold and sample weights)"
        )
    batch_size = int(cfg["batch_size"])
    steps_per_epoch = int(math.ceil(total_train / float(batch_size)))
    max_steps_cfg = cfg.get("max_steps")
    max_steps = int(max_steps_cfg) if max_steps_cfg is not None else None
    planned_total_epoch_steps = int(cfg["epochs"]) * steps_per_epoch
    planned_steps = (
        min(max_steps, planned_total_epoch_steps) if max_steps is not None else planned_total_epoch_steps
    )
    planned_steps = max(1, planned_steps)

    ds_fp = bc_model.fingerprint_dataset(dataset_dir, "rld1")
    psl_fp = bc_model.fingerprint_dataset(psl_dir, "psl1")

    # -- training loop ---------------------------------------------------------
    for epoch in range(start_epoch, int(cfg["epochs"])):
        if max_steps is not None and global_step >= max_steps:
            break
        model.train()
        train_acc = bc_model.MetricsAccumulator(
            label_smoothing=float(cfg["label_smoothing"]),
            top_n=int(eval_cfg["top_n"]),
        )
        epoch_steps = 0
        lr_last = float(cfg["lr"])
        batch_iter = bc_model.iter_train_batches(
            pairs,
            epoch=epoch,
            seed=seed,
            val_fraction=float(cfg["val_fraction"]),
            cars_per_env=int(cfg["cars_per_env"]),
            obs_dim=int(cfg["obs_dim"]),
            oversample=oversample,
            batch_size=batch_size,
            max_samples=args.max_samples,
            min_confidence=float(cfg["min_confidence"]),
        )
        for batch in batch_iter:
            if max_steps is not None and global_step >= max_steps:
                break
            lr = lr_for_step(
                global_step,
                planned_steps,
                float(cfg["lr"]),
                float(cfg["min_lr"]),
                cfg["lr_schedule"],
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            lr_last = lr
            obs = batch["obs"].to(device)
            targets = batch["targets"].to(device)
            weights = batch["weights"].to(device)
            with _autocast_context(device, amp_actual):
                logits = model(obs)
            loss = bc_model.weighted_bc_loss(
                logits,
                targets,
                weights,
                label_smoothing=float(cfg["label_smoothing"]),
            )
            if not bool(torch.isfinite(loss).detach().cpu().item()):
                raise RuntimeError(f"non-finite training loss at optimizer step {global_step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if float(cfg["grad_clip_norm"]) > 0.0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg["grad_clip_norm"])
                )
                if not bool(torch.isfinite(grad_norm).detach().cpu().item()):
                    raise RuntimeError(f"non-finite gradient norm at optimizer step {global_step}")
            optimizer.step()
            global_step += 1
            epoch_steps += 1
            train_acc.update(
                logits.detach(),
                batch["targets"],
                batch["top1"],
                batch["weights"],
                batch["category_mask"],
                batch["confidence"],
                batch["entropy"],
                label_smoothing=float(cfg["label_smoothing"]),
            )
        if epoch_steps == 0:
            break
        last_train_metrics = train_acc.finalize()
        model.eval()
        val_metrics, val_info = bc_model.evaluate_model_on_split(
            model,
            pairs,
            split="val",
            val_fraction=float(cfg["val_fraction"]),
            obs_dim=int(cfg["obs_dim"]),
            cars_per_env=int(cfg["cars_per_env"]),
            device=device,
            batch_size=int(eval_cfg["batch_size"]),
            oversample=oversample,
            max_samples=args.max_samples,
            min_confidence=0.0,
            label_smoothing=float(cfg["label_smoothing"]),
            top_n=int(eval_cfg["top_n"]),
        )
        history.append(
            {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "steps_in_epoch": int(epoch_steps),
                "lr": float(lr_last),
                "train": summarize_metrics(last_train_metrics, include_categories=False),
                "val": summarize_metrics(val_metrics, include_categories=True),
            }
        )
        epochs_completed = epoch + 1
        save_training_state(
            out_dir / "bc_state.pt",
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            global_step=global_step,
            epochs_completed=epochs_completed,
            history=history,
            train_metrics=last_train_metrics,
            val_metrics=val_metrics,
            seed=seed,
            dataset_path=dataset_dir,
            pseudo_path=psl_dir,
        )
        if max_steps is not None and global_step >= max_steps:
            break

    model.eval()
    if val_metrics is None or val_info is None:
        val_metrics, val_info = bc_model.evaluate_model_on_split(
            model,
            pairs,
            split="val",
            val_fraction=float(cfg["val_fraction"]),
            obs_dim=int(cfg["obs_dim"]),
            cars_per_env=int(cfg["cars_per_env"]),
            device=device,
            batch_size=int(eval_cfg["batch_size"]),
            oversample=oversample,
            max_samples=args.max_samples,
            min_confidence=0.0,
            label_smoothing=float(cfg["label_smoothing"]),
            top_n=int(eval_cfg["top_n"]),
        )
    if last_train_metrics is None:
        last_train_metrics = _empty_metrics(float(cfg["label_smoothing"]), int(eval_cfg["top_n"]))

    train_summary = summarize_metrics(last_train_metrics, include_categories=True)
    val_summary = summarize_metrics(val_metrics, include_categories=True)

    metadata: dict[str, Any] = {
        "obs_dim": int(cfg["obs_dim"]),
        "num_actions": int(cfg["num_actions"]),
        "policy_layer_sizes": [int(v) for v in cfg["policy_layer_sizes"]],
        "activation": cfg["activation"],
        "layer_norm": bool(cfg["layer_norm"]),
        "residual": bool(cfg["residual"]),
        "shared_head": False,
        "shared_head_layers": [],
        "add_output_layer": True,
        "mode": cfg["mode"],
        "normalize_obs": False,
        "init": cfg["init"],
        "epochs": int(epochs_completed),
        "steps": int(global_step),
        "dataset": str(dataset_dir.resolve()),
        "pseudo": str(psl_dir.resolve()),
        "pseudo_labeled": True,
        "dataset_manifest_sha256": ds_fp["manifest_sha256"],
        "psl_manifest_sha256": psl_fp["manifest_sha256"],
        "val_metrics": val_summary,
        "train_metrics": train_summary,
        "oversample": {k: float(v) for k, v in oversample.items()},
        "training_config": bc_model.to_jsonable(cfg),
        "label_smoothing": float(cfg["label_smoothing"]),
        "lr": float(cfg["lr"]),
        "weight_decay": float(cfg["weight_decay"]),
        "batch_size": int(cfg["batch_size"]),
        "seed": seed,
        "amp": amp_actual,
        "amp_requested": amp_requested,
        "device_type": device.type,
        "train_rows": int(total_train),
        "val_rows": int(total_val),
        "weight_formula": "sample_weight_base * relative_category_oversample (default config no-op)",
        "source": "tools/imit/train_bc.py",
    }
    export_res = bc_model.export_bc_npz(model, metadata, out_dir)
    state_path = out_dir / "bc_state.pt"
    save_training_state(
        state_path,
        model=model,
        optimizer=optimizer,
        cfg=cfg,
        global_step=global_step,
        epochs_completed=epochs_completed,
        history=history,
        train_metrics=last_train_metrics,
        val_metrics=val_metrics,
        seed=seed,
        dataset_path=dataset_dir,
        pseudo_path=psl_dir,
    )
    meta_path = Path(export_res["metadata_path"])
    files = {
        "policy.npz": {"sha256": export_res["sha256"], "bytes": int(export_res["bytes"])},
        "metadata.json": {
            "sha256": contracts.sha256_file(meta_path),
            "bytes": int(meta_path.stat().st_size),
        },
        "bc_state.pt": {
            "sha256": contracts.sha256_file(state_path),
            "bytes": int(state_path.stat().st_size),
        },
    }
    model_info = {
        "obs_dim": int(cfg["obs_dim"]),
        "num_actions": int(cfg["num_actions"]),
        "policy_layer_sizes": [int(v) for v in cfg["policy_layer_sizes"]],
        "activation": cfg["activation"],
        "layer_norm": bool(cfg["layer_norm"]),
        "residual": bool(cfg["residual"]),
        "mode": cfg["mode"],
        "param_count": int(model.num_parameters()),
    }
    manifest: dict[str, Any] = {
        "tool": "train_bc",
        "format": "gigalearn-bc-manifest",
        "version": 1,
        "files": files,
        "metadata": export_res["metadata"],
        "val_metrics": val_summary,
        "train_metrics": train_summary,
        "config": bc_model.to_jsonable(cfg),
        "dataset": ds_fp,
        "pseudo": psl_fp,
        "model": model_info,
        "training": {
            "steps": int(global_step),
            "epochs_completed": int(epochs_completed),
            "steps_per_epoch": int(steps_per_epoch),
            "planned_steps": int(planned_steps),
            "train_rows": int(total_train),
            "val_rows": int(total_val),
            "seed": seed,
            "amp": amp_actual,
            "amp_requested": amp_requested,
            "device": device.type,
        },
        "handoff": {
            "init_policy_weights": str((out_dir / "policy.npz").resolve()),
        },
    }
    contracts.write_json_atomic(out_dir / "manifest.json", bc_model.to_jsonable(manifest))

    runtime_sec = float(time.perf_counter() - t_start)
    finite = bool(
        bc_model.all_numeric_finite(last_train_metrics)
        and bc_model.all_numeric_finite(val_metrics)
        and bc_model.all_numeric_finite(history)
    )
    report: dict[str, Any] = {
        "tool": "train_bc",
        "format": "gigalearn-bc-report",
        "version": 1,
        "config": bc_model.to_jsonable(cfg),
        "seed": seed,
        "device": device.type,
        "amp": amp_actual,
        "amp_requested": amp_requested,
        "steps": int(global_step),
        "epochs": int(epochs_completed),
        "steps_per_epoch": int(steps_per_epoch),
        "planned_steps": int(planned_steps),
        "train_rows": int(total_train),
        "val_rows": int(total_val),
        "runtime_sec": runtime_sec,
        "train_metrics": bc_model.to_jsonable(last_train_metrics),
        "val_metrics": bc_model.to_jsonable(val_metrics),
        "train_metrics_summary": train_summary,
        "val_metrics_summary": val_summary,
        "history": bc_model.to_jsonable(history),
        "files": files,
        "dataset": ds_fp,
        "pseudo": psl_fp,
        "model": model_info,
        "metadata": export_res["metadata"],
        "val_loader": bc_model.to_jsonable(val_info),
        "finite": bool(finite),
    }
    report = bc_model.to_jsonable(report)
    report["finite"] = bool(finite)
    contracts.write_json_atomic(out_dir / "report.json", report)

    acc = float(val_metrics.get("accuracy", 0.0))
    ce = float(val_metrics.get("ce", 0.0))
    print(
        f"[train_bc] steps={global_step} epochs={epochs_completed} "
        f"val_rows={val_metrics.get('valid_rows', 0)} val_acc={acc:.4f} val_ce={ce:.4f} "
        f"out={out_dir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return run_training(args)
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as exc:
        print(f"train_bc: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
