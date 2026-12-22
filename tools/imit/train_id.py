"""CLI: train the inverse-dynamics model (W2.2) on an IDG1 dataset.

Example (L40S)::

    python tools/imit/train_id.py --data data/idg1_1v1 --out id_ckpt \\
        --epochs 5 --amp bf16

CPU smoke test::

    python tools/imit/train_id.py --data build/idg1_small --out build/id_ckpt \\
        --device cpu --epochs 2 --max-samples 128 --hidden-dims 32,32

Outputs inside ``--out``:
  * ``id_model.pt`` + ``manifest.json`` - final model checkpoint
  * ``best/id_model.pt`` + ``best/manifest.json`` - best val top-1 checkpoint
    (only when a non-empty validation split exists)
  * ``metrics.json`` - train/val top-1/top-3/top-5/NLL/ECE/loss, per-mutator
    and aerial-subset metrics, and provisional gate fields.

AMP (``bf16``/``fp16``) is enabled only on CUDA; on CPU it is ignored
gracefully and metrics record ``amp_effective="none"``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from . import contracts, id_model
except ImportError:  # pragma: no cover - direct script/import fallback
    import contracts
    import id_model


def parse_hidden_dims(text: str) -> list[int]:
    """Parse comma-separated positive hidden dims, e.g. ``512,512,256``."""
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(
            f"hidden dims must be a non-empty comma-separated list, got {text!r}"
        )
    dims: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid hidden dim {part!r} in {text!r}"
            ) from exc
        if val <= 0:
            raise argparse.ArgumentTypeError(
                f"hidden dims must be positive, got {val} in {text!r}"
            )
        dims.append(val)
    return dims


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the Phase 5B inverse-dynamics classifier on IDG1 shards."
    )
    parser.add_argument("--data", required=True, help="IDG1 dataset directory (manifest.json + shards)")
    parser.add_argument("--out", required=True, help="Output checkpoint directory")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="none")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument(
        "--hidden-dims",
        type=parse_hidden_dims,
        default=list(id_model.DEFAULT_HIDDEN_DIMS),
        help="Comma-separated hidden layer widths (default 512,512,256)",
    )
    parser.add_argument("--activation", choices=id_model.ACTIVATION_NAMES, default="silu")
    parser.add_argument(
        "--residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Residual skip blocks on same-width hidden layers beyond the first",
    )
    parser.add_argument(
        "--layer-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument(
        "--max-samples",
        "--max-rows",
        dest="max_samples",
        type=int,
        default=None,
        help="Use only the first N IDG1 rows (deterministic prefix)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from <out>/id_model.pt (adopts checkpoint model config)",
    )
    return parser


def _empty_metrics() -> dict[str, float | int]:
    return {
        "loss": 0.0,
        "nll": 0.0,
        "top1": 0.0,
        "top3": 0.0,
        "top5": 0.0,
        "entropy": 0.0,
        "ece": 0.0,
        "n": 0,
    }


def _val_reports(
    logits: np.ndarray,
    labels: np.ndarray,
    mutator_id: np.ndarray,
    aerial_mask: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Compute overall val metrics, aerial-subset metrics and per-mutator metrics."""
    val_metrics = id_model.compute_metrics(logits, labels)
    if labels.shape[0] > 0 and bool(aerial_mask.any()):
        aerial_metrics = id_model.compute_metrics(
            logits[aerial_mask], labels[aerial_mask]
        )
    else:
        aerial_metrics = _empty_metrics()
    by_mutator: dict[str, dict[str, Any]] = {}
    if labels.shape[0] > 0:
        for mut_val in sorted(int(v) for v in np.unique(mutator_id)):
            mask = mutator_id == mut_val
            by_mutator[str(mut_val)] = id_model.compute_metrics(
                logits[mask], labels[mask]
            )
    return val_metrics, aerial_metrics, by_mutator


def _eval_split(
    model: id_model.InverseDynamicsNet,
    features: np.ndarray,
    labels: np.ndarray,
    device: torch.device,
    eval_batch_size: int = 4096,
) -> np.ndarray:
    if labels.shape[0] == 0:
        return np.empty((0, id_model.ACTION_DIM), dtype=np.float32)
    return id_model.predict_logits(
        model, features, device=device, batch_size=eval_batch_size
    )


def _validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if not np.isfinite(args.lr) or args.lr <= 0.0:
        raise ValueError(f"--lr must be finite and > 0, got {args.lr}")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0.0:
        raise ValueError(
            f"--weight-decay must be finite and >= 0, got {args.weight_decay}"
        )
    if not np.isfinite(args.val_frac) or args.val_frac < 0.0 or args.val_frac >= 1.0:
        raise ValueError(f"--val-frac must be in [0, 1), got {args.val_frac}")
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError(f"--max-samples must be >= 1, got {args.max_samples}")
    if args.seed < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")
    if not args.hidden_dims:
        raise ValueError("--hidden-dims must not be empty")


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute training for parsed ``args``; returns the metrics dict."""
    _validate_args(args)
    t_start = time.perf_counter()

    device = id_model.resolve_device(args.device)
    id_model.set_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset, ds_meta = id_model.load_idg1_dataset(args.data, max_rows=args.max_samples)
    loaded_rows = int(dataset["rows"])
    states = dataset["states"]
    next_states = dataset["next_states"]
    actions = dataset["actions"].astype(np.int64)
    mutator_id = dataset["mutator_id"].astype(np.int64)
    agent_idx = dataset["agent_idx"]
    cars = int(dataset["cars_per_env"])
    input_dim = int(dataset["feature_dim"])

    if loaded_rows == 0:
        raise ValueError(f"IDG1 dataset {args.data} has no rows")

    # Drop non-finite state rows deterministically (recorded in metrics).
    finite = np.isfinite(states).all(axis=1) & np.isfinite(next_states).all(axis=1)
    dropped = int(loaded_rows - int(finite.sum()))
    if dropped > 0:
        states = states[finite]
        next_states = next_states[finite]
        actions = actions[finite]
        mutator_id = mutator_id[finite]
        agent_idx = agent_idx[finite]
    rows = int(states.shape[0])
    if rows == 0:
        raise ValueError(f"IDG1 dataset {args.data} has no finite rows")

    train_idx, val_idx = id_model.split_idg1_dataset(
        {"mutator_id": mutator_id}, val_frac=args.val_frac, seed=args.seed
    )
    if train_idx.size == 0:
        raise ValueError("train split is empty; check --val-frac")

    X_train = id_model.build_pair_feature_matrix(
        states[train_idx], next_states[train_idx], agent_idx[train_idx]
    )
    y_train = actions[train_idx].astype(np.int64)

    n_val = int(val_idx.size)
    if n_val > 0:
        states_val = states[val_idx]
        next_val = next_states[val_idx]
        agent_val = agent_idx[val_idx]
        X_val = id_model.build_pair_feature_matrix(
            states_val, next_val, agent_val
        )
        y_val = actions[val_idx].astype(np.int64)
        mut_val = mutator_id[val_idx]
        aerial_mask_val = id_model.identify_aerial_rows(
            states_val, mut_val, agent_val
        )
    else:
        X_val = np.empty((0, input_dim), dtype=np.float32)
        y_val = np.empty((0,), dtype=np.int64)
        mut_val = np.empty((0,), dtype=np.int64)
        aerial_mask_val = np.empty((0,), dtype=bool)
    n_train = int(train_idx.size)

    # Model: resume from checkpoint config when requested, else CLI config.
    hidden_dims = list(args.hidden_dims)
    activation = str(args.activation)
    layer_norm = bool(args.layer_norm)
    residual = bool(args.residual)

    if args.resume:
        resume_pt = out_dir / id_model.ID_MODEL_FILENAME
        if not resume_pt.is_file():
            raise FileNotFoundError(
                f"--resume requested but checkpoint not found: {resume_pt}"
            )
        model, resume_info = id_model.load_id_checkpoint(out_dir, device=device)
        cfg = resume_info["model_config"]
        if int(cfg["input_dim"]) != input_dim:
            raise ValueError(
                f"checkpoint input_dim={cfg['input_dim']} != dataset feature_dim={input_dim}"
            )
        if str(resume_info["feature_version"]) != id_model.FEATURE_VERSION:
            raise ValueError(
                f"checkpoint feature_version={resume_info['feature_version']!r} "
                f"!= {id_model.FEATURE_VERSION!r}"
            )
        hidden_dims = [int(h) for h in cfg["hidden_dims"]]
        activation = str(cfg["activation"])
        layer_norm = bool(cfg["layer_norm"])
        residual = bool(cfg["residual"])
        print(
            f"[train_id] resumed weights from {resume_pt} "
            f"(hidden_dims={hidden_dims} activation={activation} "
            f"layer_norm={layer_norm} residual={residual})",
            flush=True,
        )
    else:
        model = id_model.InverseDynamicsNet(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            layer_norm=layer_norm,
            residual=residual,
        )
    model.to(device)

    # AMP settings (gracefully disabled on CPU).
    amp_eff, amp_dtype, amp_active = id_model.resolve_amp(args.amp, device)
    if args.amp != "none" and not amp_active:
        print(
            f"[train_id] note: --amp {args.amp} requested but device={device}; "
            "running fp32 (amp ignored)",
            flush=True,
        )
    scaler = id_model.make_grad_scaler(device, amp_eff)
    grad_clip = 1.0

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay)
    )
    scheduler = None
    if args.lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(args.epochs))
        )

    base_meta: dict[str, Any] = {
        "feature_version": id_model.FEATURE_VERSION,
        "dataset_sha256": ds_meta["dataset_sha256"],
        "dataset_manifest_sha256": ds_meta["manifest_sha256"],
        "data": str(args.data),
        "loaded_rows": loaded_rows,
        "dropped_nonfinite_rows": dropped,
        "rows": rows,
        "train_rows": n_train,
        "val_rows": n_val,
        "cars_per_env": cars,
        "feature_dim": input_dim,
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_schedule": args.lr_schedule,
        "hidden_dims": list(hidden_dims),
        "activation": activation,
        "layer_norm": layer_norm,
        "residual": residual,
        "seed": int(args.seed),
        "val_frac": float(args.val_frac),
        "max_samples": args.max_samples,
        "amp": args.amp,
        "amp_effective": amp_eff,
        "device": str(device),
    }

    batch_size = int(args.batch_size)
    shuffle_rng = np.random.default_rng(int(args.seed) + 104729)
    history: list[dict[str, Any]] = []
    best_epoch: int | None = None
    best_score: tuple[float, float] | None = None
    best_val_metrics: dict[str, Any] | None = None
    best_save: dict[str, Any] | None = None

    for epoch in range(1, int(args.epochs) + 1):
        epoch_t0 = time.perf_counter()
        model.train()
        perm = shuffle_rng.permutation(n_train)
        loss_sum = 0.0
        seen = 0
        for start in range(0, n_train, batch_size):
            batch_idx = perm[start : start + batch_size]
            xb = torch.from_numpy(
                np.ascontiguousarray(X_train[batch_idx])
            ).to(device)
            yb = torch.from_numpy(
                np.ascontiguousarray(y_train[batch_idx])
            ).to(device)
            optimizer.zero_grad(set_to_none=True)
            with id_model.autocast_context(device, amp_dtype):
                logits = model(xb)
                loss = F.cross_entropy(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            bs = int(batch_idx.shape[0])
            loss_sum += float(loss.detach().cpu()) * bs
            seen += bs
        if scheduler is not None:
            scheduler.step()
        train_loss_epoch = float(loss_sum / max(1, seen))

        if n_val > 0:
            model.eval()
            val_logits_epoch = _eval_split(model, X_val, y_val, device)
            val_metrics_epoch, aerial_epoch, by_mut_epoch = _val_reports(
                val_logits_epoch, y_val, mut_val, aerial_mask_val
            )
        else:
            val_metrics_epoch = _empty_metrics()
            aerial_epoch = _empty_metrics()
            by_mut_epoch = {}
        epoch_s = float(time.perf_counter() - epoch_t0)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss_epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "val": dict(val_metrics_epoch),
                "runtime_s": epoch_s,
            }
        )
        print(
            f"[train_id] epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss_epoch:.4f} "
            f"val_top1={float(val_metrics_epoch['top1']):.4f} "
            f"val_top3={float(val_metrics_epoch['top3']):.4f} "
            f"val_nll={float(val_metrics_epoch['nll']):.4f} "
            f"val_ece={float(val_metrics_epoch['ece']):.4f} "
            f"sec={epoch_s:.2f}",
            flush=True,
        )

        if n_val > 0:
            score = (
                float(val_metrics_epoch["top1"]),
                -float(val_metrics_epoch["nll"]),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_epoch = epoch
                best_val_metrics = dict(val_metrics_epoch)
                best_meta = dict(base_meta)
                best_meta.update(
                    {
                        "epochs": epoch,
                        "checkpoint_kind": "best",
                        "best_epoch": epoch,
                        "best_val_top1": float(val_metrics_epoch["top1"]),
                        "val_metrics": dict(val_metrics_epoch),
                        "val_aerial": dict(aerial_epoch),
                        "val_by_mutator": by_mut_epoch,
                        "gate": id_model.build_gate_fields(
                            val_metrics_epoch, aerial_epoch
                        ),
                    }
                )
                best_save = id_model.save_id_checkpoint(
                    out_dir / "best", model, meta=best_meta
                )

    # Final metrics for the final model weights (saved in <out>/id_model.pt).
    model.eval()
    train_logits = _eval_split(model, X_train, y_train, device)
    train_metrics = id_model.compute_metrics(train_logits, y_train)
    if n_val > 0:
        val_logits = _eval_split(model, X_val, y_val, device)
        val_metrics, val_aerial, val_by_mutator = _val_reports(
            val_logits, y_val, mut_val, aerial_mask_val
        )
    else:
        val_metrics = _empty_metrics()
        val_aerial = _empty_metrics()
        val_by_mutator = {}
    gate = id_model.build_gate_fields(val_metrics, val_aerial)

    final_meta = dict(base_meta)
    final_meta.update(
        {
            "epochs": int(args.epochs),
            "checkpoint_kind": "final",
            "best_epoch": best_epoch,
            "best_val_top1": (
                None if best_val_metrics is None else float(best_val_metrics["top1"])
            ),
            "train_metrics": dict(train_metrics),
            "val_metrics": dict(val_metrics),
            "val_aerial": dict(val_aerial),
            "val_by_mutator": val_by_mutator,
            "gate": gate,
        }
    )
    final_save = id_model.save_id_checkpoint(out_dir, model, meta=final_meta)

    runtime_s = float(time.perf_counter() - t_start)
    metrics: dict[str, Any] = {
        "format": "ID-METRICS",
        "version": 1,
        "data": str(args.data),
        "out": str(out_dir),
        "rows": rows,
        "loaded_rows": loaded_rows,
        "dropped_nonfinite_rows": dropped,
        "train_rows": n_train,
        "val_rows": n_val,
        "cars_per_env": cars,
        "feature_dim": input_dim,
        "feature_version": id_model.FEATURE_VERSION,
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_schedule": args.lr_schedule,
        "hidden_dims": list(hidden_dims),
        "activation": activation,
        "layer_norm": layer_norm,
        "residual": residual,
        "seed": int(args.seed),
        "val_frac": float(args.val_frac),
        "max_samples": args.max_samples,
        "resumed": bool(args.resume),
        "amp": args.amp,
        "amp_effective": amp_eff,
        "amp_active": bool(amp_active),
        "device": str(device),
        "runtime_s": runtime_s,
        "dataset_sha256": ds_meta["dataset_sha256"],
        "dataset_manifest_sha256": ds_meta["manifest_sha256"],
        "train": dict(train_metrics),
        "val": dict(val_metrics),
        "val_aerial": dict(val_aerial),
        "val_by_mutator": val_by_mutator,
        "gate": gate,
        "best_epoch": best_epoch,
        "best_val_top1": final_meta["best_val_top1"],
        "best_checkpoint": (
            None
            if best_save is None
            else {
                "dir": best_save["dir"],
                "model_sha256": best_save["model_sha256"],
                "manifest_sha256": contracts.sha256_file(best_save["manifest_path"]),
            }
        ),
        "checkpoint": {
            "dir": final_save["dir"],
            "model_sha256": final_save["model_sha256"],
            "manifest_sha256": contracts.sha256_file(final_save["manifest_path"]),
        },
        "history": history,
    }
    # Hoist provisional gate fields to top level for convenience.
    for key, val in gate.items():
        metrics[key] = val
    contracts.write_json_atomic(out_dir / "metrics.json", metrics)

    print(
        f"[train_id] rows={rows} train={n_train} val={n_val} "
        f"epochs={int(args.epochs)} "
        f"train_top1={float(train_metrics['top1']):.4f} "
        f"val_top1={float(val_metrics['top1']):.4f} "
        f"val_top3={float(val_metrics['top3']):.4f} "
        f"val_top5={float(val_metrics['top5']):.4f} "
        f"val_nll={float(val_metrics['nll']):.4f} "
        f"val_ece={float(val_metrics['ece']):.4f} "
        f"gate_passed={gate['gate_passed']} ckpt={out_dir}",
        flush=True,
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        run_training(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[train_id] error: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
