"""CLI: pseudo-label RLD1 replay shards with a trained ID model (PSL1, W2.4).

Example::

    python tools/imit/label_replays.py --dataset data/rld1_1v1_2k \\
        --id-checkpoint id_ckpt --out data/psl_1v1_2k

Row layout (frozen in ``contracts.write_psl1``): PSL1 rows are per
``(RLD1 state, car agent)``::

    row = state_index * cars_per_env + agent_idx

so each RLD1 shard with ``M`` states and ``C`` cars produces ``M * C`` PSL1
rows (state-major, agent 0..C-1) and PSL1 shards are 1:1 aligned with RLD1
shards by order/filename (``shards/psl_00000.psl1`` for RLD1 shard 0, ...).

For every stored row we keep the model distribution (``probs`` cast to
float16 by the container), ``top1``, ``confidence`` (top-1 probability) and
``entropy`` (nats).  ``valid`` marks rows usable by BC:

* transition ``s_i -> s_{i+1}`` stays inside the same episode (``i`` is not
  the last state of its episode; the last state overall is always invalid),
* both ``phase[i]`` and ``phase[i+1]`` equal ``PHASE_ACTIVE``,
* both raw state vectors are finite,
* ``confidence >= --min-confidence``.

Last states of episodes use themselves as "next" for feature construction so
invalid rows never cross an episode boundary; probabilities are still stored
for all rows (invalid rows simply have ``valid=0``).

Determinism: with the same RLD1 dataset and ID checkpoint on the same device,
PSL1 shard bytes and manifest content (except ``created_utc``) are identical.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from . import contracts, id_model
except ImportError:  # pragma: no cover - direct script/import fallback
    import contracts
    import id_model


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate PSL1 pseudo-label shards from RLD1 shards using an ID checkpoint."
    )
    parser.add_argument("--dataset", required=True, help="RLD1 dataset directory")
    parser.add_argument(
        "--id-checkpoint",
        required=True,
        help="ID checkpoint directory (contains id_model.pt) or direct .pt path",
    )
    parser.add_argument("--out", required=True, help="Output PSL1 dataset directory")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    return parser


def _next_in_episode_mask(
    episode_offsets: np.ndarray, num_states: int
) -> np.ndarray:
    """True at state ``i`` iff ``i + 1`` exists and lies in the same episode."""
    off = np.asarray(episode_offsets, dtype=np.int64).reshape(-1)
    mask = np.zeros(num_states, dtype=bool)
    if off.size < 2:
        raise ValueError("episode_offsets must have at least 2 entries")
    for e in range(off.size - 1):
        start = int(off[e])
        end = int(off[e + 1])
        if start < 0 or end < start or end > num_states:
            raise ValueError(
                f"invalid episode_offsets[{e}:{e + 2}]=({start}, {end}) for M={num_states}"
            )
        if end - start >= 2:
            mask[start : end - 1] = True
    return mask


def _resolve_rld1_shards(
    dataset_dir: Path, manifest: dict[str, Any]
) -> list[tuple[str, Path]]:
    try:
        paths = contracts.iter_shard_paths(dataset_dir, "rld1")
    except Exception:
        paths = []
    specs: list[tuple[str, Path]] = []
    if paths:
        for p in paths:
            try:
                rel = p.relative_to(dataset_dir).as_posix()
            except ValueError:
                rel = str(p)
            specs.append((rel, p))
    else:
        specs = id_model.manifest_shard_specs(
            dataset_dir, manifest, default_subdir="shards", default_suffix=".rld1"
        )
    return specs


def _write_psl_shard(
    psl_path: Path,
    *,
    probs: np.ndarray,
    top1: np.ndarray,
    confidence: np.ndarray,
    entropy: np.ndarray,
    valid: np.ndarray,
    meta: dict[str, Any],
) -> dict[str, Any]:
    return contracts.write_psl1(
        psl_path,
        probs=probs,
        top1=top1,
        confidence=confidence,
        entropy=entropy,
        valid=valid,
        meta=meta,
    )


def run_labeling(args: argparse.Namespace) -> dict[str, Any]:
    batch_size = int(args.batch_size)
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    min_conf = float(args.min_confidence)
    if not np.isfinite(min_conf):
        raise ValueError(f"--min-confidence must be finite, got {args.min_confidence}")

    dataset_dir = Path(args.dataset)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"RLD1 manifest not found: {manifest_path}")
    rld_manifest = contracts.read_json(manifest_path)
    shard_specs = _resolve_rld1_shards(dataset_dir, rld_manifest)
    if not shard_specs:
        raise ValueError(f"{dataset_dir}: no RLD1 shards found")

    rld1_meta = rld_manifest.get("cars_per_env")
    rld1_mode = rld_manifest.get("mode")

    device = id_model.resolve_device(args.device)
    model, id_info = id_model.load_id_checkpoint(args.id_checkpoint, device=device)
    model.eval()
    feature_version = str(id_info.get("feature_version", id_model.FEATURE_VERSION))
    if feature_version != id_model.FEATURE_VERSION:
        raise ValueError(
            f"ID checkpoint feature_version={feature_version!r} incompatible with "
            f"labeler feature_version={id_model.FEATURE_VERSION!r}"
        )
    model_input_dim = int(id_info["input_dim"])
    model_sha = str(id_info["model_sha256"])

    rld_hashes: list[tuple[str, str]] = []
    for rel, path in shard_specs:
        if not path.is_file():
            raise FileNotFoundError(f"RLD1 shard not found: {path}")
        rld_hashes.append((rel, contracts.sha256_file(path)))
    rld1_content_sha = id_model.content_sha256_from_digests(rld_hashes)

    out_dir = Path(args.out)
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)

    cars_global: int | None = None
    mode_global: str = str(rld1_mode) if rld1_mode is not None else ""
    total_states = 0
    total_rows = 0
    total_valid = 0
    conf_sum_valid = 0.0
    ent_sum_valid = 0.0
    psl_shard_entries: list[dict[str, Any]] = []

    for shard_index, (rel, path) in enumerate(shard_specs):
        arrays, smeta = contracts.load_rld1(path)
        states = np.asarray(arrays["states"], dtype=np.float32)
        phase = np.asarray(arrays["phase"], dtype=np.uint8)
        episode_offsets = np.asarray(arrays["episode_offsets"], dtype=np.int64)
        c_shard = int(smeta.get("cars_per_env", 0))
        if c_shard <= 0:
            raise ValueError(f"{path}: missing/zero cars_per_env in shard meta")
        if rld1_meta is not None and int(rld1_meta) != c_shard:
            raise ValueError(
                f"{path}: shard cars_per_env={c_shard} != manifest cars_per_env={rld1_meta}"
            )
        if cars_global is None:
            cars_global = c_shard
        elif c_shard != cars_global:
            raise ValueError(
                f"{path}: inconsistent cars_per_env={c_shard} (expected {cars_global})"
            )
        expected_dim = id_model.feature_dim(c_shard)
        if model_input_dim != expected_dim:
            raise ValueError(
                f"ID checkpoint input_dim={model_input_dim} does not match "
                f"feature_dim={expected_dim} for cars_per_env={c_shard}"
            )
        if not mode_global:
            mode_global = str(smeta.get("mode", ""))
        rld_sha = rld_hashes[shard_index][1]
        m_states = int(states.shape[0])
        cars = c_shard
        rows = m_states * cars

        if m_states == 0:
            probs_all = np.empty((0, contracts.NUM_ACTIONS), dtype=np.float16)
            top1_all = np.empty((0,), dtype=np.uint8)
            conf_all = np.empty((0,), dtype=np.float32)
            ent_all = np.empty((0,), dtype=np.float32)
            valid_all = np.empty((0,), dtype=np.uint8)
            base_valid = np.empty((0,), dtype=bool)
            next_same = np.empty((0,), dtype=bool)
            finite = np.empty((0,), dtype=bool)
        else:
            next_same = _next_in_episode_mask(episode_offsets, m_states)
            finite = np.isfinite(states).all(axis=1)
            next_finite = np.zeros(m_states, dtype=bool)
            next_finite[:-1] = finite[1:]
            active = phase.astype(np.int64) == int(contracts.PHASE_ACTIVE)
            next_active = np.zeros(m_states, dtype=bool)
            next_active[:-1] = active[1:]
            base_valid = next_same & active & next_active & finite & next_finite

            probs_all = np.empty((rows, contracts.NUM_ACTIONS), dtype=np.float16)
            top1_all = np.empty((rows,), dtype=np.uint8)
            conf_all = np.empty((rows,), dtype=np.float32)
            ent_all = np.empty((rows,), dtype=np.float32)
            valid_all = np.empty((rows,), dtype=np.uint8)

            chunk_states = max(1, batch_size // cars)
            for s0 in range(0, m_states, chunk_states):
                s1 = min(m_states, s0 + chunk_states)
                n_chunk = s1 - s0
                idx = np.arange(s0, s1, dtype=np.int64)
                nxt = np.where(
                    next_same[idx], np.minimum(idx + 1, m_states - 1), idx
                )
                features = id_model.pair_features_all_agents(
                    states[s0:s1], states[nxt], cars
                )
                logits_np = id_model.predict_logits(
                    model, features, device=device, batch_size=batch_size
                )
                logits_t = torch.from_numpy(logits_np)
                log_probs = torch.log_softmax(logits_t, dim=-1)
                probs_t = log_probs.exp()
                conf_t, top1_t = torch.max(probs_t, dim=-1)
                ent_t = -(probs_t * log_probs).sum(dim=-1)

                r0 = s0 * cars
                r1 = s0 * cars + n_chunk * cars
                probs_all[r0:r1] = probs_t.numpy().astype(np.float16)
                top1_all[r0:r1] = top1_t.numpy().astype(np.uint8)
                conf_np = conf_t.numpy().astype(np.float32)
                conf_all[r0:r1] = conf_np
                ent_all[r0:r1] = ent_t.numpy().astype(np.float32)
                base_rows = np.repeat(base_valid[s0:s1], cars)
                conf_ok = conf_np.astype(np.float64) >= min_conf
                valid_all[r0:r1] = (base_rows & conf_ok).astype(np.uint8)

        valid_bool = valid_all.astype(bool)
        valid_rows = int(valid_bool.sum())
        if valid_rows > 0:
            conf_sum_valid += float(
                conf_all[valid_bool].astype(np.float64).sum()
            )
            ent_sum_valid += float(
                ent_all[valid_bool].astype(np.float64).sum()
            )

        psl_rel = f"shards/psl_{shard_index:05d}.psl1"
        psl_path = out_dir / psl_rel
        write_res = _write_psl_shard(
            psl_path,
            probs=probs_all,
            top1=top1_all,
            confidence=conf_all,
            entropy=ent_all,
            valid=valid_all,
            meta={
                "format": "PSL1",
                "dataset": str(args.dataset),
                "mode": mode_global,
                "cars_per_env": cars,
                "rows_per_state": cars,
                "state_count": m_states,
                "num_states": m_states,
                "rows": rows,
                "valid_rows": valid_rows,
                "min_confidence": min_conf,
                "row_layout": "state_major_agent_idx",
                "shard_index": shard_index,
                "rld1_file": rel,
                "rld1_sha256": rld_sha,
                "rld1_shard_sha256": rld_sha,
                "id_checkpoint_model_sha256": model_sha,
                "feature_version": id_model.FEATURE_VERSION,
            },
        )
        psl_shard_entries.append(
            {
                "file": psl_rel,
                "rows": rows,
                "valid_rows": valid_rows,
                "states": m_states,
                "bytes": int(write_res["bytes"]),
                "sha256": str(write_res["sha256"]),
                "rld1_shard": rel,
                "rld1_shard_sha256": rld_sha,
            }
        )
        total_states += m_states
        total_rows += rows
        total_valid += valid_rows

    assert cars_global is not None
    valid_fraction = float(total_valid / total_rows) if total_rows > 0 else 0.0
    mean_conf_valid = (
        float(conf_sum_valid / total_valid) if total_valid > 0 else 0.0
    )
    mean_ent_valid = (
        float(ent_sum_valid / total_valid) if total_valid > 0 else 0.0
    )

    psl_manifest: dict[str, Any] = {
        "format": "PSL1-DATASET",
        "version": 1,
        "dataset": str(args.dataset),
        "mode": mode_global,
        "cars_per_env": int(cars_global),
        "rows_per_state": int(cars_global),
        "total_states": int(total_states),
        "total_rows": int(total_rows),
        "valid_rows": int(total_valid),
        "valid_fraction": valid_fraction,
        "min_confidence": min_conf,
        "mean_confidence_valid": mean_conf_valid,
        "mean_entropy_valid": mean_ent_valid,
        "row_layout": "state_major_agent_idx",
        "id_checkpoint": {
            "path": str(args.id_checkpoint),
            "basename": Path(args.id_checkpoint).name,
            "model_sha256": model_sha,
            "model_config": dict(id_info["model_config"]),
            "input_dim": int(id_info["input_dim"]),
            "num_actions": int(id_info["num_actions"]),
            "feature_version": feature_version,
        },
        "rld1_content_sha256": rld1_content_sha,
        "rld1_manifest_sha256": contracts.sha256_file(manifest_path),
        "shards": psl_shard_entries,
        "device": str(device),
        "batch_size": batch_size,
        "torch_version": torch.__version__,
        "created_utc": id_model.utc_now(),
    }
    contracts.write_json_atomic(out_dir / "manifest.json", psl_manifest)

    print(
        f"[label_replays] shards={len(psl_shard_entries)} states={total_states} "
        f"rows={total_rows} valid={total_valid} "
        f"valid_fraction={valid_fraction:.4f} "
        f"mean_conf={mean_conf_valid:.4f} mean_entropy={mean_ent_valid:.4f} "
        f"out={out_dir}",
        flush=True,
    )
    return psl_manifest


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        run_labeling(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[label_replays] error: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
