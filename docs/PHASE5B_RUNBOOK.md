# Phase 5B L40S Runbook — Replay Dataset → Inverse Dynamics → BC Stage 1 → Stage 2 Handoff

Step-by-step operational book for running the Phase 5B imitation pipeline on the Linux/L40S server.
It follows the phased flow of the Phase 5B plan:

- **Gate 5B-1 (dry-run):** 2k–5k 1v1 replays end-to-end, validating formats, ID gate, PSL1, BC
  training, `.npz` import, and `--eval-only` simulator evaluation.
- **Gate 5B-2 (scale):** if Gate 5B-1 passes, scale to the desired 1v1 subset (up to 48.5k replays,
  ~37.5 GB raw) and produce the final BC checkpoint + reports for Stage 2 handoff.

> **Never download the replay dataset on the local Windows workstation.** All dataset downloads and
> training commands in this runbook run on the Linux server. Local Windows validation uses only the
> 300 existing replays in `build/data/replays_1v1/` / synthetic fixtures.
>
> **License warning:** the public replay dataset declares its license as **"Unknown"**. Confirm
> intended usage with the user before publishing or redistributing the raw replays or derived
> `RLD1`/`IDG1`/`PSL1`/`GLR1` artifacts and checkpoints.

Related docs: [PHASE5B_IMITATION.md](PHASE5B_IMITATION.md) (formats, obs contract, thresholds),
[CONFIG_SCHEMA.md](CONFIG_SCHEMA.md) (CLI flags and Stage 2 configs),
[ENVIRONMENT.md](ENVIRONMENT.md#l40s--python-offline-training-toolchain-phase-5b),
[DECISIONS.md](DECISIONS.md) (ADR-010), [BENCHMARKS.md](BENCHMARKS.md#phase-5b--imitation-pipeline-measurements).

---

## 0. Environment Prep (Ubuntu / L40S)

Target image: Ubuntu 22.04/24.04 x64, NVIDIA L40S (`sm_89`, matches the Linux preset default
`CMAKE_CUDA_ARCHITECTURES=89`), driver new enough for CUDA 13.4, CUDA Toolkit 13.4 (`nvcc`), Python
3.11+ (3.11–3.14 tested for tools), `rrrocket` 0.11.9.

### 0.1 One-command setup

```bash
cd ~/work/GigaLearn-CUDA
chmod +x tools/setup_linux_server.sh

# Baseline (existing behavior): apt, CUDA 13.4 if nvcc missing, venv (nanobind/numpy/pytest/rrrocket),
# LibTorch 2.16.0+cu134, sibling RocketSim, both Linux presets + CTest + pytest.
./tools/setup_linux_server.sh

# Fast path on a preconfigured image (common on cloud L40S images that already ship driver/CUDA/apt):
./tools/setup_linux_server.sh --skip-apt --skip-cuda

# Phase 5B imitation environment check (venv, numpy, pytest, rrrocket, disk/RAM, printed versions;
# does NOT install torch unless a wheel/index is explicitly requested):
./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation

# Optional: also install a PyTorch GPU wheel compatible with the L40S driver. Replace <cuda-tag>
# and version with the wheel that exists on the PyTorch index for the server (e.g. cu128/cu130/cu134):
./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation \
  --torch-wheel "torch==<version>+<cuda-tag>" \
  --torch-index-url "https://download.pytorch.org/whl/<cuda-tag>"
# Equivalent via environment:
#   IMIT_TORCH_SPEC="torch==..." IMIT_TORCH_INDEX_URL="https://download.pytorch.org/whl/<tag>" \
#     ./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation
```

`tools/setup_linux_server.sh` options relevant to Phase 5B:

| Flag | Effect |
| :--- | :--- |
| `--with-imitation`, `--imit` | Verify the Phase 5B Python environment: activate/create `~/.venvs/gigalearn`, ensure `numpy`/`pytest` are present, verify `rrrocket`, check free disk (`--min-disk-gb`, default 50; warning only) and RAM, print Python/NumPy/pytest/torch/rrrocket versions. Torch is not installed unless explicitly requested. |
| `--torch-wheel <spec>` | Pip requirement spec or local wheel path for PyTorch (e.g. `"torch==2.16.0+cu134"` or `/path/torch.whl`); implies `--with-imitation` and installs into the venv. Also via `IMIT_TORCH_SPEC`. |
| `--torch-index-url <url>` | Index URL passed to pip when installing torch (e.g. `https://download.pytorch.org/whl/cu134`); if no spec is given, installs `torch` from that index. Implies `--with-imitation`. Also via `IMIT_TORCH_INDEX_URL`. |
| `--min-disk-gb <N>` | Minimum free GiB at the repo/work root before a warning is printed (default `50`). Recommended: ≥ 20 GiB for the 2k dry-run, ≥ 180–220 GiB for full 1v1 when keeping raw + RLD1 + PSL1 (see §1). |
| `--skip-apt`, `--skip-cuda`, `--skip-libtorch`, `--skip-rrrocket`, `--skip-build`, `--gpus`, `--nccl`, `--no-nccl` | Existing options, unchanged. |

The script is idempotent/safe to re-run. It keeps the existing venv path contract
`~/.venvs/gigalearn` (override with `VENV_DIR`).

### 0.2 Python venv and PyTorch wheel compatibility (R5)

Manual equivalent if you prefer to manage the venv yourself:

```bash
source ~/.venvs/gigalearn/bin/activate
python --version                       # 3.11+ expected
python -m pip install --upgrade pip wheel
python -m pip install numpy pytest     # rrrocket binary is installed into ~/.venvs/gigalearn/bin
python -m pip install "torch==<version>+<cuda-tag>" --index-url "https://download.pytorch.org/whl/<cuda-tag>"
python - <<'PY'
import torch, numpy, pytest, sys
print("python", sys.version.split()[0])
print("numpy", numpy.__version__, "pytest", pytest.__version__)
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
PY
```

**ABI rule (R5):** the offline Python/PyTorch venv is **isolated** from the C++/LibTorch build.
- The trainer links standalone LibTorch `2.16.0+cu134` at `~/libtorch-cu134` (or `LIBTORCH_DIR`)
  against CUDA Toolkit 13.4.
- **Never** point `CMAKE_PREFIX_PATH`, `LIBTORCH`, or `LD_LIBRARY_PATH` at the Python venv's torch
  package, and never link a CUDA-12.8 wheel into the CUDA-13.4 C++ binary (or vice versa). The
  Python wheels are only used by `tools/imit/*.py` for offline ID/BC training and labeling.
- Verify the wheel's `torch.version.cuda` matches a driver that can load it on the L40S
  (`torch.cuda.is_available() == True`). If no compatible wheel exists for the server driver, use
  the C++/LibTorch fallback path from the plan (or an isolated alternative environment); do not mix
  ABIs in the native build.
- The `LIBTORCH` and `LD_LIBRARY_PATH` exports below are only for running the C++ binaries:

```bash
export LIBTORCH="$HOME/libtorch-cu134"
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
```

### 0.3 `rrrocket`

The setup script installs `rrrocket` `0.11.9` into `~/.venvs/gigalearn/bin/rrrocket`. Replay tools
locate it via `RRROCKET` or `PATH`:

```bash
export RRROCKET="$HOME/.venvs/gigalearn/bin/rrrocket"
"$RRROCKET" --help >/dev/null && echo "rrrocket OK"
```

### 0.4 Preflight (run before any dataset work)

```bash
cd ~/work/GigaLearn-CUDA
source ~/.venvs/gigalearn/bin/activate
export RRROCKET="$HOME/.venvs/gigalearn/bin/rrrocket"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvcc --version
python --version
python -c "import numpy, pytest; print('numpy', numpy.__version__, 'pytest', pytest.__version__)"
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.is_available())" || \
  echo "WARNING: torch not installed yet (install a compatible wheel before train_id/train_bc)"

# Both Linux presets must pass before long runs:
ctest --preset linux-x64-ninja-release --output-on-failure
# If the torch/LibTorch build exists:
export LIBTORCH="$HOME/libtorch-cu134"
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
ctest --preset linux-x64-ninja-release-torch --output-on-failure
python -m pytest tests/python -q
```

If the binaries are not built yet, run `cmake --preset linux-x64-ninja-release &&
cmake --build --preset linux-x64-ninja-release -j"$(nproc)"`, and similarly for
`linux-x64-ninja-release-torch` with `-DCMAKE_PREFIX_PATH="$LIBTORCH"`, or let the setup script build
them (omit `--skip-build`). Record the server's actual GPU/driver/CUDA/Python/PyTorch versions in
`docs/ENVIRONMENT.md` (L40S placeholders section).

---

## 1. Disk, Memory & Time Estimates

### 1.1 Raw dataset sizes (from the Phase 5B plan)

| Mode | Replays (full corpus) | Raw `.replay` size |
| :--- | ---: | ---: |
| `1v1` | ~48.5k | **~37.5 GB** |
| `2v2` | ~52.3k | **~55 GB** |
| `3v3` | ~45.6k | **~75.9 GB** |
| **All** | ~146k | **~183 GB** |

### 1.2 Derived artifact size formulas (from frozen formats; estimates, not measurements)

Let `M ≈ 15 * duration_s` be the number of 15 Hz states per replay, `C = cars_per_env`, and
`F = 9 + 14*C` (`F = 37` for 1v1).

| Artifact | Bytes per unit | 1v1 estimate per ~300 s replay | Dry-run 2k (1v1) | Full 48.5k (1v1) |
| :--- | :--- | ---: | ---: | ---: |
| Raw `.replay` | measured corpus average | ~0.77 MB (37.5 GB / 48.5k) | ~1.5 GB | ~37.5 GB |
| `RLD1` | `4F + 4 + 1 + 2 + 4 = 159 B/state` (1v1) | **~0.7–1 MB** (plan baseline) | ~1.4–2 GB | ~34–49 GB (plan: ~0.7–1 MB/replay) |
| `PSL1` | `C × (90×2 + 1 + 4 + 4 + 1) = 380 B/state` (1v1) | ~1.7 MB | ~3.4 GB | ~83 GB |
| Curated `GLR1` | `4F = 148 B/state` (1v1) | ~0.67 MB before filtering | ~1.3 GB | ~32 GB before filtering |
| `IDG1` | `8F + 3 = 299 B/row` (1v1), one row per (env step, car) | per row | ~6 MB per 20k rows | ~6 MB per 20k rows |

Notes:

- The `PSL1` estimate is derived from the frozen `[M_psl, 90]` `float16` layout
  (`M_psl = M_rld1 * C`); it is not a measured number. Delete or archive intermediate `PSL1` after
  BC training if disk is tight (it can be regenerated from `RLD1` + `id_ckpt`).
- `IDG1` size is `rows × (8F + 3)` bytes (1v1: 299 B/row). `gigalearn_cuda_id_data --steps S` is the
  **total number of recorded per-agent rows** (not env steps; manifest records `steps`,
  `total_transitions`, and `steps_is_total_transitions=true`), so the plan's `--steps 20000` is
  only ~6 MB for 1v1. Increase `--steps` (and optionally `--shard-size`) if the ID gate needs more
  labeled data; delete old `IDG1` shards once the ID model is trained. The generator resumes if
  `<out>/manifest.json` already holds a valid dataset with `total_transitions >= --steps` for the
  same mode; use `--overwrite` to regenerate a larger/different dataset in place.
- **Cleanup policy:** keep `manifest.json` + `id_ckpt/` + `bc_ckpt/` + reports permanently. You may
  delete raw replays after `RLD1` shards and manifests are verified (re-download is expensive), and
  delete `PSL1`/`IDG1` intermediates after Stage 1 is finished. `tools/replay_dataset.py` writes
  atomically; a crashed run leaves `.tmp` files only, which are safe to remove when no process is
  running (`find data -name '*.tmp' -delete`). Never edit manifests by hand; re-running with the
  same `--out` resumes from processed replays/shards.
- **RAM / workers:** `rrrocket` parses each replay as a subprocess; memory scales with
  `--workers` and the largest replay JSON. Start with `--workers 8`–`16` on the L40S, watch
  `free -h`/`htop` (keep at least ~8 GiB free and avoid swap), and lower `--workers` if RSS grows.
  `train_id.py`/`train_bc.py` use GPU VRAM; batch size is limited by the L40S 48 GB VRAM (large
  batches with AMP `bf16` are expected to fit).
- **Time:** no time numbers are fabricated here. Measure throughput during Gate 5B-1 and fill the
  Phase 5B table in [BENCHMARKS.md](BENCHMARKS.md#phase-5b--imitation-pipeline-measurements):
  replays/s ingestion, ID training steps/s, labeling rows/s, BC steps/s. Scale linearly by replay
  count to project the full 1v1 run. Use `nohup`/`tmux`/`screen` for long jobs and log to files.

### 1.3 Phased flow

1. **Gate 5B-1:** download 2,000–5,000 1v1 replays → `RLD1` + `GLR1` → ID gate → `PSL1` → short BC →
   `.npz` import → `--eval-only` report. Stop and fix if any gate item fails.
2. **Gate 5B-2:** expand to the full 1v1 subset (up to 48.5k), regenerate/augment `RLD1` (resume
   keeps existing shards; reuse `id_ckpt`), label, train BC to a final checkpoint, evaluate, and
   produce the Stage 2 handoff report. 2v2/3v3 are optional follow-ups (repeat with
   `--mode 2v2`/`3v3`).

---

## 2. Exact Commands (Steps 1–8)

All commands assume:

```bash
cd ~/work/GigaLearn-CUDA
source ~/.venvs/gigalearn/bin/activate
export RRROCKET="$HOME/.venvs/gigalearn/bin/rrrocket"
export LIBTORCH="$HOME/libtorch-cu134"
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
```

Paths for the dry-run use `2k`; for Gate 5B-2 substitute `full` (or your chosen tag) and adjust
`--limit`. Scripts owned by W1–W4 are authoritative for extra optional flags (`--help`).

### Step 1 — Download the 1v1 dry-run subset (server-side only)

```bash
# 2,000 replays 1v1 (use --limit 5000 if disk/time allow; both are valid Gate 5B-1 sizes).
# --resume skips already-complete files and retries partial .part downloads.
python tools/download_replays.py --mode 1v1 --limit 2000 --out data/raw/1v1 --resume
```

The downloader uses the public Kaggle file API (default dataset
`rolvarild/high-level-rocket-league-replay-dataset`; `--dataset owner/slug` to override), verifies
file sizes, supports parallel downloads (`--workers`, default 8), `--resume`, and `--list`/`--dry-run`
planning. Re-run the same command with `--resume` to continue an interrupted download.

### Step 2 — Build `RLD1` shards + manifest + curated `GLR1`

```bash
python tools/replay_dataset.py --input "data/raw/1v1/*.replay" --mode 1v1 --workers 16 \
  --out data/rld1_1v1_2k --tick-skip 8 --oversample-aerial 2.5

# Inspect curated GLR1 export (written to <out>/glr/1v1_curated.bin; see manifest["glr_exports"]):
python tools/prepare_replays.py --inspect data/rld1_1v1_2k/glr/1v1_curated.bin
```

Shards are written to data/rld1_1v1_2k/shards/shard_*.rld1; add `--resume` to continue an
interrupted run, or let the tool auto-resume when a partial progress.jsonl exists without
manifest.json. Without resume the known output artifacts are overwritten cleanly. Validate the
manifest counts, rejected reasons, category counts, oversample weights, and shards[].sha256 before
moving on. The curated GLR1 is also the fallback input if the ID gate fails.

### Step 3 — Generate `IDG1`, train inverse dynamics, check the gate

```bash
./build/linux-x64-ninja-release/gigalearn_cuda_id_data --mode 1v1 --num-envs 1024 --steps 20000 \
  --out data/idg1_1v1
python tools/imit/train_id.py --data data/idg1_1v1 --out id_ckpt --epochs 5 --amp bf16
```

Note: `gigalearn_cuda_id_data --steps 20000` is the **total number of recorded per-agent rows**
(not environment steps), so this plan command emits 20,000 rows (~6 MB for 1v1). Check
`data/idg1_1v1/manifest.json` for `steps`/`total_transitions`, shards, and mutator/action
distribution; raise `--steps` (e.g. 500k–2M rows) if the gate needs more labeled data. If
`<out>/manifest.json` already holds a valid dataset with `total_transitions >= --steps` the
generator exits 0; otherwise use a fresh `--out` or `--overwrite`.

### Step 4 — Pseudo-label the replay dataset (`PSL1`)

```bash
python tools/imit/label_replays.py --dataset data/rld1_1v1_2k --id-checkpoint id_ckpt \
  --out data/psl_1v1_2k
```

This is deterministic for a fixed `id_ckpt` + `RLD1` on the same device (shard bytes and manifest
except `created_utc`); each shard is written atomically (`shards/psl_00000.psl1` aligned with the
RLD1 shard order). It can be recomputed later without touching `RLD1`.

### Step 5 — Train BC and evaluate offline

```bash
python tools/imit/train_bc.py --config configs/stage1_bc_1v1.json --dataset data/rld1_1v1_2k \
  --pseudo data/psl_1v1_2k --out bc_ckpt --amp bf16
python tools/imit/evaluate_bc.py --checkpoint bc_ckpt --out report.json
```

`configs/stage1_bc_1v1.json` is the Stage 1 BC config (mode 1v1, architecture 5A-compatible:
`[1024,1024,512,512]` hidden, `silu`, LayerNorm, residual enabled by default; optimizer LR 3e-4
cosine, val split, pseudo-label soft/hard loss, label smoothing, oversampling sampler). Keep the
architecture in the config aligned with the metadata written into `bc_ckpt/policy.npz`: the C++
import in Step 6 validates `hidden-dims`/`activation`/`layer-norm`/`residual`/`shared-head` against
it. Checkpoints/resume live inside `bc_ckpt/`.

### Step 6 — Import `.npz` into the C++ trainer and evaluate in the simulator

```bash
./build/linux-x64-ninja-release-torch/gigalearn_cuda_train --mode 1v1 --num-envs 128 \
  --rollout-steps 16 --total-steps 4096 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --eval-only --guard-eval --guard-episodes 16 \
  --init-policy-weights bc_ckpt/policy.npz \
  --eval-report runs/eval_bc.json
```

- Topology flags **must** match the exported `.npz` metadata (check `python -c` on metadata or the
  BC train log; adjust flags if `stage1_bc_1v1.json` was customized).
- `--resume` must **not** be combined with `--init-policy-weights`; both together are rejected.
- `--eval-only` requires `--guard-eval` and performs deterministic guard evaluation with **no PPO
  updates**, writing `runs/eval_bc.json` (guard/freestyle metrics, NaN count, VRAM).
- Optional RLBot smoke after the bridge update: export/load `bc_ckpt/policy.npz` in `RLBot-CUDA`
  and run a short offline match (see `RLBot-CUDA/README.md` and ADR-010).

### Step 7 — Stage 2 handoff (PPO fine-tuning + supervisor)

```bash
mkdir -p runs/stage2_1v1
cp configs/stage2_1v1.json runs/stage2_1v1/config.json

./build/linux-x64-ninja-release-torch/gigalearn_cuda_train --mode 1v1 \
  --num-envs 1024 --rollout-steps 64 --total-steps 20000000 --minibatch-size 16384 --epochs 3 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --config runs/stage2_1v1/config.json \
  --init-policy-weights bc_ckpt/policy.npz \
  --freeze-policy-updates 50 --policy-lr 1e-5 --critic-lr 3e-4 \
  --lr-schedule cosine --lr-final 1e-5 \
  --guard-eval --guard-interval 25 --guard-episodes 100 --guard-envs 64 \
  --cuda-graph --amp bf16 --state-setter weighted \
  --replay-file data/rld1_1v1_2k/glr/1v1_curated.bin \
  --save runs/stage2_1v1/ckpt --metrics-file runs/stage2_1v1/metrics.jsonl \
  > runs/stage2_1v1/train.log 2>&1 &

python tools/supervisor.py --mode rule \
  --metrics runs/stage2_1v1/metrics.jsonl --config runs/stage2_1v1/config.json \
  --log runs/stage2_1v1/decision_log.md --save-dir runs/stage2_1v1/ckpt \
  --rollback-guard-drop 0.15 --cooldown-updates 20 --poll-seconds 30
```

`configs/stage2_1v1.json` (and `configs/stage2_2v2.json` for 2v2) use a setup-heavy mixed curriculum
over the 13 mutators, designed around a 60% setup / 40% normal emphasis (shipped templates:
setups `aerial` 0.10, `air_dribble` 0.10, `double_tap` 0.05, `wall_play` 0.05,
`wall_air_dribble` 0.10, `backboard_double_tap` 0.10, `hood_flick_musty` 0.10 = 0.60; normal
`kickoff` 0.10, `fuzzed_kickoff` 0.05, `random` 0.05, `shot_striker` 0.08, `save_defense` 0.04,
`replay` 0.08 = 0.40; `policy_lr 1e-5`, `critic_lr 3e-4`, `shared_head_lr 1e-5`). See `docs/PHASE5B_IMITATION.md` §8 and `docs/CONFIG_SCHEMA.md` for details. Prefer starting Stage 2 with a short validation run
(e.g. `--total-steps 5000000`–`20000000` with `--freeze-policy-updates` and guard eval) before
committing to a long run; use `--resume runs/stage2_1v1/ckpt` to continue and
`nohup`/`tmux` for persistence.

### Step 8 — Scale out (Gate 5B-2) and cleanup

Only after Gate 5B-1 passes:

```bash
# Full 1v1 download (resume-safe; ~37.5 GB raw):
python tools/download_replays.py --mode 1v1 --out data/raw/1v1 --resume
# Convert to RLD1 (re-run over the same directory; manifests/shards retry atomically):
python tools/replay_dataset.py --input "data/raw/1v1/*.replay" --mode 1v1 --workers 16 \
  --out data/rld1_1v1_full --tick-skip 8 --oversample-aerial 2.5
python tools/prepare_replays.py --inspect data/rld1_1v1_full/glr/1v1_curated.bin

# Reuse the ID checkpoint if the gate passed and its distribution matches; otherwise retrain:
python tools/imit/train_id.py --data data/idg1_1v1 --out id_ckpt --epochs 5 --amp bf16
python tools/imit/label_replays.py --dataset data/rld1_1v1_full --id-checkpoint id_ckpt \
  --out data/psl_1v1_full
python tools/imit/train_bc.py --config configs/stage1_bc_1v1.json --dataset data/rld1_1v1_full \
  --pseudo data/psl_1v1_full --out bc_ckpt_full --amp bf16
python tools/imit/evaluate_bc.py --checkpoint bc_ckpt_full --out report_full.json

./build/linux-x64-ninja-release-torch/gigalearn_cuda_train --mode 1v1 --num-envs 128 \
  --rollout-steps 16 --total-steps 4096 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --eval-only --guard-eval --guard-episodes 16 \
  --init-policy-weights bc_ckpt_full/policy.npz --eval-report runs/eval_bc_full.json
```

Cleanup after Gate 5B-2 artifacts are copied/archived:

- Keep: `data/rld1_1v1_full/manifest.json` (and shards if space allows),
  `data/rld1_1v1_full/glr/1v1_curated.bin`, `id_ckpt/`, `bc_ckpt_full/`, `report_full.json`,
  `runs/eval_bc_full.json`, manifests/reports.
- Optional delete to reclaim disk: `data/psl_1v1_*` (regenerable), intermediate `IDG1` shards
  (regenerable with the same seed), `.tmp` leftovers, and raw `.replay` files once `RLD1` is
  verified/archived.
- Do not delete provenance files; the BC `.npz` metadata references dataset/pseudo-label hashes.

---

## 3. W0 ID Gate Spike & Fallback

### 3.1 Gate fields (`id_ckpt/metrics.json`)

`tools/imit/train_id.py` writes held-out metrics and hoisted gate fields to
`id_ckpt/metrics.json`. The formal W0 gate is
`(global_top1 >= 0.65 and aerial_top1 >= 0.60) or (global_top3 >= 0.85)`.

| Field in `metrics.json` | Meaning | Provisional threshold |
| :--- | :--- | :--- |
| `val.top1` / `global_top1` | Held-out global top-1 accuracy over the 90 actions | `>= 0.65` |
| `val_aerial.top1` / `aerial_top1` | Held-out top-1 accuracy on the aerial subset (nullable if no aerial rows) | `>= 0.60` |
| `val.top3` / `global_top3` | Held-out global top-3 accuracy | `>= 0.85` |
| `gate_passed` | Convenience bool written by `id_model.build_gate_fields`: `global_top1 >= 0.65 or global_top3 >= 0.85` | must be `true` |
| `gate_aerial_passed` | `aerial_top1 >= 0.60` (nullable if no aerial rows) | required when passing via top-1 without top-3 |
| `gate_global_top1_min`, `gate_aerial_top1_min`, `gate_top3_min` | Frozen provisional thresholds (`0.65`, `0.60`, `0.85`) echoed in the file | reference |

Gate 5B-1 check (use the full formula, not `gate_passed` alone):

```bash
python - <<'PY'
import json, math
m = json.load(open("id_ckpt/metrics.json"))
top1 = float(m.get("global_top1", m["val"]["top1"]))
top3 = float(m.get("global_top3", m["val"]["top3"]))
aerial = m.get("aerial_top1")
if aerial is None:
    aerial = m.get("val_aerial", {}).get("top1")
vals = [v for v in (top1, top3) if v is not None]
assert all(math.isfinite(v) for v in vals), "non-finite ID metrics"
assert aerial is None or math.isfinite(float(aerial)), "non-finite aerial metric"
gate_met = (top1 >= 0.65 and aerial is not None and float(aerial) >= 0.60) or top3 >= 0.85
print(f"global_top1={top1:.4f} aerial_top1={aerial} global_top3={top3:.4f} "
      f"gate_passed={m.get('gate_passed')} gate_met={gate_met}")
assert gate_met, "ID gate not met: activate state-only fallback (runbook §3.3)"
PY
```

Provisional gate numbers are documented in `docs/PHASE5B_IMITATION.md` §6; record the measured
values in `docs/BENCHMARKS.md` and ADR-010 after the spike. Do not edit thresholds in
`tools/imit/contracts.py`/`tools/imit/id_model.py` to force a pass.

### 3.2 Minimal spike sequence

```bash
# Small labeled simulator dataset first (increase later to the plan command 1024 envs / 20000 steps):
./build/linux-x64-ninja-release/gigalearn_cuda_id_data --mode 1v1 --num-envs 256 --steps 2000 \
  --out data/idg1_spike
python tools/imit/train_id.py --data data/idg1_spike --out id_ckpt_spike --epochs 5 --amp bf16
cat id_ckpt_spike/metrics.json
```

Check the fields and the formula above; also inspect the labeler confidence/entropy distribution on
a small RLD1 sample:

```bash
python tools/imit/label_replays.py --dataset data/rld1_1v1_2k --id-checkpoint id_ckpt_spike \
  --out data/psl_spike
python - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "tools")
from imit import contracts as c
root = Path("data/psl_spike")
paths = c.iter_shard_paths(root, "psl1")
valid = total = 0
conf_sum = 0.0
for p in paths:
    arr, meta = c.load_psl1(p)
    v = arr["valid"].astype(bool)
    valid += int(v.sum()); total += int(v.size)
    if v.any():
        conf_sum += float(arr["confidence"][v].sum())
print(f"PSL1 validation fraction={valid/total if total else 0:.3f}, mean_conf={conf_sum/max(valid,1):.3f}")
PY
```

### 3.3 If the gate fails — state-only fallback

1. Record the measured `global_top1`/`aerial_top1`/`global_top3`/`gate_passed`/
   `gate_aerial_passed` and failure reason in `docs/BENCHMARKS.md` (and the run log).
2. Do **not** run BC on unreliable pseudo-labels. Instead train directly with the curated `GLR1`
   from Step 2 through `ReplayStateSetter` and the Stage 2 config:

```bash
mkdir -p runs/fallback_1v1
cp configs/stage2_1v1.json runs/fallback_1v1/config.json
./build/linux-x64-ninja-release-torch/gigalearn_cuda_train --mode 1v1 \
  --num-envs 1024 --rollout-steps 64 --total-steps 20000000 --minibatch-size 16384 --epochs 3 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --state-setter weighted --replay-file data/rld1_1v1_2k/glr/1v1_curated.bin \
  --config runs/fallback_1v1/config.json \
  --guard-eval --guard-interval 25 --guard-episodes 100 --cuda-graph --amp bf16 \
  --save runs/fallback_1v1/ckpt --metrics-file runs/fallback_1v1/metrics.jsonl
```

   Ensure `mutator_weights.replay` is non-zero (the Stage 2 templates set it to `0.08`) and keep
   guard eval enabled; then continue with the Stage 2 supervisor as in Step 7.
3. Optional improvement path: enrich ID features (state deltas, quaternion deltas, previous state,
   forward consistency), generate more diverse `IDG1` (aerial-heavy mutators), and retry the gate
   in a later iteration. The fallback is a valid Stage 1 outcome when documented honestly.

---

## 4. Gate Checklists

### Gate 5B-1 — Dry-run pipeline (2k–5k 1v1)

- [ ] `tools/setup_linux_server.sh` `/ --with-imitation` completed; disk/RAM warnings reviewed;
      `nvidia-smi`, `nvcc`, Python/torch versions recorded; CTest both presets + `pytest` pass.
- [ ] `data/raw/1v1` has ~2,000–5,000 replays downloaded server-side (no local download).
- [ ] `RLD1` manifest exists with shard list, sha256s, counts by phase/category, rejected reasons;
      `load_rld1` succeeds on every shard and arrays are finite; `category_counts` non-trivial.
- [ ] Curated `GLR1` inspects cleanly with `prepare_replays.py --inspect` (buckets populated).
- [ ] ID model trained (`id_ckpt/`); `id_ckpt/metrics.json` has finite `global_top1`, `aerial_top1`,
      `global_top3`, `gate_passed`, `gate_aerial_passed`; full gate formula met (§3.1) **or**
      fallback explicitly activated and documented.
- [ ] `PSL1` shards valid (`load_psl1`), `M_psl == C * M_rld1` per parallel shard, valid fraction and
      confidence/entropy distribution recorded (investigate if very low, e.g. < ~0.3 valid — this
      is a diagnostic guidance, not a frozen threshold).
- [ ] BC trained (`bc_ckpt/policy.npz` finite, metadata complete, topology matches config);
      `evaluate_bc.py` report has finite metrics (accuracy > 1/90 chance, CE, per-category).
- [ ] C++ `--init-policy-weights` loads the `.npz` (or rejects a mismatched topology cleanly);
      `--eval-only --guard-eval --guard-episodes 16 --eval-report runs/eval_bc.json` writes a JSON
      with finite `guard_*`/freestyle metrics and `nan_count == 0`.
- [ ] Measurements for `docs/BENCHMARKS.md` Phase 5B table captured (throughput, valid fraction,
      BC val metrics, eval-only metrics, VRAM).
- [ ] All 5 read-only oracle repos clean under `git status --porcelain` (if on the shared
      workstation).

### Gate 5B-2 — Scale (full 1v1, optional 2v2)

- [ ] Gate 5B-1 passed and measurements archived.
- [ ] Full 1v1 subset processed (or chosen budget subset) with complete manifest; rejected counts
      explained; `GLR1` inspected.
- [ ] ID gate still passes on the full data (or reused valid checkpoint with matching distribution);
      `PSL1` regenerated for the full `RLD1` with manifest provenance hashes.
- [ ] Final BC checkpoint (`bc_ckpt_full/policy.npz` + metadata) and `report_full.json` produced;
      offline metrics finite and improved/consistent versus dry-run.
- [ ] `--eval-only` simulator report (`runs/eval_bc_full.json`) has finite metrics, `nan_count=0`,
      non-zero touches, and guard/freestyle numbers; VRAM stable.
- [ ] Stage 2 handoff command ready (`configs/stage2_1v1.json` + `--init-policy-weights` +
      `--freeze-policy-updates` + LRs + guard eval + supervisor); short Stage 2 validation run
      starts from BC weights, writes checkpoints, and resumes cleanly.
- [ ] Disk cleanup plan executed (raw/PSL1/IDG1 optional), artifacts/reports copied off the server
      or archived.

---

## 5. Config Notes

| File | Role | Notes |
| :--- | :--- | :--- |
| `configs/stage1_bc_1v1.json` | Stage 1 BC training config (`train_bc.py --config`) | 1v1, `obs_dim=89`; default architecture mirrors Phase 5A (`[1024,1024,512,512]`, `silu`, LayerNorm, `residual=true`); optimizer/LR schedule/AMP/validation/oversampling settings; architecture must match `.npz` metadata and the C++ flags used in Step 6. |
| `configs/stage2_1v1.json` | Stage 2 dynamic `config.json` for 1v1 PPO warm-start | 60% setup / 40% normal mutator mix across the 13 Phase 5A mutators; `replay_bucket_weights` for curated `GLR1`; safe to copy into the run directory for supervisor hot-reload. |
| `configs/stage2_2v2.json` | Stage 2 dynamic `config.json` for 2v2 PPO warm-start | Same 60/40 group split; use `--mode 2v2` with a 2v2 BC policy (`obs_dim=127`). |

Stage 2 command rules: pass `--config runs/<name>/config.json` (a copy, not the template in place)
when running `tools/supervisor.py`; keep `--hidden-dims/--activation/--layer-norm/--residual/
--shared-head` identical to the BC export; use `--freeze-policy-updates` + `--policy-lr 1e-5
--critic-lr 3e-4` for warm-up and the existing guard rollback (`--rollback-guard-drop 0.15`).
