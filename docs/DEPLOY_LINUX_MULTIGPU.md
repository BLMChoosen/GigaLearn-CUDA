# Deploying GigaLearn-CUDA on a Linux Multi-GPU Server (2x RTX 4000 Ada)

Copy/paste guide for Ubuntu 22.04/24.04 with **2x NVIDIA RTX 4000 Ada** (Ada Lovelace, `sm_89`,
about `$1.05/h`). The same steps work for N GPUs: use `--world-size N`.

> The Linux presets and the NCCL path were audited syntactically and compile-guarded
> (`#ifdef _WIN32` / `#ifdef GIGALEARN_ENABLE_NCCL`). They could **not** be built on the Windows
> development host, so run `ctest` (step 5) on the server before launching a long run.

## 1. System dependencies

```bash
sudo apt update
sudo apt install -y build-essential git cmake ninja-build python3 python3-pip python3-venv \
                    unzip wget pkg-config
nvidia-smi                      # driver must be >= 550 and show 2x RTX 4000 Ada
# CUDA Toolkit 12.4+ (nvcc) -- skip if `nvcc --version` already works
sudo apt install -y cuda-toolkit-12-4        # or install from the NVIDIA apt repo
export CUDA_HOME=/usr/local/cuda && export PATH=$CUDA_HOME/bin:$PATH
# NCCL for multi-GPU
sudo apt install -y libnccl2 libnccl-dev
python3 -m venv ~/venv && source ~/venv/bin/activate && pip install numpy pytest
```

## 2. LibTorch (Linux, CUDA)

Pick the LibTorch build whose CUDA version matches your toolkit (cu124 shown):

```bash
cd ~ && wget https://download.pytorch.org/libtorch/cu124/libtorch-cxx11-abi-shared-with-deps-latest.zip
unzip -q libtorch-cxx11-abi-shared-with-deps-latest.zip      # -> ~/libtorch
export LIBTORCH=$HOME/libtorch
export LD_LIBRARY_PATH=$LIBTORCH/lib:$LD_LIBRARY_PATH
```

## 3. Sources (sibling layout is required)

`GigaLearn-CUDA` builds RocketSim-CUDA from `../RocketSim` (sibling directory, read-only).

```bash
mkdir -p ~/work && cd ~/work
git clone <your RocketSim repo url> RocketSim
git clone <your GigaLearn-CUDA repo url> GigaLearn-CUDA     # or rsync from your workstation
cd GigaLearn-CUDA
```

## 4. Configure and build

```bash
# Single-GPU tests (no LibTorch):
cmake --preset linux-x64-ninja-release && cmake --build --preset linux-x64-ninja-release

# Trainer with LibTorch + NCCL (CMAKE_CUDA_ARCHITECTURES=89 is already set by the preset):
cmake --preset linux-x64-ninja-release-torch \
      -DCMAKE_PREFIX_PATH=$LIBTORCH -DGIGALEARN_ENABLE_NCCL=ON
cmake --build --preset linux-x64-ninja-release-torch
```

## 5. Tests

```bash
ctest --preset linux-x64-ninja-release --output-on-failure
ctest --preset linux-x64-ninja-release-torch --output-on-failure
python -m pytest tests/python -q
```

## 6. Replay conversion

```bash
# Smoke-test dataset (deterministic synthetic states, 1v1):
python tools/prepare_replays.py --generate-synthetic 50000 --mode 1v1 --output data/synth_1v1.bin

# Real data (pre-parsed .npy/.npz, e.g. rolvarild/high-level-rocket-league-replay-dataset):
python tools/prepare_replays.py --input "data/parsed/*.npy" --mode 1v1 --output data/ssl_1v1.bin
python tools/prepare_replays.py --inspect data/ssl_1v1.bin
```

## 7. Launch with 2 ranks (one process per GPU)

Edit `runs/ssl/config.json` (see `docs/CONFIG_SCHEMA.md`); it is hot-reloaded by every rank.

```bash
mkdir -p runs/ssl && cp docs/example_config.json runs/ssl/config.json
BIN=build/linux-x64-ninja-release-torch/gigalearn_cuda_train
COMMON="--mode 1v1 --num-envs 2048 --rollout-steps 64 --minibatch-size 32768 --epochs 3 \
  --hidden-dim 512 --num-layers 3 --layer-norm --cuda-graph --amp bf16 \
  --state-setter weighted --replay-file data/ssl_1v1.bin \
  --config runs/ssl/config.json --self-play --elo --save-versions --versions-dir runs/ssl/versions \
  --total-steps 2000000000 --world-size 2 --nccl-id-file runs/ssl/nccl.id"

rm -f runs/ssl/nccl.id
RANK=0 LOCAL_RANK=0 WORLD_SIZE=2 $BIN $COMMON --save runs/ssl/ckpt --metrics-file runs/ssl/metrics.jsonl \
    > runs/ssl/rank0.log 2>&1 &
RANK=1 LOCAL_RANK=1 WORLD_SIZE=2 $BIN $COMMON > runs/ssl/rank1.log 2>&1 &
wait
```

Notes:

- Rank 0 writes checkpoints, `metrics.jsonl` and is the only rank allowed to use `--render-env`.
- Each rank seeds with `seed + rank * 1000`; weights are broadcast from rank 0 at start and
  gradients are averaged with `ncclAllReduce` on the rank's own CUDA stream.
- Without NCCL (`-DGIGALEARN_ENABLE_NCCL=OFF`) `--world-size 1` runs as a clean single-GPU job.
- `--rank/--local-rank/--world-size` flags override the `RANK/LOCAL_RANK/WORLD_SIZE` env vars.

## 8. LLM supervisor (run alongside the trainer)

```bash
# Safe rule-based/dry-run first (writes runs/ssl/decision_log.md, never edits config):
python tools/supervisor.py --dry-run --metrics runs/ssl/metrics.jsonl --config runs/ssl/config.json \
    --log runs/ssl/decision_log.md --save-dir runs/ssl/ckpt

# Rule-based with real edits + auto-rollback to the best ELO checkpoint:
python tools/supervisor.py --mode rule --metrics runs/ssl/metrics.jsonl --config runs/ssl/config.json \
    --log runs/ssl/decision_log.md --save-dir runs/ssl/ckpt --cooldown-updates 20

# LLM (any OpenAI-compatible endpoint, or --opencode-cmd "opencode run ..."):
export OPENAI_API_KEY=...
python tools/supervisor.py --mode llm --api-base https://api.openai.com/v1 --model gpt-4.1 \
    --metrics runs/ssl/metrics.jsonl --config runs/ssl/config.json \
    --log runs/ssl/decision_log.md --save-dir runs/ssl/ckpt
```

The supervisor enforces a cooldown, at most 1-2 small changes per window, validates every edit
against the same ranges as the C++ clamp, and rolls back automatically when ELO drops after a change.

## 9. Monitoring and troubleshooting

```bash
watch -n 5 nvidia-smi
tail -f runs/ssl/rank0.log
tail -n 1 runs/ssl/metrics.jsonl | python -m json.tool
```

- `cannot find nccl.h`: `sudo apt install libnccl-dev`, or pass `-DNCCL_INCLUDE_DIR=... -DNCCL_LIBRARY=...`.
- Ranks hang at start: delete a stale `runs/ssl/nccl.id` and relaunch both ranks together.
- `libtorch_cuda.so` not found at run time: re-export `LD_LIBRARY_PATH=$LIBTORCH/lib`.
- Out of VRAM (20 GB per card): lower `--num-envs` or `--minibatch-size`.
