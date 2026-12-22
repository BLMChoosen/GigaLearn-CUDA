# Deploying GigaLearn-CUDA on Linux (1..N NVIDIA GPUs)

Copy/paste guide for deploying GigaLearn-CUDA on Linux x64 with one or more NVIDIA GPUs.
The build uses CUDA Toolkit `13.4` and standalone LibTorch `2.16.0+cu134`; the default Linux
preset targets `sm_89` and can be overridden for any supported compute capability
with `-DCMAKE_CUDA_ARCHITECTURES=<arch>` (for example `89`, `120`). The same steps work for
one GPU (`--world-size 1`) or N GPUs (`--world-size N` with NCCL).

> **Verification status:** the Linux sources, POSIX `RocketSimVis` sockets, Linux CMake presets,
> and the NCCL path are compile-verified in hosted Ubuntu 24.04 CI (`nvidia/cuda:13.4.1-devel-ubuntu24.04`
> + LibTorch `2.16.0+cu134` + `-DGIGALEARN_ENABLE_NCCL=ON`). GPU execution (`ctest` / training) depends
> on the target machine's driver and GPU — always run step 5 first.

## 0. Sizing and GPUs

- A single GPU (`--world-size 1`) needs no NCCL and has the lowest communication overhead.
  The trainer allocates ~`50-100 MiB` of VRAM for the default `256x256` MLP; larger networks
  (`--hidden-dim 512/1024`), self-play snapshots, and replay buffers increase VRAM use.
- Multi-GPU (`--world-size N`) runs one process per GPU; each rank runs its own rollout and
  environment, and gradients/weights are synchronized through NCCL. Use
  `tools/setup_linux_server.sh` (step 4) to auto-detect the GPU count and enable NCCL when `N > 1`.
- No GPU model is assumed. Match `CMAKE_CUDA_ARCHITECTURES` to the target GPU (the Linux presets
  default to `89`; pass e.g. `-DCMAKE_CUDA_ARCHITECTURES=120` for Blackwell or `80` for Ampere).

## 1. System dependencies and CUDA 13.4

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake ninja-build python3 python3-pip python3-venv \
                    unzip wget pkg-config curl ca-certificates
nvidia-smi                      # verify a CUDA 13.x-capable driver is installed
# CUDA Toolkit 13.4 (skip if `nvcc --version` already reports 13.4):
# Replace ubuntu2404 with the matching repo folder for your distribution (e.g. ubuntu2204).
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-13-4
export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version                  # expect release 13.4
# NCCL is only needed for multi-GPU (`--world-size > 1`):
sudo apt-get install -y libnccl2 libnccl-dev
```

> If the machine image ships an older driver, install/upgrade the NVIDIA driver or use the
> matching `cuda-compat-13-4` package from the CUDA repository. `nvidia-smi` must report a CUDA
> version new enough for the CUDA 13.4 runtime before training.

## 2. LibTorch (Linux, CUDA 13.4)

Use the official standalone CUDA 13.4 build (`2.16.0+cu134`, ~2.0 GB), matching the Windows
baseline so checkpoints are interchangeable:

```bash
cd ~
curl -fL "https://download.pytorch.org/libtorch/cu134/libtorch-shared-with-deps-2.16.0%2Bcu134.zip" \
     -o /tmp/libtorch-cu134.zip
mkdir -p /tmp/libtorch-extract && unzip -q /tmp/libtorch-cu134.zip -d /tmp/libtorch-extract
mv /tmp/libtorch-extract/libtorch ~/libtorch-cu134
rm -rf /tmp/libtorch-cu134.zip /tmp/libtorch-extract
export LIBTORCH=$HOME/libtorch-cu134
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
```

Do **not** link a different PyTorch/CUDA major against CUDA 13.4 (e.g. `cu128` from a Python venv).

## 3. Sources (sibling layout is required)

`GigaLearn-CUDA` builds `RocketSim-CUDA` from `../RocketSim` (sibling directory, read-only).
Clone `https://github.com/BLMChoosen/RocketSim-CUDA.git` (v0.1.10+ with the goal-mouth fix) next
to this repository:

```bash
mkdir -p ~/work && cd ~/work
git clone https://github.com/BLMChoosen/RocketSim-CUDA.git RocketSim
git clone https://github.com/BLMChoosen/GigaLearn-CUDA.git GigaLearn-CUDA
cd GigaLearn-CUDA
```

From another workstation you can sync with `rsync -avz --exclude build --exclude .git
GigaLearn-CUDA/ user@server:~/work/GigaLearn-CUDA/` (and clone `RocketSim-CUDA` on the server once).

## 4. One-command setup (recommended)

`tools/setup_linux_server.sh` automates system packages, CUDA 13.4 (when `nvcc` is missing), the
Python venv (`nanobind`, `numpy`, `pytest`, `rrrocket`), LibTorch `2.16.0+cu134`, the sibling
`RocketSim` clone, both Linux presets, CTest, and the Python tool tests:

```bash
chmod +x tools/setup_linux_server.sh
./tools/setup_linux_server.sh                # auto-detects GPU count and enables NCCL for >1 GPU
./tools/setup_linux_server.sh --gpus 1 --skip-cuda --skip-apt   # fast path on a preconfigured image
```

Useful flags: `--skip-apt`, `--skip-cuda`, `--skip-libtorch`, `--skip-rrrocket`, `--skip-build`,
`--nccl` / `--no-nccl`. The script is idempotent; re-running skips existing installs. Override the
target architecture with `CMAKE_CUDA_ARCHITECTURES` if the presets' default `sm_89` does not match
the GPU.

### Phase 5B imitation / offline training environment

For the Phase 5B replay-dataset / inverse-dynamics / BC Stage 1 pipeline on the server, add
`--with-imitation` to the same script:

```bash
./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation
# Optional Torch GPU wheel in the isolated venv (not installed by default):
./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation \
  --torch-wheel "torch==<version>+<cuda-tag>" \
  --torch-index-url "https://download.pytorch.org/whl/<cuda-tag>"
```

`--with-imitation` verifies the `~/.venvs/gigalearn` venv (`numpy`, `pytest`, `rrrocket`), prints
versions, checks free disk (`--min-disk-gb N`, default 50; warning only) and RAM, and installs
PyTorch only when `--torch-wheel` / `--torch-index-url` (or `IMIT_TORCH_SPEC` /
`IMIT_TORCH_INDEX_URL`) is provided. Keep the Python/PyTorch venv isolated from the C++ LibTorch
(`~/libtorch-cu134`, never link the CUDA 12.8/13.x wheel into the CUDA 13.4 native build). Disk
sizing, worker/RAM guidance, exact dry-run/full commands and Gate 5B-1/5B-2 checklists are in
[`docs/PHASE5B_RUNBOOK.md`](PHASE5B_RUNBOOK.md); formats/obs contract/gate are in
[`docs/PHASE5B_IMITATION.md`](PHASE5B_IMITATION.md).

## 5. Configure, build, and test manually

```bash
export LIBTORCH=$HOME/libtorch-cu134
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
source ~/.venvs/gigalearn/bin/activate      # nanobind + numpy + pytest + rrrocket

# Single-GPU core suites (no LibTorch):
cmake --preset linux-x64-ninja-release
cmake --build --preset linux-x64-ninja-release -j"$(nproc)"
ctest --preset linux-x64-ninja-release --output-on-failure

# Trainer with LibTorch + NCCL (override CUDA arch if the default sm_89 does not match your GPU):
cmake --preset linux-x64-ninja-release-torch \
      -DCMAKE_PREFIX_PATH="$LIBTORCH" -DGIGALEARN_ENABLE_NCCL=ON
cmake --build --preset linux-x64-ninja-release-torch -j"$(nproc)"
ctest --preset linux-x64-ninja-release-torch --output-on-failure

python -m pytest tests/python -q
```

For a single GPU you can use `-DGIGALEARN_ENABLE_NCCL=OFF` (the default preset) or keep NCCL ON;
`DistributedContext` is a zero-overhead no-op whenever `world_size == 1`.

## 6. Replay conversion (`.replay` -> GLR1 `.bin`)

`tools/prepare_replays.py` converts raw Rocket League `.replay` files (via `rrrocket` when available
on `PATH` or `RRROCKET=/path/to/rrrocket`, or via `carball`), `.npy`, and `.npz` into the flat `GLR1`
binary consumed by `ReplayStateSetter`.

```bash
# Smoke-test dataset (deterministic synthetic states, 1v1):
python tools/prepare_replays.py --generate-synthetic 50000 --mode 1v1 --output data/synth_1v1.bin

# Raw .replay files (e.g. a public high-level replay corpus downloaded separately):
export RRROCKET="$HOME/.venvs/gigalearn/bin/rrrocket"
python tools/prepare_replays.py --input "data/replays/*.replay" --mode 1v1 --output data/ssl_1v1.bin
python tools/prepare_replays.py --inspect data/ssl_1v1.bin
```

Real conversion validates the car team ordering, quaternion `(w, x, y, z)` layout, and boost scaling
(`Byte * 100/255`). Always inspect bucket counts after converting (`ground`, `aerial`, `wall`, `save`,
`pre_goal`).

## 7. Launch training

### Single GPU

```bash
mkdir -p runs/ssl && cp docs/example_config.json runs/ssl/config.json
BIN=build/linux-x64-ninja-release-torch/gigalearn_cuda_train
$BIN --mode 1v1 --num-envs 2048 --rollout-steps 64 --minibatch-size 32768 --epochs 3 \
  --hidden-dim 512 --num-layers 3 --layer-norm --cuda-graph --amp bf16 \
  --state-setter weighted --replay-file data/ssl_1v1.bin \
  --config runs/ssl/config.json --self-play --elo --elo-interval 8 \
  --save-versions --versions-dir runs/ssl/versions --version-every-updates 8 \
  --total-steps 2000000000 --world-size 1 \
  --save runs/ssl/ckpt --save-interval 25 --metrics-file runs/ssl/metrics.jsonl \
  --render-env 0 > runs/ssl/train.log 2>&1 &
```

### Multiple GPUs (one process per GPU, NCCL enabled)

The launch uses one shared `COMMON` string plus per-rank `--save`/`--metrics-file` only on rank 0.
The NCCL unique-id file is created by rank 0 in `--nccl-id-file`; delete stale files before relaunch.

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

- Rank 0 writes checkpoints and `metrics.jsonl`, and is the only rank allowed to use `--render-env`.
- Each rank seeds with `seed + rank * 1000`; weights are broadcast from rank 0 at start and
  gradients are averaged with `ncclAllReduce` on each rank's own CUDA stream.
- Without NCCL (`-DGIGALEARN_ENABLE_NCCL=OFF`) `--world-size 1` runs as a clean single-GPU job.
- `--rank/--local-rank/--world-size` flags override the `RANK/LOCAL_RANK/WORLD_SIZE` env vars.
- For long runs use `nohup`/`tmux`/`screen` and copy `runs/ssl/ckpt`, `versions/`, `metrics.jsonl`,
  and logs off the machine before shutting it down.

## 8. LLM supervisor (run alongside the trainer)

The supervisor reads `metrics.jsonl`, edits `config.json` (which the trainer hot-reloads between
updates), logs every decision to `decision_log.md`, and can write `rollback_request.json` so the
trainer restores `ckpt/best` after an ELO drop or NaN. It validates/clamps every edit with the same
ranges as the C++ config parser.

```bash
# Safe dry-run first (writes decision_log.md, never edits config):
python tools/supervisor.py --dry-run --metrics runs/ssl/metrics.jsonl --config runs/ssl/config.json \
    --log runs/ssl/decision_log.md --save-dir runs/ssl/ckpt --poll-seconds 30

# Rule-based with real edits + auto-rollback (best for unattended runs):
python tools/supervisor.py --mode rule --metrics runs/ssl/metrics.jsonl --config runs/ssl/config.json \
    --log runs/ssl/decision_log.md --save-dir runs/ssl/ckpt --cooldown-updates 20 --poll-seconds 30

# LLM via any OpenAI-compatible endpoint:
export OPENAI_API_KEY=...
python tools/supervisor.py --mode llm --api-base https://api.openai.com/v1 --model <model> \
    --metrics runs/ssl/metrics.jsonl --config runs/ssl/config.json \
    --log runs/ssl/decision_log.md --save-dir runs/ssl/ckpt --cooldown-updates 20

# LLM via OpenCode CLI (no API key needed if the CLI is already authenticated):
python tools/supervisor.py --mode llm \
    --opencode-cmd "opencode run --model <model>" \
    --metrics runs/ssl/metrics.jsonl --config runs/ssl/config.json \
    --log runs/ssl/decision_log.md --save-dir runs/ssl/ckpt
```

The supervisor enforces a cooldown, at most 1-2 small changes per window, and rolls back
automatically when ELO drops (default threshold 15) or `nan_count > 0`.

## 9. Monitoring and troubleshooting

```bash
watch -n 5 nvidia-smi
tail -f runs/ssl/rank0.log
tail -n 1 runs/ssl/metrics.jsonl | python -m json.tool
grep -E '\[HotReload\]|\[Rollback\]' runs/ssl/rank0.log
```

- `cannot find nccl.h`: `sudo apt-get install libnccl-dev`, or pass `-DNCCL_INCLUDE_DIR=... -DNCCL_LIBRARY=...`.
- Ranks hang at start: delete a stale `runs/ssl/nccl.id` and relaunch both ranks together.
- `libtorch_cuda.so` not found at run time: re-export `LD_LIBRARY_PATH=$LIBTORCH/lib`.
- `CUDAToolkit` not found: ensure `/usr/local/cuda-13.4/bin` is on `PATH` and `CUDA_HOME` is set.
- Out of VRAM: lower `--num-envs` or `--minibatch-size`.
- Confirm the first run learns normally: read `metrics.jsonl` for `nan_count == 0`, non-zero
  `goals_per_min`/`touches_per_min`, `elo` updates after snapshots are saved, and stable `vram_mb`.
