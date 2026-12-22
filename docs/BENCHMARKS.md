# GigaLearn-CUDA Benchmarks

This document records reproducible GPU rollout (`gigalearn_cuda_bench`) and pure-GPU PPO training (`gigalearn_cuda_train`) benchmarks for `GigaLearn-CUDA` on Windows x64, and compares native C++20/CUDA/LibTorch throughput against `RLGym-CUDA` on the same RTX 5060 GPU.

---

## Test Environment

Measurements were collected on an NVIDIA GeForce RTX 5060 workstation (`2026-12-21` for Phase 1 rollout benchmarks with `win-x64-ninja-release`, and `2026-12-22` for Phase 2 PPO training benchmarks with `win-x64-ninja-release-torch`):

- **GPU:** NVIDIA GeForce RTX 5060 (`8151 MiB` VRAM, `sm_120`, Driver `621.24`)
- **CUDA Toolkit:** `13.4` (`V13.4.92`, `nvcc`)
- **Compiler:** Visual Studio Build Tools `18.9.2` (MSVC toolset `14.51.36231`, `cl.exe` `19.51.36256`, `Release`)
- **Build System:** `CMake 4.4.3`, `Ninja 1.13.2`
- **Physics Engine:** `RocketSim-CUDA` (`v0.1.10`, linked statically via `SUBDIRECTORY` mode for native `sm_120`)
- **LibTorch:** Disabled (`GIGALEARN_ENABLE_TORCH=OFF`) in `win-x64-ninja-release`; standalone `2.16.0+cu134` (`C:\libtorch-cu134`) in `win-x64-ninja-release-torch`

---

## Phase 1 Rollout Benchmark (`gigalearn_cuda_bench`)

`gigalearn_cuda_bench` (`benchmarks/bench_rollout.cu`) measures end-to-end zero-copy rollout throughput through `gigalearn_cuda::GpuEnvSet::step_and_reset` with GPU-side action sampling (`curandStatePhilox4_32_10_t`) and zero host-device copies inside the timed loop.

The following parameters apply to both `1v1` and `2v2` runs:

- **Scale & Timing:** `num_envs=4096`, `tick_skip=8`, `warmup_steps=50`, `steps=500`, `seed=42`
- **Observation & Action Space:** `DefaultObs` (`90` discrete `DefaultAction` choices)
- **State Setter & Terminals:** `KickoffState`, `GoalScoreCondition`, `TimeoutCondition(300.0f)`
- **Fused 4-Term Reward:** `GoalReward(10.0)` + `TouchReward(1.0)` + `VelocityBallToGoalReward(0.5)` + `VelocityPlayerToBallReward(0.1)`

### Verified RTX 5060 Results

The following table summarizes the verified Phase 1 eager rollout measurements on RTX 5060 (`sm_120`):

| Configuration | Cars / Env | `obs_dim` | Elapsed (500 steps) | Latency / Step | Env Steps/s | Agent Steps/s | Physics Ticks/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1v1`** (Eager C++20/CUDA) | `2` | `89` | `0.4609 s` | `0.9219 ms` | **`4,443,088`** | **`8,886,176`** | **`35,544,702`** |
| **`2v2`** (Eager C++20/CUDA) | `4` | `127` | `0.9417 s` | `1.8833 ms` | **`2,174,866`** | **`8,699,465`** | **`17,398,930`** |

---

## Comparison Against `RLGym-CUDA` (`v0.2.0`)

On the same RTX 5060 GPU under identical rollout settings (`num_envs=4096`, `tick_skip=8`, `warmup=50`, `steps=500`, `DefaultObs`, `DefaultAction` / `LookupTableAction`, `GoalCondition`, `TimeoutCondition(300s)`, and the same 4-term reward weights), [`RLGym-CUDA`](../RLGym-CUDA/docs/BENCHMARKS.md) achieves `1.58M` env/s (`1,577,016`) in eager `1v1`, `1.49M` env/s (`1,493,605`) in eager `2v2`, and `5.08M` env/s (`5,079,856`) in 3-segment CUDA Graph `1v1`.

The following table compares `GigaLearn-CUDA` (Phase 1 eager) against those `RLGym-CUDA` baselines:

| Configuration | `RLGym-CUDA` Eager | `GigaLearn-CUDA` Phase 1 Eager | Eager Speedup | `RLGym-CUDA` 3-Segment CUDA Graph |
| :--- | :---: | :---: | :---: | :---: |
| **`1v1`** (`C=2`) | `1,577,016` env/s (`1.58M`) | **`4,443,088` env/s (`4.44M`)** | **~2.81x** | `5,079,856` env/s (`5.08M`) |
| **`2v2`** (`C=4`) | `1,493,605` env/s (`1.49M`) | **`2,174,866` env/s (`2.17M`)** | **~1.46x** | `2,530,995` env/s (`2.53M`) |

`GigaLearn-CUDA` already runs **~2.81x** faster in eager `1v1` and **~1.46x** faster in eager `2v2` without CUDA Graph capture by eliminating Python interpreter dispatch and fusing observation, terminal, and multi-term reward computation into native CUDA kernels on a caller-owned `cudaStream_t`. Full-iteration monolithic `cudaGraph_t` capture is scheduled for Phase 3 (see [ADR-003](DECISIONS.md#adr-003-caller-owned-cudastream_t-and-end-to-end-cuda-graph-capture)).

---

## Phase 2 Pure-GPU PPO Training Benchmarks & Convergence (`gigalearn_cuda_train`)

`gigalearn_cuda_train` (`src/train_main.cpp`) executes the entire PPO training loop—`GpuEnvSet` rollout stepping, zero-copy `TorchEnvView` (`torch::from_blob`), `ModelSet` (`256x256` `Tanh` actor/critic with `Orthogonal` init and `Adam`), static VRAM `ExperienceBuffer`, custom CUDA `GAE` reverse scan, and multi-epoch GPU minibatch updates—100% in VRAM on the caller-owned `cudaStream_t`, with zero host-device copies in the rollout or minibatch loops.

### Summary Comparison on RTX 5060 (`sm_120`)

The following table summarizes the verified `1v0` and `1v1` training runs against `RLGym-CUDA` (`~180k–190k agent/s` in `2m03s` for `20,971,520` `1v0` steps):

| Run | Configuration | Steps (`Updates`) | Wall Time | Overall Effective `sps_train` | Steady-State (`u>=2`) `sps_env` (Avg / Peak) | Steady-State (`u>=2`) `sps_train` (Avg / Peak) | Speedup vs `RLGym-CUDA` (`~190k`) | `mean_reward` (`u1` -> `uLast`) | `total_touches` | `total_goals` | VRAM (`vram_mb` / `gpu_used`) | `NaN/Inf` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **`1v0`** | `N=1024, C=1, T=128, mb=16384, epochs=3, lr=5e-4, ent=0.003, timeout=8.53s` | `20,971,520` (`160`) | `70.495 s` | `297,489` agent/s | `559,722` / `620,235` | `305,395` / `334,050` | **~1.61x–1.76x** | `+0.00783` -> `+0.30403` (peak `+0.30748`) | `73,455` | `16,460` | `55.2 MiB` / `1513.8 MiB` (flat) | `0` |
| **`1v1`** | `N=1024, C=2, T=64, mb=16384, epochs=3, lr=5e-4, ent=0.003, timeout=15.0s` | `8,388,608` (`64`) | `23.073 s` | `363,568` agent/s | `890,093` / `961,825` | `389,734` / `414,788` | **~2.05x–2.18x** | `+0.02589` -> `+0.03661` | `6,686` | `182` | `63.8 MiB` / `1529.8 MiB` (flat) | `0` |

### `1v0` Training Convergence (`20,971,520` Steps, `160` Updates)

Under `1v0` (`N=1024`, `C=1`, `T=128`, `mb=16384`, `epochs=3`, `lr=5e-4`, `gamma=0.99`, `ent-coef=0.003`, `timeout-seconds=8.53`, `goal-weight=10.0`, `touch-weight=1.0`, `ball-goal-weight=2.0`, `player-ball-weight=0.2`), the policy converges from `2` goals at update `1` to `540–549` goals per update at updates `158–160` (`16,460` total goals, `73,455` total touches), while entropy decreases smoothly from `3.5489` to `1.2500`, `vram_mb` stays flat at `55.2 MiB` (`gpu_used = 1513.8 MiB`), and `NaN/Inf` count remains `0`.

The following table samples key milestones across the `160`-update `1v0` trajectory:

| Update | `global_steps` | `sps_env` (agent/s) | `sps_train` (agent/s) | `mean_reward` | `touches` | `goals` | `entropy` | `vram_mb` (`gpu_used`) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `1` | `131,072` | `206,167` | `122,153` | `+0.00783` | `59` | `2` | `3.5489` | `55.2` (`1513.8`) |
| `2` | `262,144` | `524,052` | `287,223` | `+0.00991` | `78` | `2` | `3.5472` | `55.2` (`1513.8`) |
| `28` *(peak `sps_train`)* | `3,670,016` | `614,198` | `334,050` | `+0.01991` | `99` | `3` | `3.3785` | `55.2` (`1513.8`) |
| `29` *(peak `sps_env`)* | `3,801,088` | `620,235` | `333,912` | `+0.01929` | `177` | `5` | `3.3504` | `55.2` (`1513.8`) |
| `40` | `5,242,880` | `557,986` | `312,597` | `+0.02875` | `223` | `9` | `3.0478` | `55.2` (`1513.8`) |
| `60` | `7,864,320` | `582,116` | `315,762` | `+0.04540` | `290` | `16` | `2.5514` | `55.2` (`1513.8`) |
| `80` | `10,485,760` | `577,390` | `301,083` | `+0.06697` | `274` | `38` | `1.9704` | `55.2` (`1513.8`) |
| `100` | `13,107,200` | `515,745` | `278,375` | `+0.09978` | `386` | `92` | `1.5891` | `55.2` (`1513.8`) |
| `120` | `15,728,640` | `533,016` | `291,466` | `+0.11037` | `690` | `85` | `1.5632` | `55.2` (`1513.8`) |
| `140` | `18,350,080` | `565,410` | `306,613` | `+0.23546` | `1008` | `302` | `1.4063` | `55.2` (`1513.8`) |
| `158` | `20,709,376` | `586,937` | `316,622` | `+0.30543` | `1141` | `548` | `1.2788` | `55.2` (`1513.8`) |
| `159` *(peak reward & goals)* | `20,840,448` | `588,570` | `312,929` | `+0.30748` | `1126` | `549` | `1.2295` | `55.2` (`1513.8`) |
| `160` | `20,971,520` | `579,152` | `312,836` | `+0.30403` | `1116` | `540` | `1.2500` | `55.2` (`1513.8`) |

### `1v1` Training Run (`8,388,608` Steps, `64` Updates)

Under `1v1` (`N=1024`, `C=2`, `T=64`, `mb=16384`, `epochs=3`, `lr=5e-4`, `gamma=0.99`, `ent-coef=0.003`, `timeout-seconds=15.0`, `goal-weight=10.0`, `touch-weight=1.0`, `ball-goal-weight=2.0`, `player-ball-weight=0.2`):

- **Wall time:** `23.073 s` (`363,568` overall effective agent/s)
- **Steady-state (`u>=2`) throughput:** `sps_env` avg `890,093` (peak `961,825` at update `13`), `sps_train` avg `389,734` (peak `414,788` at update `37` — **~2.05x–2.18x** faster than `RLGym-CUDA`)
- **Convergence & memory:** `total_touches = 6,686`, `total_goals = 182`, flat `vram_mb = 63.8 MiB` (`gpu_used = 1529.8 MiB`), `0 NaN/Inf`

---

## Reproduce These Benchmarks (Windows PowerShell 5.1)

Run the following commands from `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA` to configure, build, test, and reproduce both Phase 1 (`gigalearn_cuda_bench.exe`) and Phase 2 (`gigalearn_cuda_train.exe`) benchmarks:

```powershell
# 1. Initialize VS Build Tools 18.9.2 x64 Developer Shell
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"

Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA

# 2. Phase 1 preset (GIGALEARN_ENABLE_TORCH=OFF): smoke + parity + rollout bench
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure (OFF) failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build (OFF) failed" }
ctest --preset win-x64-ninja-release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (OFF) failed" }

# Run Phase 1 1v1 and 2v2 rollout benchmarks
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500

# 3. Phase 2 preset (GIGALEARN_ENABLE_TORCH=ON, CMAKE_PREFIX_PATH=C:/libtorch-cu134):
#    smoke + parity + torch_integration + PPO trainer
cmake --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "CMake configure (TORCH) failed" }
cmake --build --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "Build (TORCH) failed" }
ctest --preset win-x64-ninja-release-torch --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (TORCH) failed" }

# Quick PPO smoke check
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --smoke

# Reproduce the 1v0 benchmark (20,971,520 steps, 160 updates)
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 20971520 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 8.53 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2

# Reproduce the 1v1 benchmark (8,388,608 steps, 64 updates)
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2
```

Run `.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --help` or `.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --help` to inspect all supported CLI flags.
