<div align="center">

# GigaLearn-CUDA

**Zero-Copy Native C++20 / CUDA / LibTorch PPO Engine over `RocketSim-CUDA`**

[![Release](https://img.shields.io/badge/Release-v1.1.0-brightgreen.svg)](https://github.com/BLMChoosen/GigaLearn-CUDA/releases/tag/v1.1.0)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](https://en.cppreference.com/w/cpp/20)
[![CUDA](https://img.shields.io/badge/CUDA-13.4%20(sm__120)-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![CMake](https://img.shields.io/badge/CMake-3.24%2B%20%7C%20Ninja-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64%20%7C%20Linux%20x64%20presets-lightgrey.svg)]()

<br>

<img src="assets/banner.png" alt="GigaLearn-CUDA Banner" width="800"/>

<p align="center">
  The third pillar of the GPU Rocket League RL ecosystem alongside <a href="../RocketSim">RocketSim-CUDA</a> and <a href="../RLGym-CUDA">RLGym-CUDA</a>: a clean-room, open-source C++20/CUDA reimplementation inspired by <a href="https://github.com/ZealanL/GigaLearnCPP-Leak">GigaLearnCPP</a> that executes <strong>rollout, observations, rewards, action masking, policy inference, GAE, mixed-precision PPO updates, self-play/ELO, and optional live UDP rendering 100% in GPU VRAM</strong> directly on <code>rocketsim_cuda::SimContext</code> pointers.
</p>

</div>

> **Current Status — `v1.1.0` (Phase 4 Complete — SSL Harness + Linux/Multi-GPU Ready):**
> `GigaLearn-CUDA v1.0.0` completed the full pure-GPU RL stack on a caller-owned `cudaStreamNonBlocking` stream (`CUDA 13.4`, `sm_120`, LibTorch `2.16.0+cu134`): monolithic 1-step CUDA Graph rollout capture (`--cuda-graph`), Tensor Core mixed precision (`--amp fp16|bf16`), GPU `PolicyVersionManager` self-play & ELO tracking (`--self-play --elo`), native C++ `RocketSimVis` UDP streaming (`--render-env`, zero `pybind11`), and GitHub Actions CI (`.github/workflows/ci.yml`). **`v1.1.0`** adds the SSL harness: GPU aerial curriculum mutators (`shot_striker`, `save_defense`, `aerial`, `air_dribble`, `double_tap`, `wall_play`, `weighted`), `ReplayStateSetter` (`GLR1` flat binary + `tools/prepare_replays.py`), extra fused rewards (`air_touch`, `air_dribble`, `ball_speed`, `boost_pickup`, `save_boost`, `demo`, `zero_sum`, `team_spirit`), configurable sized/LayerNorm networks, dynamic `config.json` with strict C++ clamp/hot-reload, rich reward-invariant `metrics.jsonl`, `tools/supervisor.py` (cooldown + auto-rollback, dry-run/rule/LLM), Linux presets + POSIX sockets + `device_id` + optional NCCL multi-GPU (`--rank/--local-rank/--world-size`). On NVIDIA GeForce RTX 5060 (`sm_120`):
> - **Rollout Throughput (`gigalearn_cuda_bench`, `N=4096`, `tick_skip=8`, `--cuda-graph`):** **`5,569,308` env/s** (`11.14M` agent/s, `44.55M` ticks/s) in `1v1` (**`3.53x`** vs `RLGym-CUDA` eager, **`1.10x`** vs `RLGym-CUDA` 3-segment graph) and **`2,572,706` env/s** (`10.29M` agent/s) in `2v2` (**`1.72x`** vs `RLGym-CUDA` eager, **`1.02x`** vs `RLGym-CUDA` 3-segment graph).
> - **Pure-GPU PPO (`gigalearn_cuda_train`):** **`609,354` overall agent/s** (`34.416 s`, `26,126` goals, **`2,055,380` `sps_env`**) in `1v0` (`20.97M` steps) with `--cuda-graph --amp bf16` (**~3.21x** faster than `RLGym-CUDA`'s `~180k–190k` agent/s in `123 s`), and **`628,548` overall agent/s** (`13.346 s`, `737,701` peak `sps_train`) in `1v1` (`8.39M` steps) with `--cuda-graph` (**~3.31x** vs `RLGym-CUDA`), with flat VRAM (`55.2 MiB` / `63.8 MiB`) and `0 NaN/Inf`.
> - **Linux/multi-GPU note:** Linux presets (default `sm_89`; override `CMAKE_CUDA_ARCHITECTURES` for other GPU architectures) and NCCL paths are compile-verified in hosted Linux CI; run `ctest` on the target machine before long runs. See [docs/DEPLOY_LINUX_MULTIGPU.md](docs/DEPLOY_LINUX_MULTIGPU.md).

---

## Ecosystem Overview

| Pillar | Repository | Stack & Role | Verified Baseline |
| :--- | :--- | :--- | :--- |
| **1. Physics Engine** | [`RocketSim`](../RocketSim) (`rocketsim-cuda` `v0.1.10`) | C++20 + CUDA SoA physics (`SimContext`, Soccar 1v0–3v3, 4-wheel suspension, boost pads, `GameEventTracker`, goal-mouth SDF fix in `0.1.10`) | Multi-arena GPU stepping + zero-copy device pointers |
| **2. Python RL Layer** | [`RLGym-CUDA`](../RLGym-CUDA) (`rlgym-cuda` `v0.2.0`) | Python `3.14` + PyTorch `2.11.0+cu128` zero-copy DLPack wrapper matching `RLGym v2` | Up to **`5.08M` env/s** (`1v1`, 3-segment CUDA Graphs) and **`~180k–190k` agent/s** end-to-end PPO (`1v0`, RTX 5060) |
| **3. Native C++ Trainer** | **`GigaLearn-CUDA`** (`v1.1.0`, SSL Harness) | Native C++20 + CUDA `13.4` + LibTorch `2.16.0+cu134` zero-copy PPO engine directly consuming `SimContext` SoA pointers without Python | **`5.57M` env/s** (`1v1`, `11.14M` agent/s) monolithic CUDA Graph rollout; **`609k` overall agent/s** (`1v0`, `26,126` goals in `34.4 s`) & **`629k` overall agent/s** (`1v1`) PPO on RTX 5060 (`sm_120`); CTest `4/4` (`TORCH=OFF`) & `6/6` (`TORCH=ON`) passing; `pytest tests/python` `13/13` |

### Reference Oracles (Strictly Read-Only)

- **`../GigaLearn-Original`** (`https://github.com/ZealanL/GigaLearnCPP-Leak.git`, `main` @ `86e11c38`): Architectural oracle for `GGL` (`Learner`, `PPOLearner`, `ExperienceBuffer`, `GAE`, `ModelSet`, `MagSGD`, `PolicyVersionManager`) and `RLGC` (`EnvSet`, `ObsBuilder`, `Reward`, `ActionParser`, `StateSetter`, `TerminalCondition`).
- **`../RLGym-Original`**: Official RLGym v2 Python reference.
- **`../RocketSim-Original`**: Official RocketSim CPU reference.

---

## Why Native C++20 / CUDA / LibTorch?

`RLGym-CUDA` (`v0.2.0`) proved that keeping simulation tensors on GPU removes PCIe copies and scales rollout throughput to **`5.08M` env steps/s** (`1v1`) using 3-segment CUDA Graph capture. However, a Python + PyTorch outer loop still incurs critical bottlenecks:

1. **Python dispatch & stream-0 graph fragmentation:** Because Python `RocketSimBatchedEnv` defaults `SimContext` to legacy stream `0`, PyTorch's `torch.cuda.graph()` cannot capture physics inside a single monolithic graph and must split each step across 3 graph segments separated by Python orchestration.
2. **End-to-end PPO overhead:** Even with zero-copy rollouts, Python tensor dispatch, per-step `GAE` / buffer indexing, and optimizer scheduling limit full `RLGym-CUDA` PPO training to **`~180k–190k` agent/s** (`1v0`, `N=1024`, `T=128` on RTX 5060).
3. **CPU bottlenecks in `GigaLearn-Original`:** Conversely, `GigaLearn-Original` runs `RLGymCPP::EnvSet` on a CPU `g_ThreadPool` over `RocketSim::Arena*`, runs `GAE::Compute` on CPU `std::vector<float>`, and embeds `pybind11` for metrics/rendering—creating host-device transfers every step when training models on CUDA.

**`GigaLearn-CUDA` combines the best of both worlds:**
- **Zero Python in the hot path:** Native C++20 + custom CUDA kernels + LibTorch C++ (`torch::from_blob`) operate directly on `SimContext` device pointers in VRAM.
- **Caller-owned `cudaStream_t`:** `SimContext(num_envs, cars_per_env, stream)` accepts a non-default stream natively in C++, enabling unified stream ordering and monolithic 1-step CUDA Graph capture (see [ADR-003](docs/DECISIONS.md#adr-003-caller-owned-cudastream_t-and-end-to-end-cuda-graph-capture) and [ADR-005](docs/DECISIONS.md#adr-005-monolithic-1-step-cuda-graph-device-counter-welford--active-batch-views)).

---

## Core Capabilities (`v1.1.0`)

### Phase 1 — Zero-Copy GPU Environment Pipeline (`gigalearn_cuda_core`)

`GpuEnvSet` (`include/gigalearn_cuda/env_set.cuh`) wraps `rocketsim_cuda::SimContext` on a caller-owned `cudaStreamNonBlocking` stream with pre-allocated, fixed-address VRAM buffers and zero host-device copies in `step()`, `reset_masked()`, `step_and_reset()`, and `step_and_reset_graphed()`:

- **Action Parser (`action_parser.cuh`):** 90-action `DefaultAction` lookup table (`[90, 8]`) and `ground`/`air`/`jump`/`boost` bitmasks in `__constant__` memory, with per-car action mask generation, gather, and masked reset zeroing.
- **Observation Builders (`obs_builder.cuh`):** `DefaultObs` and `DefaultObsPadded` kernels with canonical `RocketSim` ↔ `GigaLearn-Original` boost-pad ordering, Blue/Orange coordinate mirroring, explicit `has_flip_or_jump` derivation, and register-level Philox slot shuffling.
- **State Setters (`state_setter.cuh`):** `KickoffState`, `FuzzedKickoffState`, and `RandomState` GPU mutators driven by per-car `curandStatePhilox4_32_10_t` states.
- **Terminals & Fused Rewards (`terminal_reward.cuh`):** `GoalScoreCondition`, `NoTouchCondition`, and `TimeoutCondition` (with `NORMAL` over `TRUNCATED` precedence) paired with a single-pass fused kernel for `GoalReward`, `TouchReward`, `EventReward`, `VelocityBallToGoalReward`, `VelocityPlayerToBallReward`, `AlignBallGoalReward`, `SaveBoostReward`, and per-term `ZeroSumReward`.

### Phase 2 — Pure-GPU PPO Pipeline (`gigalearn_cuda_torch`)

`gigalearn_cuda_torch` (`GigaLearn::Torch`, built when `GIGALEARN_ENABLE_TORCH=ON`) connects directly to `GpuEnvSet` on the same caller-owned `cudaStream_t` through `c10::cuda::CUDAStreamGuard`:

- **Zero-Copy Views (`TorchEnvView`):** Exposes non-owning `torch::from_blob` tensors (`obs`, `action_masks`, `parsed_actions`, `rewards`, `terminated`, `truncated`, `delta_touches_i32`, `is_goal`) directly over `GpuEnvSet` VRAM pointers with no custom deleter and no per-step host-device copies.
- **Models & Masked Categorical (`Model`, `ModelSet`):** Configurable MLP backbones (`shared_head`, `policy`, `critic`) with `Adam`/`AdamW`, `Orthogonal` or `Default` initialization, optional `LayerNorm`, `action_masks` logit masking before `log_softmax`/`multinomial`, device-only `clip_grad_norm_device`, and checkpoint save/load (`POLICY.pt`, `CRITIC.pt`, `*_OPTIM.pt`).
- **Pre-Allocated Rollout Storage (`ExperienceBuffer`):** Static VRAM `[T, B_max, ...]` storage with contiguous `[T, active_batch_agents, ...]` views (`set_active_batch_agents`) and GPU-side `torch::randperm` minibatch slicing.
- **Custom CUDA `GAE` Kernel (`gae_kernel.cuh`, `GAE`):** Coalesced reverse scan over `[T, B]` handling `NORMAL` vs `TRUNCATED` episode boundaries, truncation bootstrap values, return standardization, and reward clipping in device memory.
- **GPU Running Statistics (`welford_kernel.cuh`, `WelfordStat`, `BatchedWelfordStat`):** Chan's parallel batched Welford algorithm in CUDA with device-resident `d_count_` counters so observation normalization (`--normalize-obs`) works identically inside captured CUDA Graphs.
- **PPO Trainer & CLI (`PPOLearner`, `Learner`, `gigalearn_cuda_train`):** Full `rollout -> GAE -> minibatch PPO update` loop in VRAM with strict RAII teardown (`CUDACachingAllocator::emptyCache()` before `cudaStreamDestroy`).

### Phase 3 (`v1.0.0`) — Monolithic CUDA Graph, Mixed Precision, Self-Play/ELO, Native UDP Render & CI

- **Monolithic 1-Step CUDA Graph (`--cuda-graph`):**
  - `GpuEnvSet::step_and_reset_graphed()` and `gigalearn_cuda_bench --cuda-graph` capture the full rollout kernel sequence into a single `cudaGraph_t` / `cudaGraphExec_t` (`5.57M` env/s in `1v1`, `2.57M` env/s in `2v2`).
  - `Learner` (`--cuda-graph`) captures 1 full rollout step (`Obs -> Welford Norm -> Policy Forward/Sampling + Critic -> Device-Indexed Buffer Store -> ActionGather -> SimContext::Step x tick_skip -> Terminal/Reward -> Telemetry Accum -> TruncBootstrap Critic -> ResetMasked -> StateSetter -> ++d_step_idx`) into `at::cuda::CUDAGraph` on `env_view_->cuda_stream()`, lifting rollout `sps_env` by **`~2.3x–2.7x`** (`1v0` `765k -> 1.75M–2.06M`; `1v1` `1.45M -> 2.10M–2.41M`, peak `2.51M`). Clean eager fallback when omitted (`--no-cuda-graph`).
- **Mixed Precision Tensor Cores (`--amp none|fp16|bf16`):**
  - Master weights and `Adam`/`AdamW` states remain `fp32`; `Model::forward()` executes inside RAII `CudaAutocastGuard` (with outermost cache clearing and graph-capture cache disabling), then immediately promotes `logits`/`values` back to `fp32` before `-1e9f` action masking, `log_softmax`, and loss computation.
  - `--amp fp16` pairs autocast with a GPU-resident `CudaGradScaler` (`at::_amp_foreach_non_finite_check_and_unscale_` + `at::_amp_update_scale_`); `--amp bf16` runs with zero `GradScaler` overhead (`34.416 s`, `609,354` overall agent/s in `1v0`).
- **`PolicyVersionManager` & GPU Self-Play / ELO (`policy_version_manager.hpp/.cpp`):**
  - Saves frozen historical policy snapshots (`--save-versions`, `--versions-dir`, `--version-every-steps`, `--version-every-updates`, `--max-versions`), performs zero-copy `slice(1, team, C, 2)` self-play against frozen past checkpoints (`--self-play`, `--self-play-chance`, updating fixed-address `frozen_opponent_models_` in place so it composes with `--cuda-graph`), and runs non-blocking GPU ELO evaluation bursts (`--elo`, `--elo-interval`, `--elo-envs`, `--elo-steps`) on an isolated `GpuEnvSet` while applying training `obs_stat` normalization.
- **Native C++ `RocketSimVis` UDP Sender (`rocketsimvis_sender.hpp/.cpp`):**
  - Pure Winsock2 UDP JSON streamer (`127.0.0.1:9273` default, **zero `pybind11`**) integrated into `gigalearn_cuda_core` (works in both presets). Reads only **1** `env_idx` on demand (`CopyBallStateToHost(..., 1)`, `CopyCarStateToHost`, 34-byte boost-pad slice) and emits exact `RocketSimVis` JSON (`gamemode`, `ball_phys`, `cars` with `team_num`/`boost_amount`/`on_ground`/`is_demoed`/`has_flipped_or_double_jumped`, and `boost_pad_states` in `BLUE_TO_RLGYM_PAD_ORDER`). Controlled via `--render-env <idx>`, `--render-host`, `--render-port`, and `--render-fps` (zero cost when `--render-env < 0`).
- **GitHub Actions CI (`.github/workflows/ci.yml`):**
  - Hosted `windows-2022` job (`build-core-no-torch`) validates C++20/CUDA `sm_120` compilation of `gigalearn_cuda_core` and `gigalearn_cuda_smoke` with `GIGALEARN_ROCKETSIM_MODE=OFF` and `GIGALEARN_ENABLE_TORCH=OFF` (compile-only, no GPU on standard runners).
  - Self-hosted Windows GPU job (`gpu-full-suite` on `[self-hosted, windows, x64, gpu]`) runs full configure, build, and `ctest` on both `win-x64-ninja-release` and `win-x64-ninja-release-torch` when `ENABLE_SELF_HOSTED_GPU_CI == 'true'` or dispatched with `run_gpu_suite=true`.

---

## Phase 4 (`v1.1.0`) - SSL Harness, Aerial Curriculum, LLM Supervisor & Linux Multi-GPU

- **Aerial curriculum (GPU, Philox, CUDA-Graph safe):** `ShotStrikerState`, `SaveDefenseState`, `AerialState`, `AirDribbleSetupState`, `DoubleTapSetupState`, `WallPlayState` next to Kickoff/Fuzzed/Random. `--state-setter weighted` samples a mutator per reset on the device from `mutator_weights`.
- **`ReplayStateSetter`:** flat `GLR1` binary (`ground|aerial|wall|save|pre_goal` buckets) uploaded once to VRAM (`--replay-file`); built with `tools/prepare_replays.py` (`.replay` via `rrrocket`/`carball`, `.npy/.npz`, or `--generate-synthetic N`). Validated on a real 8-replay public dataset slice: `26,184` states across all 5 buckets.
- **New fused rewards (runtime weights):** `AirTouch`, `AirDribble`, `BallSpeed`, `BoostPickup`, `SaveBoost`, `Demo`, plus configurable `ZeroSum` / team `Spirit` for 2v2/3v3.
- **Configurable network:** `--hidden-dim 256|512|1024`, `--num-layers`, `--layer-norm` (defaults stay `256x256`, checkpoint compatible).
- **Dynamic `config.json` (`--config`):** lightweight C++ JSON parser, strict validation/clamping (`NaN`/`Inf` rejected), hot-reload between updates. See [docs/CONFIG_SCHEMA.md](docs/CONFIG_SCHEMA.md).
- **Reward-invariant `metrics.jsonl` (`--metrics-file`)** and **`tools/supervisor.py`** (cooldown, 1-2 small edits per window, `decision_log.md`, auto-rollback to the best-ELO checkpoint, `--dry-run`/rule/LLM modes). Live validation: supervisor applied 4 hot-reloaded config versions during a 2.1M-step run (`nan_count=0`, `aerial_touch_pct` up to `59.4%`, 39 valid live `RocketSimVis` UDP packets).
- **Linux + multi-GPU:** POSIX `RocketSimVis` sockets, `linux-x64-ninja-release[-torch]` presets, `device_id` everywhere, optional NCCL (`-DGIGALEARN_ENABLE_NCCL=ON`, no-op when OFF), `--rank/--local-rank/--world-size`, and one-command `tools/setup_linux_server.sh`. See [docs/DEPLOY_LINUX_MULTIGPU.md](docs/DEPLOY_LINUX_MULTIGPU.md).

```powershell
python tools\prepare_replays.py --generate-synthetic 4000 --mode 1v1 --output synth.bin
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 256 --rollout-steps 32 `
  --total-steps 400000 --minibatch-size 4096 --state-setter weighted --replay-file synth.bin `
  --config docs\example_config.json --metrics-file metrics.jsonl --cuda-graph --hidden-dim 512 --layer-norm
python -m pytest tests\python -q
```

CTest: `4/4` (`TORCH=OFF`, adds `gigalearn_cuda_phase4`) and `6/6` (`TORCH=ON`, adds `gigalearn_cuda_phase4_torch`); `pytest tests/python` `13/13` (includes rrrocket real-replay extraction).

---

## Release `v1.1.0` & CTest Summary

Verified on `NVIDIA GeForce RTX 5060` (`sm_120`, Driver `621.24`, CUDA `13.4`, VS `18.9.2`, LibTorch `2.16.0+cu134`):

| Preset | `GIGALEARN_ENABLE_TORCH` | CTest Result | Covered Suites |
| :--- | :---: | :---: | :--- |
| **`win-x64-ninja-release`** | `OFF` | **`4 / 4` PASS** | `gigalearn_cuda_smoke` (`v1.1.0`), `gigalearn_cuda_parity` (`7` tests incl. CUDA Graph parity), `gigalearn_cuda_phase4` (curriculum/replay/reward/config tests), `gigalearn_cuda_vis_test` (UDP loopback JSON/pad-order/quaternion test) |
| **`win-x64-ninja-release-torch`** | `ON` | **`6 / 6` PASS** | All `4` core suites + `gigalearn_cuda_torch_test` (**`9` torch integration tests** incl. CUDA Graph smoke, `bf16`/`fp16` AMP smoke, `PolicyVersionManager` & ELO) + `gigalearn_cuda_phase4_torch` (configurable network, hot-reload, distributed no-op) |

---

## Prerequisites

Verified on Windows x64 (`win_amd64`, PowerShell 5.1):

- **GPU & Driver:** NVIDIA CUDA GPU with Compute Capability `>= 7.0` (verified on **NVIDIA GeForce RTX 5060**, `sm_120`, Driver `621.24`).
- **Compiler:** Visual Studio Build Tools `18.9.2` (MSVC toolset `14.51.36231` / `cl.exe` `19.51.36256`).
- **CUDA Toolkit:** `13.4` (`V13.4.92`, `nvcc`).
- **Build System:** `CMake >= 3.24` (verified `4.4.3`) and `Ninja` (verified `1.13.2`).
- **Physics Engine:** Sibling `../RocketSim` repository (or prebuilt `RocketSim/build/rocketsim_cuda_core.lib` for `Release` builds). Note that `RocketSim/CMakeLists.txt` requires Python `>= 3.9` and `nanobind` when consumed through `SUBDIRECTORY` mode.
- **LibTorch (`GIGALEARN_ENABLE_TORCH=ON`):** Standalone **CUDA 13.4** C++ distribution at `C:\libtorch-cu134` (`libtorch-win-shared-with-deps-2.16.0+cu134.zip`). Never link `RLGym-CUDA\.venv` (`torch 2.11.0+cu128`) due to the CUDA 12.8 vs 13.4 ABI mismatch. See [Environment & Toolchain Audit](docs/ENVIRONMENT.md#libtorch-audit--cuda-134-integration).

---

## Quick Start (Windows PowerShell 5.1)

Run from `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA` inside a Visual Studio Developer Shell:

```powershell
# 1. Load MSVC x64 toolchain into PowerShell 5.1
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"

# 2. Enter repository root
Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA

# 3A. Preset 1 (GIGALEARN_ENABLE_TORCH=OFF): smoke + parity + vis_test + rollout bench
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure (OFF) failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build (OFF) failed" }
ctest --preset win-x64-ninja-release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (OFF) failed" }

# 3B. Preset 2 (GIGALEARN_ENABLE_TORCH=ON, CMAKE_PREFIX_PATH=C:/libtorch-cu134):
#     smoke + parity + vis_test + torch_integration + PPO trainer
cmake --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "CMake configure (TORCH) failed" }
cmake --build --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "Build (TORCH) failed" }
ctest --preset win-x64-ninja-release-torch --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (TORCH) failed" }

# 4. Run Phase 3 rollout benchmarks (Eager vs Monolithic CUDA Graph, 1v1 and 2v2)
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph

# 5. Run Phase 3 PPO smoke, CUDA Graph + BF16/FP16 training, Self-Play + ELO, and RocketSimVis UDP streaming
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --smoke --cuda-graph

# Fastest 1v0 convergence run (20.97M steps in 34.4 s, 609k overall agent/s)
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 20971520 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 8.53 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph --amp bf16

# 1v1 CUDA Graph training (8.39M steps in 13.3 s, 629k overall agent/s) or FP16 / Self-Play + ELO / Live Render
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph --amp fp16
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph --self-play --elo --save checkpoints\1v1_sp
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --cuda-graph --render-env 0
```

Expected `gigalearn_cuda_smoke` output (`torch_linked : false` under `win-x64-ninja-release`, `torch_linked : true` under `win-x64-ninja-release-torch`):

```text
GigaLearn-CUDA v1.1.0
  cuda_device_count : 1
  device_name       : NVIDIA GeForce RTX 5060
  compute_cap       : sm_120
  rocketsim_linked  : true
  torch_linked      : true
  sim_envs_verified : 4
  cuda_error_code   : 0
```

---

## Repository Layout

```text
GigaLearn-CUDA/
├── .agents/skills/                # 18 project-scoped skills (SKILL.md)
├── .github/workflows/
│   └── ci.yml                     # Hosted compile-only CI + self-hosted Windows GPU full suite
├── .gitattributes
├── .gitignore
├── AGENTS.md                      # AI engineering rules, invariants, PowerShell 5.1 commands
├── CMakeLists.txt                 # C++20/CUDA 20 build (v1.1.0), RocketSim::CUDA & LibTorch targets
├── CMakePresets.json              # win-x64-ninja-release & win-x64-ninja-release-torch presets
├── GEMINI.md                      # Antigravity entrypoint & progressive skill disclosure index
├── LICENSE                        # MIT License
├── README.md                      # This file
├── skills-lock.json               # Exact commit/hash lockfile for all 18 skills
├── benchmarks/
│   └── bench_rollout.cu           # gigalearn_cuda_bench rollout benchmark (eager & --cuda-graph)
├── docs/
│   ├── ARCHITECTURE_MAPPING.md    # Verified 1:1 symbol map: GigaLearn-Original <-> RocketSim-CUDA
│   ├── BENCHMARKS.md              # Phase 1–3 rollout, PPO, AMP, self-play & sanitizer results
│   ├── DECISIONS.md               # ADRs (ADR-001..ADR-007 covering Phase 0 through v1.0.0)
│   ├── ENVIRONMENT.md             # Audited toolchain, LibTorch 2.16+cu134, CMake presets & DLLs
│   └── SKILLS.md                  # 1:1 inventory of all 18 installed skills
├── include/gigalearn_cuda/
│   ├── action_parser.cuh          # DefaultAction 90x8 table, masks, and gather/zero kernels
│   ├── common.cuh                 # Constants, pad permutations, CudaStream, CudaGraphHandle, DeviceBuffer RAII
│   ├── env_set.cuh                # GpuEnvSet zero-copy rollout orchestrator (eager & graphed)
│   ├── experience_buffer.hpp      # Pre-allocated VRAM ExperienceBuffer, active-batch views & randperm
│   ├── gae.hpp                    # LibTorch GAE::compute_cuda wrapper
│   ├── gae_kernel.cuh             # Pure-CUDA GAE reverse-scan kernel launcher
│   ├── learner.hpp                # LearnerConfig, TrainSummary & Learner orchestrator
│   ├── models.hpp                 # Model, ModelSet, CudaAutocastGuard, masked categorical & grad clip
│   ├── obs_builder.cuh            # DefaultObs & DefaultObsPadded GPU observation kernels
│   ├── policy_version_manager.hpp # GPU PolicyVersionManager, SkillRating & self-play/ELO evaluator
│   ├── ppo_learner.hpp            # PPOLearnerConfig, AmpMode, CudaGradScaler & PPOLearner
│   ├── rocketsimvis_sender.hpp    # Native C++ Winsock2 RocketSimVis UDP sender (zero pybind11)
│   ├── runtime_probe.cuh          # RuntimeProbeResult & probe_runtime() public interface
│   ├── state_setter.cuh           # KickoffState, FuzzedKickoffState & RandomState GPU mutators
│   ├── terminal_reward.cuh        # Terminal conditions & fused 7-term ZeroSum reward kernels
│   ├── torch_env_view.hpp         # Zero-copy torch::from_blob & CUDAStream bridge
│   ├── version.hpp                # Version macros and constexpr constants (1.1.0)
│   ├── welford_kernel.cuh         # Pure-CUDA scalar & batched Welford (host & device-count) launchers
│   └── welford_stat.hpp           # GPU WelfordStat & BatchedWelfordStat wrappers
├── src/
│   ├── action_parser.cu           # DefaultAction __constant__ tables & CUDA kernels
│   ├── env_set.cu                 # GpuEnvSet lifecycle, step(), reset_masked(), step_and_reset_graphed()
│   ├── experience_buffer.cpp      # Static VRAM ExperienceBuffer & GPU minibatch indexing
│   ├── gae.cpp                    # Tensor validation & CUDA GAE dispatch
│   ├── gae_kernel.cu              # Coalesced reverse-scan GAE CUDA kernel
│   ├── learner.cpp                # Eager/graphed rollout + GAE + PPO + self-play/ELO + vis loop
│   ├── models.cpp                 # MLP builders, orthogonal init, CudaAutocastGuard, save/load, grad clip
│   ├── obs_builder.cu             # DefaultObs / DefaultObsPadded CUDA kernels
│   ├── policy_version_manager.cpp # Frozen checkpoint snapshots, GPU matchmaking & ELO evaluation
│   ├── ppo_learner.cpp            # Pure-GPU PPO update with AMP & GPU CudaGradScaler
│   ├── rocketsimvis_sender.cpp    # Winsock2 UDP socket & single-env RocketSimVis JSON serializer
│   ├── runtime_probe.cu           # CUDA device query + live SimContext(4, 2, stream) probe
│   ├── state_setter.cu            # Philox RNG init & GPU state-setter kernels
│   ├── terminal_reward.cu         # Event deltas, terminal conditions & fused reward kernel
│   ├── torch_env_view.cpp         # External CUDAStream binding & from_blob views
│   ├── train_main.cpp             # gigalearn_cuda_train CLI (--cuda-graph, --amp, --self-play, --elo, --render-env)
│   ├── welford_kernel.cu          # Chan's parallel Welford CUDA kernels & device-indexed store helpers
│   └── welford_stat.cpp           # GPU WelfordStat / BatchedWelfordStat & JSON persistence
└── tests/
    ├── test_parity.cu             # CTest gigalearn_cuda_parity (7 differential & CUDA Graph suites)
    ├── test_smoke.cu              # CTest gigalearn_cuda_smoke executable
    ├── test_torch_integration.cpp # CTest gigalearn_cuda_torch_test (9 LibTorch/PPO/Graph/AMP/ELO tests)
    └── test_vis_sender.cpp        # CTest gigalearn_cuda_vis_test (UDP loopback & JSON schema verification)
```

---

## Documentation

- **[Benchmarks (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)** - Verified Phase 1-3 rollout (`1v1`, `2v2`) and PPO training (`1v0`, `1v1`, `--cuda-graph`, `--amp bf16|fp16`, `--self-play --elo`) plus Phase 4 curriculum validation on RTX 5060, `compute-sanitizer` Windows host evidence, comparison against `RLGym-CUDA`, and reproducible PowerShell 5.1 commands.
- **[Config Schema (`docs/CONFIG_SCHEMA.md`)](docs/CONFIG_SCHEMA.md)** - `config.json` fields, clamp ranges, `metrics.jsonl` and `GLR1` replay format.
- **[Linux Multi-GPU Deploy (`docs/DEPLOY_LINUX_MULTIGPU.md`)](docs/DEPLOY_LINUX_MULTIGPU.md)** - Linux (Ubuntu 22.04/24.04), 1..N NVIDIA GPUs, LibTorch CUDA 13.4, NCCL, supervisor, and `tools/setup_linux_server.sh`.
- **[Environment & Toolchain Audit (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Verified MSVC/CUDA/CMake/Ninja/RTX 5060 versions, standalone `2.16.0+cu134` LibTorch setup, `RLGym-CUDA\.venv` CUDA 12.8 ABI incompatibility analysis, CMake target isolation, and `RocketSim-CUDA` consumption details.
- **[Architecture & Symbol Mapping (`docs/ARCHITECTURE_MAPPING.md`)](docs/ARCHITECTURE_MAPPING.md)** — Symbol-verified 1:1 mapping from `GigaLearn-Original` (`GGL` and `RLGC`) to `RocketSim-CUDA` SoA pointers (`SimContext`, `BallStateSoA`, `CarStateSoA`, `ArenaStateSoA`, `CarControlsSoA`, `GameEventTracker*`) and `RLGym-CUDA` GPU lessons.
- **[Architecture Decision Records (`docs/DECISIONS.md`)](docs/DECISIONS.md)** — ADRs (`ADR-001` through `ADR-007`) covering the C++20/CUDA/LibTorch stack, `RocketSim-CUDA` integration, caller-owned `cudaStream_t`, monolithic CUDA Graph capture, mixed-precision `bf16`/`fp16`, and native `RocketSimVis` + `PolicyVersionManager`.
- **[Project-Scoped Skills Inventory (`docs/SKILLS.md`)](docs/SKILLS.md)** — 1:1 inventory of all 18 skills in `.agents/skills/` and `skills-lock.json`.

---

## License

MIT License — see [LICENSE](LICENSE).
