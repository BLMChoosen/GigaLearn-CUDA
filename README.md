<div align="center">

# GigaLearn-CUDA

**Zero-Copy Native C++20 / CUDA / LibTorch PPO Engine over `RocketSim-CUDA`**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](https://en.cppreference.com/w/cpp/20)
[![CUDA](https://img.shields.io/badge/CUDA-13.4%20(sm__120)-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![CMake](https://img.shields.io/badge/CMake-3.24%2B%20%7C%20Ninja-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-lightgrey.svg)]()

<br>

<img src="assets/banner.png" alt="GigaLearn-CUDA Banner" width="800"/>

<p align="center">
  The third pillar of the GPU Rocket League RL ecosystem alongside <a href="../RocketSim">RocketSim-CUDA</a> and <a href="../RLGym-CUDA">RLGym-CUDA</a>: a clean-room, open-source C++20/CUDA reimplementation inspired by <a href="https://github.com/ZealanL/GigaLearnCPP-Leak">GigaLearnCPP</a> that executes <strong>rollout, observations, rewards, action masking, policy inference, GAE, and PPO updates 100% in GPU VRAM</strong> directly on <code>rocketsim_cuda::SimContext</code> pointers.
</p>

</div>

> **Current Status — Phase 1 Complete (Zero-Copy GPU Rollout Pipeline):**
> `GigaLearn-CUDA` (`v0.1.0`) implements `GpuEnvSet` and custom CUDA kernels for `DefaultAction`, `DefaultObs`/`DefaultObsPadded`, `KickoffState`/`FuzzedKickoffState`/`RandomState`, `GoalScoreCondition`/`NoTouchCondition`/`TimeoutCondition`, and fused 7-term `CommonRewards` + `ZeroSumReward` directly on `RocketSim::CUDA` SoA pointers. On NVIDIA GeForce RTX 5060 (`sm_120`), both CTest suites (`gigalearn_cuda_smoke` and `gigalearn_cuda_parity`) pass and `gigalearn_cuda_bench` achieves **`4,443,088` env/s** (`1v1`, **~2.81x** faster than `RLGym-CUDA` eager) and **`2,174,866` env/s** (`2v2`, **~1.46x** faster than `RLGym-CUDA` eager) without CUDA Graph capture yet. LibTorch PPO (`GIGALEARN_ENABLE_TORCH=ON`) begins in Phase 2.

---

## Ecosystem Overview

| Pillar | Repository | Stack & Role | Verified Baseline |
| :--- | :--- | :--- | :--- |
| **1. Physics Engine** | [`RocketSim`](../RocketSim) (`rocketsim-cuda` `v0.1.10`) | C++20 + CUDA SoA physics (`SimContext`, Soccar 1v0–3v3, 4-wheel suspension, boost pads, `GameEventTracker`, goal-mouth SDF fix in `0.1.10`) | Multi-arena GPU stepping + zero-copy device pointers |
| **2. Python RL Layer** | [`RLGym-CUDA`](../RLGym-CUDA) (`rlgym-cuda` `v0.2.0`) | Python `3.14` + PyTorch `2.11.0+cu128` zero-copy DLPack wrapper matching `RLGym v2` | Up to **`5.08M` env/s** (`1v1`, 3-segment CUDA Graphs) and **`~180k–190k` agent/s** end-to-end PPO (`1v0`, RTX 5060) |
| **3. Native C++ Trainer** | **`GigaLearn-CUDA`** (`v0.1.0` Phase 1) | Native C++20 + CUDA + LibTorch PPO engine directly consuming `SimContext` SoA pointers without Python in the hot path | **`4.44M` env/s** (`1v1`), **`2.17M` env/s** (`2v2`) eager rollout on RTX 5060 (`sm_120`); `smoke` + `parity` CTest passing |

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
- **Caller-owned `cudaStream_t`:** `SimContext(num_envs, cars_per_env, stream)` accepts a non-default stream natively in C++, enabling unified stream ordering and full-iteration CUDA Graph capture (see [ADR-003](docs/DECISIONS.md#adr-003-caller-owned-cudastream_t-and-end-to-end-cuda-graph-capture)).

---

## Phase 1 Capabilities & Rollout Throughput

`GpuEnvSet` (`include/gigalearn_cuda/env_set.cuh`) wraps `rocketsim_cuda::SimContext` on a caller-owned `cudaStreamNonBlocking` stream with pre-allocated, fixed-address VRAM buffers and zero host-device copies in `step()`, `reset_masked()`, and `step_and_reset()`:

- **Action Parser (`action_parser.cuh`):** 90-action `DefaultAction` lookup table (`[90, 8]`) and `ground`/`air`/`jump`/`boost` bitmasks in `__constant__` memory, with per-car action mask generation, gather, and masked reset zeroing.
- **Observation Builders (`obs_builder.cuh`):** `DefaultObs` and `DefaultObsPadded` kernels with canonical `RocketSim` ↔ `GigaLearn-Original` boost-pad ordering, Blue/Orange coordinate mirroring, explicit `has_flip_or_jump` derivation, and register-level Philox slot shuffling.
- **State Setters (`state_setter.cuh`):** `KickoffState`, `FuzzedKickoffState`, and `RandomState` GPU mutators driven by per-car `curandStatePhilox4_32_10_t` states.
- **Terminals & Fused Rewards (`terminal_reward.cuh`):** `GoalScoreCondition`, `NoTouchCondition`, and `TimeoutCondition` (with `NORMAL` over `TRUNCATED` precedence) paired with a single-pass fused kernel for `GoalReward`, `TouchReward`, `EventReward`, `VelocityBallToGoalReward`, `VelocityPlayerToBallReward`, `AlignBallGoalReward`, `SaveBoostReward`, and per-term `ZeroSumReward`.
- **Verified RTX 5060 Throughput (`num_envs=4096`, `tick_skip=8`, `steps=500`):** **`4,443,088` env/s** (`8,886,176` agent/s, `35,544,702` ticks/s) in `1v1` and **`2,174,866` env/s** (`8,699,465` agent/s, `17,398,930` ticks/s) in `2v2`. See [Benchmarks (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md) for full details and `RLGym-CUDA` comparisons.

---

## Prerequisites

Verified on Windows x64 (`win_amd64`, PowerShell 5.1):

- **GPU & Driver:** NVIDIA CUDA GPU with Compute Capability `>= 7.0` (verified on **NVIDIA GeForce RTX 5060**, `sm_120`, Driver `621.24`).
- **Compiler:** Visual Studio Build Tools `18.9.2` (MSVC toolset `14.51.36231` / `cl.exe` `19.51.36256`).
- **CUDA Toolkit:** `13.4` (`V13.4.92`, `nvcc`).
- **Build System:** `CMake >= 3.24` (verified `4.4.3`) and `Ninja` (verified `1.13.2`).
- **Physics Engine:** Sibling `../RocketSim` repository (or prebuilt `RocketSim/build/rocketsim_cuda_core.lib` for `Release` builds). Note that `RocketSim/CMakeLists.txt` currently requires Python `>= 3.9` + `nanobind` when consumed via `SUBDIRECTORY` mode.
- **LibTorch (Disabled in Phase 0–1, `GIGALEARN_ENABLE_TORCH=OFF`):** Required starting in Phase 2 (`PPOLearner` / `ModelSet`). Must match the installed CUDA Toolkit ABI (CUDA 13.x)—see [Environment & Toolchain Audit](docs/ENVIRONMENT.md#libtorch-audit--cuda-13-compatibility).

---

## Quick Start (Windows PowerShell 5.1)

Run from `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA` inside a Visual Studio Developer Shell:

```powershell
# 1. Load MSVC x64 toolchain into PowerShell 5.1
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"

# 2. Enter repository root
Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA

# 3. Configure, build, and run CTest (gigalearn_cuda_smoke + gigalearn_cuda_parity)
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
ctest --preset win-x64-ninja-release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest failed" }

# 4. Run the RTX 5060 rollout benchmark (1v1 and 2v2)
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
```

Expected `gigalearn_cuda_smoke` output (run directly via `.\build\win-x64-ninja-release\gigalearn_cuda_smoke.exe`):

```text
GigaLearn-CUDA v0.1.0
  cuda_device_count : 1
  device_name       : NVIDIA GeForce RTX 5060
  compute_cap       : sm_120
  rocketsim_linked  : true
  torch_linked      : false
  sim_envs_verified : 4
  cuda_error_code   : 0
```

---

## Repository Layout

```text
GigaLearn-CUDA/
├── .agents/skills/                # 18 project-scoped skills (SKILL.md)
├── .gitattributes
├── .gitignore
├── AGENTS.md                      # AI engineering rules, invariants, PowerShell 5.1 commands
├── CMakeLists.txt                 # C++20/CUDA 20 build, RocketSim::CUDA & optional Torch wiring
├── CMakePresets.json              # win-x64-ninja-release configure/build/test presets
├── GEMINI.md                      # Antigravity entrypoint & progressive skill disclosure index
├── LICENSE                        # MIT License
├── README.md                      # This file
├── skills-lock.json               # Exact commit/hash lockfile for all 18 skills
├── benchmarks/
│   └── bench_rollout.cu           # gigalearn_cuda_bench end-to-end GPU rollout benchmark
├── docs/
│   ├── ARCHITECTURE_MAPPING.md    # Verified 1:1 symbol map: GigaLearn-Original <-> RocketSim-CUDA
│   ├── BENCHMARKS.md              # Phase 1 RTX 5060 rollout benchmarks & RLGym-CUDA comparison
│   ├── DECISIONS.md               # ADRs (stack, RocketSim dependency, CUDA Graphs, roadmap)
│   ├── ENVIRONMENT.md             # Audited toolchain, LibTorch ABI note, CMake/RocketSim details
│   └── SKILLS.md                  # 1:1 inventory of all 18 installed skills
├── include/gigalearn_cuda/
│   ├── action_parser.cuh          # DefaultAction 90x8 table, masks, and gather/zero kernels
│   ├── common.cuh                 # Constants, pad permutations, CudaStream, DeviceBuffer RAII
│   ├── env_set.cuh                # GpuEnvSet zero-copy rollout orchestrator
│   ├── obs_builder.cuh            # DefaultObs & DefaultObsPadded GPU observation kernels
│   ├── runtime_probe.cuh          # RuntimeProbeResult & probe_runtime() public interface
│   ├── state_setter.cuh           # KickoffState, FuzzedKickoffState & RandomState GPU mutators
│   ├── terminal_reward.cuh        # Terminal conditions & fused 7-term ZeroSum reward kernels
│   └── version.hpp                # Version macros and constexpr constants
├── src/
│   ├── action_parser.cu           # DefaultAction __constant__ tables & CUDA kernels
│   ├── env_set.cu                 # GpuEnvSet lifecycle, step(), reset_masked(), step_and_reset()
│   ├── obs_builder.cu             # DefaultObs / DefaultObsPadded CUDA kernels
│   ├── runtime_probe.cu           # CUDA device query + live SimContext(4, 2, stream) probe
│   ├── state_setter.cu            # Philox RNG init & GPU state-setter kernels
│   └── terminal_reward.cu         # Event deltas, terminal conditions & fused reward kernel
└── tests/
    ├── test_parity.cu             # CTest gigalearn_cuda_parity differential & invariance suite
    └── test_smoke.cu              # CTest gigalearn_cuda_smoke executable
```

---

## Documentation

- **[Benchmarks (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)** — Verified Phase 1 `1v1` and `2v2` RTX 5060 rollout measurements, comparison against `RLGym-CUDA`, and reproducible PowerShell 5.1 benchmark commands.
- **[Environment & Toolchain Audit (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Verified MSVC/CUDA/CMake/Ninja/RTX 5060 versions, `RLGym-CUDA\.venv` CUDA 12.8 LibTorch ABI incompatibility analysis, standalone CUDA 13 LibTorch setup, and `RocketSim-CUDA` CMake consumption details.
- **[Architecture & Symbol Mapping (`docs/ARCHITECTURE_MAPPING.md`)](docs/ARCHITECTURE_MAPPING.md)** — Symbol-verified 1:1 mapping from `GigaLearn-Original` (`GGL` and `RLGC`) to `RocketSim-CUDA` SoA pointers (`SimContext`, `BallStateSoA`, `CarStateSoA`, `ArenaStateSoA`, `CarControlsSoA`, `GameEventTracker*`) and `RLGym-CUDA` GPU lessons.
- **[Architecture Decision Records (`docs/DECISIONS.md`)](docs/DECISIONS.md)** — ADRs covering the C++20/CUDA/LibTorch stack, `RocketSim-CUDA` integration strategy, caller-owned `cudaStream_t` + CUDA Graph capture design, and Phase 0 → Phase 3 roadmap.
- **[Project-Scoped Skills Inventory (`docs/SKILLS.md`)](docs/SKILLS.md)** — 1:1 inventory of all 18 skills in `.agents/skills/` and `skills-lock.json`.

---

## License

MIT License — see [LICENSE](LICENSE).
