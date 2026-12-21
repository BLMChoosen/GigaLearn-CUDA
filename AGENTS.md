# AGENTS.md — GigaLearn-CUDA

Universal instructions for AI coding agents working in `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA`.

## Project Identity & Goal

- **Project:** `GigaLearn-CUDA` (C++20 / CUDA / LibTorch, MIT license, `CMake >= 3.24`, Ninja, MSVC + NVCC).
- **Goal:** High-throughput, zero-copy GPU PPO trainer inspired by `GigaLearnCPP-Leak` (`GigaLearn-Original`), operating directly on `RocketSim-CUDA` `SimContext` VRAM Struct-of-Arrays (SoA) pointers.
- **Hot-Path Thesis:** `rollout + obs + reward + inference + GAE + PPO update` execute 100% in GPU VRAM with **zero Python in the hot path** (`cudaStream_t` + custom CUDA kernels + LibTorch `torch::from_blob` views).
- **Current Phase (Phase 0):** Oracle setup, project-scoped skills, toolchain audit, C++20/CUDA/CMake scaffold + GPU smoke test, and verified 1:1 technical documentation. Do **not** implement the full PPO trainer until Phase 1+.

## Ecosystem & Read-Only Oracles

All sibling repositories below are **strictly read-only** from this workspace. Never modify, stage, or commit inside them.

| Repository | Absolute Path | Verified Baseline | Rule |
| :--- | :--- | :--- | :--- |
| **RocketSim-CUDA** | `C:\Users\Choosen\Documents\Estudo-Executor\RocketSim` | `a30d0ac2` (`0.1.10` goal-mouth SDF fix; `rocketsim_cuda_core`) | **Read-only.** Inspect `include/rocketsim_cuda/sim_context.cuh`, `types/*.cuh`, `src/cuda/step_kernel.cu`, and `CMakeLists.txt` before citing C++ symbols or CMake targets. |
| **RocketSim-Original** | `C:\Users\Choosen\Documents\Estudo-Executor\RocketSim-Original` | `c2baacb` | **Read-only.** Reference CPU RocketSim physics/constants (`CarState::HasFlipOrJump()`, etc.). |
| **RLGym-CUDA** | `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA` | `6fba8d4` (`rlgym-cuda 0.2.0`) | **Read-only.** Reference GPU tensor adapters, stream-0 vs CUDA Graph lessons (`docs/BENCHMARKS.md`), and `.venv` audit notes. |
| **RLGym-Original** | `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-Original` | `2fc8d43` | **Read-only.** Reference RLGym v2 modular abstractions. |
| **GigaLearn-Original** | `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-Original` | `86e11c3` (`ZealanL/GigaLearnCPP-Leak`) | **Read-only.** Reference `GigaLearnCPP` (`GGL::Learner`, `PPOLearner`, `ExperienceBuffer`, `GAE`, `ModelSet`) and `RLGymCPP` (`RLGC::EnvSet`, `ObsBuilder`, `Reward`, `ActionParser`, `StateSetter`, `TerminalCondition`). |

Always read the actual source file on disk before citing any class, struct, field, method signature, header path, or CMake target.

## Core Architectural Invariants

1. **Zero Host-Device Copies in Hot Path:** Rollout stepping, observation building, reward/terminal evaluation, action parsing, masked resets, policy/critic inference, GAE computation, and PPO updates must remain 100% in GPU VRAM. Never insert `cudaMemcpy` host round-trips, `.cpu()`, `.to(torch::kCPU)`, or per-arena CPU loops inside rollout or training steps.
2. **Caller-Owned `cudaStream_t` Lifetime:** Instantiate `rocketsim_cuda::SimContext(num_envs, cars_per_env, stream)` with an explicit non-default stream (e.g., `cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)`) to avoid legacy stream-0 CUDA Graph capture conflicts. Always destroy `SimContext` **before** calling `cudaStreamDestroy(stream)` (see `src/runtime_probe.cu`).
3. **`RocketSim` Action Tensor Column Order:** `SimContext::Step(batch_size, actions_tensor)` reads a flat `[total_cars, 8]` `float32` device pointer (`src/cuda/step_kernel.cu`) in exact column order:
   `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]` (indices `0..7`; jump/boost/handbrake thresholded at `> 0.5f`). Note that `CarControlsSoA` declares `boost` before `jump` as separate arrays, whereas `actions_tensor` places `jump` at column `5` and `boost` at column `6`.
4. **`has_flipped` vs `has_flip` / `HasFlipOrJump()` Semantics:** `CarStateSoA::has_flipped` (`uint8_t`) is `1` when the car **has already flipped** since becoming airborne. In `GigaLearn-Original` (`Player::HasFlipOrJump()`), flip/jump availability means the car can still jump or flip. Derive availability explicitly from `is_on_ground`, `has_jumped`, `has_double_jumped`, `has_flipped`, and `air_time_since_jump` instead of aliasing `has_flipped`.
5. **LibTorch CMake Discipline (`GIGALEARN_ENABLE_TORCH`):** Keep `GIGALEARN_ENABLE_TORCH=OFF` by default until a CUDA-13-compatible standalone LibTorch (`CMAKE_PREFIX_PATH`) is configured. Do **not** link `RLGym-CUDA\.venv`'s `torch 2.11.0+cu128` against CUDA Toolkit `13.4` (`nvcc 13.4.92`) to avoid CUDA 12.8 vs 13.4 runtime ABI mismatches.
6. **RocketSim Integration Modes:** `CMakeLists.txt` defaults `GIGALEARN_ROCKETSIM_MODE=AUTO` (preferring `SUBDIRECTORY` with `ROCKETSIM_BUILD_TESTS=OFF` when `RocketSim/CMakeLists.txt`, Python, and `nanobind` are available; falling back to `Release` `PREBUILT` or `OFF`). Never edit `RocketSim/CMakeLists.txt` from this repo.

## Verified Build & Test Commands (Windows PowerShell 5.1)

Verified workstation baseline: `NVIDIA GeForce RTX 5060` (`sm_120`, Driver `621.24`), CUDA Toolkit `13.4` (`V13.4.92`), VS Build Tools `18.9.2` (MSVC `14.51.36231`), CMake `4.4.3`, Ninja `1.13.2`.

```powershell
# 1. Initialize MSVC x64 Developer Shell in PowerShell 5.1
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"

# 2. Configure, build, and run CTest smoke suite from GigaLearn-CUDA root
Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
ctest --preset win-x64-ninja-release --output-on-failure
```

## Repository Layout

- `CMakeLists.txt`, `CMakePresets.json` — C++20/CUDA build (`gigalearn_cuda_core` / `GigaLearn::CUDA`, `win-x64-ninja-release` preset targeting `sm_120`).
- `include/gigalearn_cuda/` — Public C++/CUDA headers (`version.hpp`, `runtime_probe.cuh`).
- `src/` — CUDA/C++ implementation files (`runtime_probe.cu`).
- `tests/` — CTest executables (`test_smoke.cu` -> `gigalearn_cuda_smoke`).
- `docs/` — Verified architecture mapping (`ARCHITECTURE_MAPPING.md`), ADRs (`DECISIONS.md`), toolchain audit (`ENVIRONMENT.md`), and skill inventory (`SKILLS.md`).
- `.agents/skills/` & `skills-lock.json` — Tracked project-scoped agent skills (18 skills; do not gitignore or delete).

## Verification Before Finishing

1. Run `cmake --build --preset win-x64-ninja-release` and `ctest --preset win-x64-ninja-release --output-on-failure` after any C++/CUDA/CMake edit.
2. Confirm `git status --porcelain` is empty in all 5 read-only sibling repositories (`RocketSim`, `RocketSim-Original`, `RLGym-CUDA`, `RLGym-Original`, `GigaLearn-Original`).
3. Confirm `build/` remains gitignored and `.agents/skills/` + `skills-lock.json` remain tracked.
