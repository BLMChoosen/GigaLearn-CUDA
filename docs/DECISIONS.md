# Architecture Decision Records (ADRs)

This document records the core architectural decisions for `GigaLearn-CUDA`, their rationale, verified constraints, and the phased implementation roadmap from Phase 0 through Phase 3.

---

## ADR-001: Native `C++20 + CUDA + LibTorch` Zero-Copy Architecture vs. Python / PyTorch / CUDA Graphs

- **Status:** Accepted
- **Context:**
  - `GigaLearn-Original` (`GigaLearnCPP`) runs `RLGymCPP::EnvSet` on a CPU thread pool over `RocketSim::Arena*`, evaluates observations/rewards/GAE on CPU, copies experience tensors across PCIe to LibTorch on GPU, and embeds `pybind11` for metrics/rendering.
  - `RLGym-CUDA` (`v0.2.0`) moves rollout tensors onto `cuda:0` via `RocketSimBatchedEnv` DLPack views and 3-segment PyTorch CUDA Graphs (`5.08M` env/s in `1v1` rollout, `~180k–190k` agent/s in full `1v0` PPO). However, Python dispatch, `GAE` loop orchestration, and stream-0 graph splitting still cap end-to-end training throughput.
- **Decision:**
  Implement `GigaLearn-CUDA` in native **C++20 + CUDA + LibTorch C++**, executing the entire RL pipeline (`SimContext::Step` → GPU `ObsBuilder` / `Reward` / `TerminalCondition` / `Reset` kernels → LibTorch policy/critic inference via `torch::from_blob` → GPU `ExperienceBuffer` → GPU `GAE` kernel → LibTorch PPO update) 100% in GPU VRAM with **zero Python** and **zero per-step host-device transfers**.
- **Consequences:**
  - **Pros:** Eliminates Python interpreter dispatch, GIL/pybind11 overhead, and `GAE` CPU round-trips; enables unified CUDA stream orchestration.
  - **Cons:** Requires C++20/CUDA compilation (MSVC + `nvcc`) and a CUDA-ABI-matched standalone LibTorch distribution (`GIGALEARN_ENABLE_TORCH=ON` in Phase 2+).

---

## ADR-002: `RocketSim-CUDA` Dependency Strategy & Phase 0 `GIGALEARN_ENABLE_TORCH=OFF` Gate

- **Status:** Accepted
- **Context:**
  - `RocketSim` (`C:\Users\Choosen\Documents\Estudo-Executor\RocketSim`, `v0.1.10`) exports static library target `rocketsim_cuda_core` (alias `RocketSim::CUDA`).
  - `RocketSim/CMakeLists.txt` gates CPU Bullet3 and tests behind `ROCKETSIM_BUILD_TESTS` (default `ON`), **but** lines `102–129` unconditionally execute `find_package(Python 3.9 ...)` + `nanobind` for `_rocketsim_cuda`.
  - Meanwhile, the workstation has **CUDA `13.4`** (`nvcc 13.4.92`), while `RLGym-CUDA\.venv` only contains `torch 2.11.0+cu128` (**CUDA 12.8**), and `RocketSim\build\rocketsim_cuda_core.lib` was prebuilt for `sm_75` (`Release`).
- **Decision:**
  1. Provide `GIGALEARN_ROCKETSIM_MODE` (`AUTO|SUBDIRECTORY|PREBUILT|OFF`, default `AUTO`):
     - Prefer `SUBDIRECTORY` when `../RocketSim/CMakeLists.txt`, Python `>= 3.9`, and `nanobind` are available, forcing `ROCKETSIM_BUILD_TESTS=OFF` and specifying an explicit out-of-tree binary dir (`${CMAKE_BINARY_DIR}/_deps/rocketsim`) while defaulting `CMAKE_CUDA_ARCHITECTURES="120"` before `project(...)`.
     - Fallback to `PREBUILT` strictly for `Release` builds (`CMAKE_BUILD_TYPE STREQUAL "Release"`), avoiding `/MD` vs `/MDd` CRT mismatches.
  2. Keep `RocketSim` unmodified in Phase 0, and document a minimal future upstream PR wrapping `RocketSim/CMakeLists.txt` lines `102–129` in `option(ROCKETSIM_BUILD_PYTHON "Build nanobind Python bindings" ON)` so pure-C++ builds via `add_subdirectory` / `FetchContent` do not require Python/`nanobind`.
  3. Default `GIGALEARN_ENABLE_TORCH=OFF` in Phase 0 so the C++20 + CUDA 13.4 + `RocketSim::CUDA` scaffold builds and passes CTest immediately, enabling `TORCH` cleanly in Phase 2 once a standalone CUDA 13 LibTorch archive is installed.
- **Consequences:**
  - **Pros:** Native `sm_120` compilation of `RocketSim::CUDA` today, zero modification to sibling repos, clean upgrade path to `FetchContent` + CUDA 13 LibTorch.
  - **Cons:** `SUBDIRECTORY` mode temporarily requires Python + `nanobind` until the upstream `ROCKETSIM_BUILD_PYTHON` guard is added to `RocketSim`.

---

## ADR-003: Caller-Owned `cudaStream_t` and End-to-End CUDA Graph Capture

- **Status:** Accepted
- **Context:**
  - `RocketSimBatchedEnv` in Python left `SimContext`'s stream as `nullptr` (legacy stream `0`), which forced `RLGym-CUDA` into a 3-segment CUDA Graph workaround around `sim.step_actions` and `sim.reset_masked`.
  - In C++, `rocketsim_cuda::SimContext(num_envs, cars_per_env, stream)` natively accepts a caller-owned `cudaStream_t`.
- **Decision:**
  1. `GigaLearn-CUDA` must always allocate and own a non-default stream (`cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)`) and pass it to `SimContext`, custom CUDA kernels, and LibTorch (`c10::cuda::CUDAStream` / `CUDAStreamGuard`).
  2. Enforce strict RAII destruction order: `SimContext` and all GPU tensor buffers must be destroyed **before** `cudaStreamDestroy(stream)` (verified in `src/runtime_probe.cu`).
  3. In Phase 3, pre-allocate fixed-address SoA/tensor buffers (`obs`, `action_masks`, `actions`, `rewards`, `terminated`, `truncated`, `d_reset_mask`) so the entire rollout step (`ObsKernel` → Policy Forward + Sampling → `ActionGather` → `SimContext::Step` × `tick_skip` → `Terminal/RewardKernel` → `SimContext::ResetEnvironmentsMasked` → `StateSetterKernel`) can be captured into a **single** `cudaGraph_t` / `cudaGraphExec_t` on the caller-owned stream.
- **Consequences:**
  - **Pros:** Eliminates stream-0 capture failures (`cudaErrorStreamCaptureUnsupported`) and minimizes CPU launch latency across thousands of parallel arenas.
  - **Cons:** Requires static buffer addresses and stream-ordered device RNG (`curandState` / Philox counters) inside captured regions.

---

## ADR-004: Phased Implementation Roadmap (Phase 0 → Phase 3)

- **Status:** Accepted
- **Decision:** Execute `GigaLearn-CUDA` across four incremental, benchmark-gated phases:

| Phase | Scope & Deliverables | Exit Gate |
| :--- | :--- | :--- |
| **Phase 0** *(Completed)* | Read-only `GigaLearn-Original` oracle (`86e11c38`), 18 project-scoped skills + `skills-lock.json`, AI-ready `AGENTS.md`/`GEMINI.md`, toolchain/LibTorch/RocketSim audit, C++20/CUDA/CMake scaffold (`gigalearn_cuda_core`), live `SimContext` smoke test, verified 1:1 docs | `cmake/build/ctest` (`gigalearn_cuda_smoke`) pass on `sm_120`; all 5 sibling repos clean |
| **Phase 1** | Zero-copy GPU environment pipeline (`GpuEnvSet` over `SimContext`): `DefaultObs` / `DefaultObsPadded` / `AdvancedObs` CUDA kernels, `DefaultAction` + masking kernel, `KickoffState` / `FuzzedKickoffState` / `RandomState` GPU mutators, `GoalScoreCondition` / `NoTouchCondition` kernels, fused `CommonRewards` + `ZeroSumReward` kernels | Differential & parity tests vs `GigaLearn-Original` (`RLGC`) + rollout throughput benchmark exceeding `RLGym-CUDA` eager baseline |
| **Phase 2** | Enable standalone CUDA 13 LibTorch (`GIGALEARN_ENABLE_TORCH=ON`): zero-copy `torch::from_blob` views, `Model` / `ModelSet` (`shared_head`, `policy`, `critic`, `MagSGD` / `Adam` / `AdamW`), GPU `ExperienceBuffer`, custom CUDA `GAE` scan kernel, GPU `WelfordStat`, `PPOLearner` + `Learner` training loop | End-to-end `1v0` / `1v1` PPO training convergence on RTX 5060 with `cudaMemcpy = 0` in hot path and higher agent/s than `RLGym-CUDA` (`~190k` agent/s) |
| **Phase 3** | Full-iteration CUDA Graph capture on caller-owned `cudaStream_t`, Nsight Systems/Compute + `compute-sanitizer` optimization (`useHalfPrecision` / Tensor Cores), `PolicyVersionManager` + GPU self-play skill rating, and native C++ `RocketSimVis` UDP JSON + async metrics sender (no `pybind11`) | `compute-sanitizer` clean, sustained multi-million env/s & high PPO agent/s benchmarked in `docs/BENCHMARKS.md` |
