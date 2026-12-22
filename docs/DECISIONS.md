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

- **Status:** Accepted & Implemented (`v1.0.0`, Phase 0–3)
- **Context:**
  - `RocketSimBatchedEnv` in Python left `SimContext`'s stream as `nullptr` (legacy stream `0`), which forced `RLGym-CUDA` into a 3-segment CUDA Graph workaround around `sim.step_actions` and `sim.reset_masked`.
  - In C++, `rocketsim_cuda::SimContext(num_envs, cars_per_env, stream)` natively accepts a caller-owned `cudaStream_t`.
- **Decision:**
  1. `GigaLearn-CUDA` always allocates and owns a non-default stream (`cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)`) and passes it to `SimContext`, custom CUDA kernels, and LibTorch (`c10::cuda::CUDAStream` / `CUDAStreamGuard`).
  2. Enforce strict RAII destruction order: all `at::cuda::CUDAGraph` / `CudaGraphHandle` objects, `PolicyVersionManager`, `PPOLearner`, `ExperienceBuffer`, `WelfordStat`, `TorchEnvView`, and `SimContext` must be synchronized, drained (`CUDACachingAllocator::emptyCache()`), and destroyed **before** `cudaStreamDestroy(stream)`.
  3. Pre-allocate fixed-address SoA/tensor buffers (`obs`, `action_masks`, `actions`, `rewards`, `terminated`, `truncated`, `d_reset_mask`) so the rollout step can be captured into a **single** monolithic `cudaGraph_t` / `cudaGraphExec_t` (or `at::cuda::CUDAGraph`) on the caller-owned stream.
- **Consequences:**
  - **Pros:** Eliminates stream-0 capture failures (`cudaErrorStreamCaptureUnsupported`) and cuts CPU launch latency across thousands of parallel arenas (`5.57M` env/s `1v1` rollout, `~2.3x–2.7x` higher `sps_env` in `Learner`).
  - **Cons:** Requires static buffer addresses, stream-ordered device RNG (`curandStatePhilox4_32_10_t` / `CUDAGeneratorImpl`), and explicit exception-unwind capture guards.

---

## ADR-004: Phased Implementation Roadmap (Phase 0 → Phase 3)

- **Status:** Completed (`v1.0.0`)
- **Decision:** Execute `GigaLearn-CUDA` across four incremental, benchmark-gated phases:

| Phase | Scope & Deliverables | Exit Gate |
| :--- | :--- | :--- |
| **Phase 0** *(Completed)* | Read-only `GigaLearn-Original` oracle (`86e11c38`), 18 project-scoped skills + `skills-lock.json`, AI-ready `AGENTS.md`/`GEMINI.md`, toolchain/LibTorch/RocketSim audit, C++20/CUDA/CMake scaffold (`gigalearn_cuda_core`), live `SimContext` smoke test, verified 1:1 docs | `cmake/build/ctest` (`gigalearn_cuda_smoke`) pass on `sm_120`; all 5 sibling repos clean |
| **Phase 1** *(Completed)* | Zero-copy GPU environment pipeline (`GpuEnvSet` over `SimContext`): `DefaultObs` / `DefaultObsPadded` CUDA kernels, `DefaultAction` + masking kernel, `KickoffState` / `FuzzedKickoffState` / `RandomState` GPU mutators, `GoalScoreCondition` / `NoTouchCondition` / `TimeoutCondition` kernels, fused `CommonRewards` + `ZeroSumReward` kernels | Differential & parity tests (`gigalearn_cuda_parity`) + rollout benchmark exceeding `RLGym-CUDA` eager baseline (`4.44M` vs `1.58M` env/s `1v1`) |
| **Phase 2** *(Completed)* | Standalone CUDA 13.4 LibTorch (`GIGALEARN_ENABLE_TORCH=ON`): zero-copy `torch::from_blob` views, `Model` / `ModelSet` (`shared_head`, `policy`, `critic`, `Adam`/`AdamW`), GPU `ExperienceBuffer`, custom CUDA `GAE` scan kernel, GPU `WelfordStat`, `PPOLearner` + `Learner` training loop | End-to-end `1v0` / `1v1` PPO training convergence on RTX 5060 with `cudaMemcpy = 0` in hot path (`297k`–`390k` agent/s vs `~190k` in `RLGym-CUDA`) |
| **Phase 3** *(Completed, `v1.0.0`)* | Monolithic 1-step CUDA Graph capture (`--cuda-graph`), mixed-precision Tensor Cores (`--amp fp16|bf16` + GPU `CudaGradScaler`), `PolicyVersionManager` + GPU self-play/ELO (`--self-play --elo`), native C++ Winsock2 `RocketSimVis` UDP sender (`--render-env`, zero `pybind11`), CI workflow, `compute-sanitizer` check, and release `v1.0.0` benchmarks | CTest `3/3` (`TORCH=OFF`) & `4/4` (`TORCH=ON`, `9` torch tests), `5.57M` env/s rollout, `609k`–`629k` overall PPO agent/s, `0 NaN/Inf`, flat VRAM, sibling repos clean |

---

## ADR-005: Monolithic 1-Step CUDA Graph, Device-Counter Welford & Active-Batch Views

- **Status:** Accepted & Implemented (`v1.0.0`)
- **Context:**
  - Capturing an entire `T`-step rollout (`T = 64` or `128`) as an unrolled `T`-step graph multiplies graph node count, instantiation time, and memory pool pressure linearly with `T`.
  - Moreover, `--normalize-obs` (`BatchedWelfordStat`) originally passed host `int64_t count_` by value into CUDA kernels, which would freeze `count_` to its capture-time value across replays, while `--self-play` switches the active learning batch from `B` agents to `B / 2` agents without reallocating VRAM.
- **Decision:**
  1. **1-Step Graph + Device Step Index:** Capture **1** fixed-address rollout step (`Obs -> Welford Norm -> ModelSet Forward/Sampling/Critic -> Device-Indexed Store -> ActionGather -> SimContext::Step x tick_skip -> Terminal/Reward -> Telemetry Accum -> TruncBootstrap Critic -> ResetMasked -> StateSetter -> ++d_step_idx`) into `at::cuda::CUDAGraph` (and into `CudaGraphHandle` for `GpuEnvSet::step_and_reset_graphed`), replaying `T` times per update with constant ~25–35 graph nodes and `<5 ms` instantiation. Guard capture/teardown with a local RAII `RolloutGraphGuard` that aborts incomplete stream captures on exception unwind before synchronizing and destroying graphs.
  2. **Device-Counter Welford (`d_count_`):** Maintain a `{1}` `kInt64` CUDA tensor `d_count_` updated via a 1-thread `k_add_i64` kernel after `BatchedWelfordStat::update` / `normalize` inside captured graphs, keeping `count_` `mutable` for lazy D2H sync in `const` accessors/checkpoint serialization.
  3. **`ExperienceBuffer` Active-Batch Views (`set_active_batch_agents`):** Pre-allocate backing VRAM once for `[T, B_max, ...]` and expose contiguous `[T, active_batch_agents, ...]` slices via `torch::from_blob`, allowing `full_batch_graph_` (`B`) and `self_play_graph_` (`B/2`) to share one zero-reallocation buffer.
- **Consequences:**
  - **Pros:** Constant-size graph capture independent of `T`; `~2.3x–2.7x` rollout `sps_env` boost (`1v0` `765k -> 1.75M–2.06M`; `1v1` `1.45M -> 2.10M–2.41M`); full compatibility with `--normalize-obs` and `--self-play`; clean `--no-cuda-graph` eager fallback.
  - **Cons:** Separate graph slots (`full_batch_graph_` vs. `self_play_graph_`) and fixed opponent team index (`old_team = 1`) during graphed self-play.

---

## ADR-006: Mixed Precision Tensor Cores (`--amp fp16|bf16`) & GPU `CudaGradScaler`

- **Status:** Accepted & Implemented (`v1.0.0`)
- **Context:**
  - Discrete action masking (`-1e9f` logit fill) and exponentiated PPO importance ratios overflow `float16` (`max ~65504`) if evaluated inside `fp16` autocast, and PyTorch/LibTorch autocast caches converted weights across steps unless cleared after optimizer updates or disabled inside CUDA Graph captures.
- **Decision:**
  1. Keep all master model parameters and `Adam`/`AdamW` optimizer states in `torch::kFloat32`.
  2. Wrap only `Model::forward()` calls in an RAII `CudaAutocastGuard` (`ATen/autocast_mode.h`) that disables autocast caching during CUDA Graph capture and calls `at::autocast::clear_cache()` when exiting the outermost guard so cached half/bfloat16 weights never go stale after `step_optims()`.
  3. Cast `logits` and `values` back to `torch::kFloat32` immediately outside `CudaAutocastGuard` before `-1e9f` action masking, `log_softmax`, `multinomial`, `exp(logratio)`, and loss reduction.
  4. Support `--amp bf16` (zero scaler, zero extra syncs) and `--amp fp16` via GPU-resident `CudaGradScaler` (`at::_amp_foreach_non_finite_check_and_unscale_` + `at::_amp_update_scale_`, using a 4-byte `found_inf_.item<float>()` guard per minibatch to skip `Adam::step()` cleanly on overflow).
- **Consequences:**
  - **Pros:** `0 NaN/Inf` across both `bf16` and `fp16`; `--cuda-graph --amp bf16` achieves the fastest `1v0` wall time (`34.416 s`, `609,354` overall agent/s, `~3.21x` vs `RLGym-CUDA`); `--amp fp16` cleanly handles overflow scaling (`amp_scale=32768`, `skips=1` in `1v0`; `amp_scale=65536`, `skips=0` in `1v1`).
  - **Cons:** At compact `256x256` MLP widths, PPO update GEMMs are launch/bandwidth-bound, so AMP wall-time gains over FP32 CUDA Graph are modest until hidden widths scale (`512`–`1024`).

---

## ADR-007: Native C++ `RocketSimVisSender` (Zero `pybind11`) & GPU `PolicyVersionManager`

- **Status:** Accepted & Implemented (`v1.0.0`)
- **Context:**
  - `GigaLearn-Original` embedded `pybind11` to stream arena states to `RocketSimVis` and report metrics, adding Python/GIL dependencies to a native C++ trainer.
  - Self-play and ELO skill tracking require saving frozen historical policies, running opposing teams without host index scatter/gather, and periodically evaluating skill without corrupting the main training `GpuEnvSet`.
- **Decision:**
  1. **Pure Winsock2 `RocketSimVisSender` in `gigalearn_cuda_core`:** Implement UDP JSON serialization (`127.0.0.1:9273` default) directly in C++ using `<winsock2.h>` isolated strictly inside `src/rocketsimvis_sender.cpp` (opaque `socket_handle_` in `rocketsimvis_sender.hpp`, zero `pybind11`, zero LibTorch dependency so both CMake presets compile and test it). Preserve the strict zero-copy hot-path invariant by transferring only **1** `env_idx` on demand when `--render-env >= 0` (`CopyBallStateToHost(..., 1)`, `CopyCarStateToHost`, 34-byte boost-pad slice in `BLUE_TO_RLGYM_PAD_ORDER`).
  2. **Non-Blocking GPU `PolicyVersionManager`:** Maintain frozen historical `ModelSet` snapshots (`shared_head` + `policy`), copy selected opponent weights in-place into a pre-allocated `frozen_opponent_models_` buffer (`NoGradGuard`, CUDA-Graph safe), partition Blue/Orange cars via zero-copy `slice(1, team, C, 2)`, and run periodic ELO bursts on an isolated small `GpuEnvSet` (`skill_env_set_`) using the live `obs_stat` normalization while skipping ELO updates on goal-less draws.
- **Consequences:**
  - **Pros:** Zero Python runtime dependency for live visualization or self-play; verified loopback UDP JSON schema parity (`gigalearn_cuda_vis_test`) and ELO/self-play lifecycle (`gigalearn_cuda_torch_test` + `1v1 --cuda-graph --self-play --elo`).
  - **Cons:** Platform socket implementation currently targets Winsock2 on Windows x64 (POSIX `sys/socket.h` fallback can be added trivially inside `rocketsimvis_sender.cpp` without changing the public header).

