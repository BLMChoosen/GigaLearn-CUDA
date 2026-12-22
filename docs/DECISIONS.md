# Architecture Decision Records (ADRs)

This document records the core architectural decisions for `GigaLearn-CUDA`, their rationale, verified constraints, and the phased implementation roadmap from Phase 0 through Phase 5A.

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

---

## ADR-008: Phase 5A — Freestyle Network/PPO Extensions, Device-Side Detectors, 13-Mutator Curriculum, Guard Eval & Supervisor Rollback

- **Status:** Accepted & Implemented (Phase 5A, on top of `v1.1.0`)
- **Context:**
  - The local freestyle pipeline needs a more expressive policy/critic (variable widths, `SiLU`/`GELU`, residual skips), PPO LR schedules and separated policy/critic/shared-head LRs plus a BC→RL policy-freeze warmup, dedicated mechanical curriculum setups, deterministic freestyle telemetry in `metrics.jsonl`, and a low-noise rollback trigger for the LLM supervisor — all while preserving the zero-copy VRAM/CUDA-Graph invariants and keeping `RocketSim` and the other four oracle repositories read-only.
- **Decision:**
  1. **Network architecture & residual/checkpoint format (D1 resolved: one-layer residual):**
     - Add `ModelActivationType::SiLU`/`GELU` (`--activation silu|gelu`) and explicit per-network widths (`--hidden-dims`, `--critic-dims`; legacy `--hidden-dim`/`--layers` retained).
     - `--residual` wraps hidden layers with `layer_idx > 0` and equal input/output width as `ResidualBlock`: `y = x + Act(LayerNorm?(Linear(x)))`. First hidden layers and width-changing layers stay `Linear -> [LayerNorm] -> Act`. With `residual=false`, the legacy `Sequential` module layout is byte-for-byte unchanged, so old checkpoints load with identical parity.
     - Checkpoints continue to serialize the `torch::nn::Sequential` via `torch::save(seq_)` / `torch::load(seq_)` with `*_OPTIM.pt` optimizer archives and pre/post parameter-shape validation. `TRAIN_STATE.json` persists `policy_layer_sizes`, `critic_layer_sizes`, `activation`, `add_layer_norm`, `residual`, `has_shared_head`, `shared_head_layers`; resume/rollback validates topology. Old checkpoints missing new fields default to `residual=false`.
  2. **PPO schedules, separate LRs & policy freeze:**
     - Per-update progress is `p = clamp(global_steps_before_update / total_steps, 0, 1)`; `effective_lr = base_lr * lr_schedule_factor(...)` where `constant` = 1, `linear` reaches `lr_final` at `p=1` (`base + (final-base)*p`), and `cosine` uses `final + (base-final)*0.5*(1+cos(pi*p))`. Per-model base LRs resolve as CLI flag → dynamic config `ppo.policy_lr` / `ppo.critic_lr` / `ppo.shared_head_lr` (when `>= 0`) → base LR; `shared_head_lr < 0` falls back to `min(policy_lr, critic_lr)`.
     - `--freeze-policy-updates N` freezes policy (and shared head) optimizer steps for the first `N` updates counted from start/resume while the critic updates normally; `policy_frozen_remaining` is persisted in `TRAIN_STATE.json` for faithful resume. `metrics.jsonl` reports effective `lr_policy` and `lr_critic` every row.
     - **Structural vs hot-reload:** `lr_schedule`, `lr_final`, and the freeze policy are structural (CLI/checkpoint; `lr_schedule` is validated on resume) and are never hot-reloaded; per-model LR base values are dynamic config fields and hot-reload safely without touching the CUDA Graph. Old checkpoints default to `lr_schedule=constant`, `policy_frozen_remaining=freeze_policy_updates`.
  3. **13 GPU curriculum mutators & `PackedDynamicConfig`/NCCL compatibility:**
     - Extend `StateSetterMode` with `WallAirDribbleState=11`, `BackboardDoubleTapState=12`, `HoodFlickMustyState=13`; `kNumMutators=13`. Legacy indices `0..9` and modes `0..9` are unchanged. JSON keys `mutator_weights.wall_air_dribble`, `backboard_double_tap`, `hood_flick_musty` map to weight indices `10..12` and (because enum value `10` is `WeightedCurriculum`) are shifted `selected_mode += 1` in `k_apply_curriculum_state_setter` to enum values `11..13`.
     - Dynamic weights are clamped to `[0, 100]`; negative/non-finite weights treated as zero in the device sampler; an all-zero total falls back to `kickoff=1`. `PackedDynamicConfig` carries `mutator_weights[13]` plus the three new `ppo_*_lr` double fields and keeps `static_assert` trivially-copyable/standard-layout guarantees for NCCL broadcast; pack/unpack round-trips are tested.
  4. **Device-side detectors vs heuristics (D2 resolved: detectors/telemetry only in 5A; new reward terms deferred to 5C):**
     - All detectors run in one CUDA kernel launched from `GpuEnvSet::step_core()` after delta/terminal computation, with fixed-address POD buffers (`MechanicDetectorEnvState[num_envs]`, `MechanicDetectorCarState[num_envs*cars_per_env]`, `MechanicEventCounters` with 10 `uint64_t` fields), no host allocations/copies/syncs in the hot path, and CUDA-Graph compatibility. Timers advance by `tick_skip` physics ticks (120 ticks = 1 s) and detection granularity is one agent step.
     - Aggregate counters use order-independent block-reduced `atomicAdd` on `uint64_t` (deterministic counts); `reset()` asynchronously zeroes state + counters, `reset_masked()` zeroes state only for masked envs/cars and leaves aggregate counters intact; host reads happen only via `GpuEnvSet::read_mechanic_counters()` at update/eval boundaries.
     - **Exactness/definitions:** `air_dribble` is exact wrt provided state at agent-step granularity (`>=3` airborne touches, ball `z >= 250`, gap `<= 1.25 s`, reset on ground/low-ball/gap, emit once at streak 3). `flip_reset` is a flag-transition detector that is exact given RocketSim semantics: RocketSim resets `has_jumped`/`has_double_jumped`/`has_flipped` when `>=3` wheel raycasts contact a surface or the ball, and there is no dedicated wheel-ball contact field in `CarStateSoA`; detection requires airborne + touch + ball `z >= 250` + prior used jump/flip flags restored on the current step, with a `0.5 s` cooldown. Limitation: on the contact tick `is_on_ground` may read `1`, so car center `z > 120` also qualifies as airborne; ground/wall landings below `120` are not counted. `double_tap` is a deterministic same-car state machine (aerial touch → backboard contact `|y| >= 4300`, `z > 650` with velocity/reversal or hard `|y| >= 4900` → second aerial touch within `3.0 s`; follow-up goal within `2.0 s` → `double_tap_goals`; `0.5 s` cooldown). `musty_flick` is explicitly heuristic (touch within `220` uu, flipping/`has_flipped`, inverted/tilted geometry `up.z <= 0.35` or `dot(up, ball-car) <= 0.25`, `|Δv_ball| >= 550` uu/s with `Δv.z >= 150` or `dot(Δv, forward) <= -150`, `0.75 s` cooldown). `air_time_pct` and `spin_without_touch_pct` (`|ang_vel| >= 2.5 rad/s`, no touch in last `1.0 s`) are exact agent-step fractions. `mechanical_goals`/`mechanical_goal_pct` (SSLR) count goals whose scoring team emitted any mechanical event in the trailing `5.0 s` window.
  5. **Guard eval — fixed deterministic episodes, composite metric & anchor persistence (D4 & D6 resolved):**
     - Opt-in `--guard-eval` (disabled by default: no isolated env/anchor constructed, no `guard_*` keys, zero runtime cost). Runs on an isolated `GpuEnvSet` (`FuzzedKickoffState`, goal/timeout terminals, default reward, env seed `base_seed ^ 0x5D5D5D5D9E3779B9`) re-seeded before every evaluation with `base_seed ^ 0xABCDEF0123456789` + `reset()`; deterministic argmax inference for current and frozen anchor policies; balanced team assignment by env parity; exactly `guard_episodes` completed episodes with quotas summing to `episodes`.
     - Formulas: `guard_winrate = (wins + 0.5*draws)/episodes`; `sim_minutes = steps * effective_envs * tick_skip * DELTA_TIME / 60`; `guard_*_per_min = events / sim_minutes`; `guard_mechanical_goal_pct = 100 * mechanical_goals / total_goals`; `guard_freestyle_score = weighted_mean(4 rates) + bonus * (mechanical_goal_pct/100)`. **D4:** default equal weights `1.0` for air dribble/flip reset/double tap/musty and mechanical-goal bonus `1.0` (configurable via `GuardEvalConfig`, validated finite/non-negative).
     - Anchor (`shared_head` + `policy`, no grads, eval mode) is saved with checkpoints to `<ckpt>/guard_anchor/POLICY.pt` (+ `SHARED_HEAD.pt`), restored on `load_checkpoint`/`rollback_to_checkpoint` when present, and `TRAIN_STATE.json` persists `guard_updates_since_eval` / `guard_last_eval_update` (old checkpoints default to 0). **D6:** default anchor mode is `initial` (initial/resumed snapshot); `best` refreshes on new best checkpoint, `checkpoint` snapshots from the loaded/rolled-back checkpoint policy.
  6. **Supervisor guard rollback (>15% relative) & LLM prompt:**
     - `tools/supervisor.py` reads the 9 freestyle and `guard_*` metrics and clamps the new mutator/PPO fields (`PARAM_BOUNDS`). On each applied edit it snapshots `pre_edit_guard_winrate`, `pre_edit_guard_freestyle_score`, `pre_edit_guard_metrics` and sets `pending_evaluation=true`. While pending, a valid guard row after the last edit/rollback with a relative drop strictly greater than `--rollback-guard-drop` (default `0.15` = 15%) in either `guard_winrate` or `guard_freestyle_score` triggers rollback (restores `prev_config`, writes `rollback_request.json`, logs `decision_log.md`, clears pending state). Rows with `guard_episodes <= 0`, non-finite values, or missing/non-positive baselines are ignored. Existing `nan_count > 0` and ELO-drop triggers remain active; `--dry-run` never mutates files. The LLM prompt/schema and prohibited/fallback rules live in `docs/SUPERVISOR_PROMPT.md`.
- **Consequences:**
  - **Pros:** Defaults preserve `v1.1.0` checkpoint compatibility and CUDA-Graph zero-copy behavior; freestyle telemetry is deterministic and available on every update; guard eval gives the supervisor a fixed-seed, low-noise rollback signal at zero cost when disabled; 13 mutators share the existing weighted NCCL-safe config path.
  - **Cons:** `flip_reset` remains an observable flag-transition detector without a dedicated wheel-ball event; `musty_flick` is heuristic and may need threshold tuning against real replays; detection granularity is one agent step; new architecture checkpoints are not yet consumable by the `RLBot-CUDA` bridge (see ADR-009). Phase 5A benchmark/regression numbers are recorded separately in `docs/BENCHMARKS.md`.

---

## ADR-009: RLBot-CUDA Bridge Compatibility with Phase 5A Checkpoints (D3)

- **Status:** Accepted (documented limitation; bridge update tracked as a follow-up task; no sibling-repo changes in Phase 5A)
- **Context:**
  - `GigaLearn-CUDA` checkpoints can be exported for the real Rocket League bot through the read-only `RLBot-CUDA/src/rlbot_cuda_bridge` package. Inspection of `checkpoint.py`, `policy.py`, and `export_checkpoint.py` shows:
    - `TrainState` parses `TRAIN_STATE.json` and validates `obs_dim`, `num_actions`, `hidden_dim`, `layers`, `policy_layer_sizes`, `critic_layer_sizes`, `shared_head_layers`, `add_layer_norm`, and `activation` against the fixed allow-list `("relu", "leaky_relu", "sigmoid", "tanh")`. Extra JSON fields written by Phase 5A (e.g. `residual`, `lr_schedule`, guard fields) are ignored.
    - `MLP.from_state_dict` reconstructs the legacy `Sequential` layout (`Linear -> [LayerNorm] -> activation` per hidden layer, module indices incrementing by 3 with LayerNorm or 2 without) and validates every parameter shape/key against it. It supports arbitrary `policy_layer_sizes`/`critic_layer_sizes` lists when `layers`/`hidden_dim` metadata are consistent, but it does not understand `ResidualBlock` modules (whose state-dict keys are `N.linear.weight`, `N.layer_norm.*`, etc.) and `_apply_activation` rejects `silu` and `gelu`.
- **Decision:**
  1. **Defaults remain checkpoint-compatible:** checkpoints trained with the default architecture (`256x256` `Tanh`, `residual=false`, plain `Sequential`, constant linear LR, no guard fields) load and export unchanged through the existing RLBot-CUDA bridge.
  2. **New architecture checkpoints require bridge/exporter work OR default-architecture export:** checkpoints using `SiLU`/`GELU` or `--residual` fail validation in the current bridge (`unsupported activation` or missing/extra parameter keys). Variable-width dims (`policy_layer_sizes`/`critic_layer_sizes` from `--hidden-dims`/`--critic-dims`) are parsed only when `layers`/`hidden_dim` metadata stay consistent with the plain `Sequential` layout, which the bridge supports for the legacy activation set; any new-architecture combination (variable dims with `SiLU`/`GELU`, residual blocks, or future topology changes) requires updating the bridge/exporter with dedicated tests. For bot deployment in Phase 5A, either train/export a default-architecture policy or keep the bot bridge on default checkpoints. Updating `RLBot-CUDA/src/rlbot_cuda_bridge` (add `silu`/`gelu`, parse/forward residual blocks, validate `residual` and variable-dims topology with tests) is tracked as a follow-up task and is explicitly out of scope for Phase 5A (sibling repos untouched).
- **Consequences:**
  - **Pros:** No cross-repository changes or risk to the bot bridge during Phase 5A; existing exported policies continue to work bit-for-bit.
  - **Cons:** Experimental freestyle checkpoints cannot be directly exported to the live bot until the bridge follow-up lands; users must keep a default-architecture export path or wait for the bridge update.

---

## ADR-010: Phase 5B — Inverse-Dynamics Pseudo-Labels & Behavioral Cloning Stage 1 (with Observation Contract)

- **Status:** Accepted & Implemented (contracts frozen in `tools/imit/contracts.py`; Windows local smoke completed — see `docs/BENCHMARKS.md`; L40S Gate 5B-1/5B-2 runs pending server execution)
- **Context:**
  - Rocket League replays decoded by `rrrocket` contain physical states (ball/car rigid bodies, boost, teams, network frames) but **no player control inputs**: `TAGame.Vehicle_TA:ReplicatedSteer`/`ReplicatedThrottle` appear only as object/property names, with no throttle/steer/pitch/yaw/roll/jump/boost/handbrake value stream. There is therefore no direct supervised `(obs → action)` corpus for a Stage 1 BC policy.
  - The Phase 5B goal is a reproducible Stage 1 imitation pipeline runnable on the Linux/L40S server (dataset stays server-side; the local workstation has only a 300-replay smoke sample), feeding a portable policy bundle into the native C++/CUDA/LibTorch trainer and the RLBot-CUDA bridge, while keeping the zero-copy VRAM/CUDA-Graph invariants of the trainer hot path and leaving the 5 oracle repositories read-only.
  - Offline replay filters also lack detector signals (`delta_touches`, `has_flipped`, `has_double_jumped`, `is_on_ground`, `is_demoed`, pad-availability events), and the public replay dataset license is "Unknown".
- **Decision:**
  1. **D0 — Inverse dynamics + gate + explicit fallback:** Train an inverse-dynamics classifier on labeled simulator transitions `(s_t, s_{t+1}, a_t)` (`IDG1`) generated with `GpuEnvSet`, the canonical 90-action parser, and the 13 Phase 5A curriculum mutators (`gigalearn_cuda_id_data`, `TORCH=OFF`). Pseudo-label replay transitions (`PSL1`) with that model. Freeze a **provisional W0 gate**: held-out top-1 `>= 0.65` global **and** `>= 0.60` on the aerial subset, **or** top-3 `>= 0.85`; `id_ckpt/metrics.json` (`global_top1`/`val.top1`, `aerial_top1`, `global_top3`/`val.top3`, `gate_passed`, `gate_aerial_passed`; the convenience `gate_passed` bool is global top-1 or top-3 and the full W0 formula additionally requires `gate_aerial_passed` when passing via top-1 without top-3). If the gate fails, do not train BC on unreliable labels: fall back to **state-only replay pretraining** with curated high-aerial `GLR1` through `ReplayStateSetter` + direct RL, documented honestly.
  2. **D1 — 1v1 first:** Stage 1 targets 1v1 (`C=2`, `obs_dim = 51 + 19*C = 89`, the smallest observation and largest replay subset). Formats and tooling support `2v2` (`127`) and `3v3` (`165`), but each run has a fixed `obs_dim`; multi-mode padded/attention policies are deferred.
  3. **D2 — Python/PyTorch offline stack + portable `.npz`:** Dataset tooling, inverse-dynamics training, pseudo-labeling, BC, and offline evaluation live in `tools/imit/` in an isolated Python/PyTorch venv on the L40S (`numpy`/`pytest`/`rrrocket` in the same venv; PyTorch wheel installed only explicitly via setup flags). The BC policy is exported as an **uncompressed** `.npz` bundle (`policy.*`, optional `shared_head.*`, UTF-8 JSON `metadata` with format `"gigalearn-cuda-policy-npz"` v1) and loaded by C++ (`--init-policy-weights`). Python torch/CUDA ABIs are never linked into the C++ LibTorch (`2.16.0+cu134`) build; if no compatible wheel exists, fall back to a C++/LibTorch training path.
  4. **D3 — Frozen observation contract:** `obs_replay.py` replicates `DefaultObs` (`51 + 19*C`, team mirroring, 34 boost pads, 8-float previous action, self/allies/opponents blocks) from replay states. Replay-missing fields use deterministic defaults: boost pads all zeros (inactive); `prev_action` zeros at episode start or when no valid previous pseudo-label exists, otherwise teacher-forced `ACTION_TABLE[top1_prev]`; `is_on_ground` derived as `car_z <= 35`; `air_time_since_jump` derived from consecutive airborne 15 Hz steps capped at `2.0 s` (`obs_replay.AIR_TIME_CAP_S`, well above the `1.25 s` double-jump window); `has_flipped`/`has_double_jumped`/`is_demoed` false; `has_flip_or_jump = is_on_ground or (not has_flipped and not has_double_jumped and air_time_since_jump < 1.25)`. The replay→simulator gap is measured with `--eval-only` guard/freestyle evaluation.
  5. **D4 — Phased L40S onboarding:** Dry-run 2k–5k 1v1 replays first (Gate 5B-1), then scale to the full 1v1 subset (~48.5k replays, ~37.5 GB raw; Gate 5B-2); 2v2/3v3 optional later. Dataset downloads happen only on the server.
  6. **D5 — Oversampling in manifest/sampler:** Materialize per-state weights into `RLD1.sample_weight_base` from frozen categories/`DEFAULT_OVERSAMPLE` (1.5x–2.5x, aerial/dense 2.5x; `--oversample-aerial` overrides) and use a deterministic weighted sampler in BC; no duplicated bytes on disk by default.
  7. **D6 — RLBot-CUDA bridge updated:** W4.4 updates `RLBot-CUDA/src/rlbot_cuda_bridge` to support `silu`/`gelu`, `ResidualBlock` keys, variable layer widths, and the portable `.npz` bundle (preserving legacy checkpoints; local `bot.toml`/`rlbot.toml` edits isolated before committing).
  8. **D7 — Thresholds frozen in contracts:** `tools/imit/contracts.py` is the single source of truth for the container format, action table, `THRESHOLDS` (mirroring `mechanic_detector.cuh` geometric constants), `CATEGORY_NAMES`/bit layout, `DEFAULT_OVERSAMPLE`, and `OBS_HEADER_DIM`/`PLAYER_OBS_DIM`. Offline masks are documented geometric/time-window approximations (no flags/events in replays), never presented as detector-exact.
  9. **Frozen formats `RLD1` / `IDG1` / `PSL1`:** All use the shared container envelope `magic("<4s") | version(u32) | header_len(u32) | JSON header | 16-byte alignment | little-endian payload`. `RLD1` stores 15 Hz resampled states (`F = 9 + 14*C`), `time_s`, `phase`, `category_mask`, `sample_weight_base`, `episode_offsets`, `replay_hash`; `IDG1` stores per env-step **per-agent** rows (`states`, `next_states`, `actions` 0..89, `mutator_id`, `agent_idx`); `PSL1` stores parallel per-`(state, agent)` rows `row = state*C + agent` with `probs` float16 `[M*C, 90]`, `top1`, `confidence`, `entropy`, `valid`.
  10. **W4 trainer integration:** Add `--init-policy-weights <npz>` which validates metadata (`obs_dim`, `num_actions`, `policy_layer_sizes`, `activation`, `layer_norm`, `residual`, `shared_head`) against the active topology before loading; `--resume` combined with `--init-policy-weights` is rejected (resume precedence only when init-weights is absent). Add `--eval-only` (requires `--guard-eval`, deterministic guard evaluation with no PPO updates) and `--eval-report <path>` JSON output. Stage 2 handoff uses `configs/stage2_{1v1,2v2}.json` (setup-heavy 60/40 curriculum mix; shipped templates allocate 0.60 setups / 0.40 normal across the 13 mutators and set `policy_lr: 1e-5`, `critic_lr: 3e-4`), `--freeze-policy-updates`, `--policy-lr 1e-5 --critic-lr 3e-4`, `--guard-eval`, and the existing supervisor.
- **Consequences:**
  - **Pros:** Unblocks Stage 1 imitation without fabricated replay inputs; formats and observation defaults are deterministic, testable, and shared across C++/Python/RLBot; gate + fallback prevents wasting compute on noisy pseudo-labels; portable `.npz` keeps trainer/bot integration simple; zero-copy/CUDA-Graph hot-path invariants and all oracle repos remain untouched.
  - **Cons:** ID gate may fail or produce noisy labels in ambiguous aerial/collision transitions (fallback is state-only replay RL, less direct); the replay observation contract omits boost pads and jump/flip/demo flags, creating a BC→simulator gap that Stage 2 must close; offline category filters are geometric approximations; `PSL1` full-probability shards are comparatively large; the dataset license is "Unknown", limiting redistribution until clarified.
