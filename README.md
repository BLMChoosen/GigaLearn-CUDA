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

> **Current Status — `v1.1.0` + Phase 5A (Freestyle Architecture, Device Detectors, Guard Eval & Supervisor) + Phase 5B Stage 1 Imitation + Phase 5C Stages 2/3 addenda below:**
> `GigaLearn-CUDA v1.0.0` completed the full pure-GPU RL stack on a caller-owned `cudaStreamNonBlocking` stream (`CUDA 13.4`, `sm_120`, LibTorch `2.16.0+cu134`): monolithic 1-step CUDA Graph rollout capture (`--cuda-graph`), Tensor Core mixed precision (`--amp fp16|bf16`), GPU `PolicyVersionManager` self-play & ELO tracking (`--self-play --elo`), native C++ `RocketSimVis` UDP streaming (`--render-env`, zero `pybind11`), and GitHub Actions CI (`.github/workflows/ci.yml`). **`v1.1.0`** adds the SSL harness: GPU aerial curriculum mutators (`shot_striker`, `save_defense`, `aerial`, `air_dribble`, `double_tap`, `wall_play`, `weighted`), `ReplayStateSetter` (`GLR1` flat binary + `tools/prepare_replays.py`), extra fused rewards (`air_touch`, `air_dribble`, `ball_speed`, `boost_pickup`, `save_boost`, `demo`, `zero_sum`, `team_spirit`), configurable sized/LayerNorm networks, dynamic `config.json` with strict C++ clamp/hot-reload, rich reward-invariant `metrics.jsonl`, `tools/supervisor.py` (cooldown + auto-rollback, dry-run/rule/LLM), Linux presets + POSIX sockets + `device_id` + optional NCCL multi-GPU (`--rank/--local-rank/--world-size`). **Phase 5A** (on top of `v1.1.0`) adds SiLU/GELU activations, explicit policy/critic widths (`--hidden-dims`/`--critic-dims`), width-preserving residual blocks (`--residual`), PPO LR schedules (`--lr-schedule constant|linear|cosine`, `--lr-final`), separate policy/critic/shared-head LRs and `--freeze-policy-updates`, 3 new mechanical curriculum setters (13 mutators total), always-on device-side freestyle detectors + 9 `metrics.jsonl` keys, opt-in deterministic 100-episode guard evaluation (`--guard-eval`) with `guard_*` metrics, and supervisor guard rollback (`--rollback-guard-drop`, default >15% relative drop). Defaults stay checkpoint-compatible (`256x256` Tanh, `residual=false`, constant LR). On NVIDIA GeForce RTX 5060 (`sm_120`):
> - **Rollout Throughput (`gigalearn_cuda_bench`, `N=4096`, `tick_skip=8`, `--cuda-graph`):** **`5,569,308` env/s** (`11.14M` agent/s, `44.55M` ticks/s) in `1v1` (**`3.53x`** vs `RLGym-CUDA` eager, **`1.10x`** vs `RLGym-CUDA` 3-segment graph) and **`2,572,706` env/s** (`10.29M` agent/s) in `2v2` (**`1.72x`** vs `RLGym-CUDA` eager, **`1.02x`** vs `RLGym-CUDA` 3-segment graph).
> - **Pure-GPU PPO (`gigalearn_cuda_train`):** **`609,354` overall agent/s** (`34.416 s`, `26,126` goals, **`2,055,380` `sps_env`**) in `1v0` (`20.97M` steps) with `--cuda-graph --amp bf16` (**~3.21x** faster than `RLGym-CUDA`'s `~180k–190k` agent/s in `123 s`), and **`628,548` overall agent/s** (`13.346 s`, `737,701` peak `sps_train`) in `1v1` (`8.39M` steps) with `--cuda-graph` (**~3.31x** vs `RLGym-CUDA`), with flat VRAM (`55.2 MiB` / `63.8 MiB`) and `0 NaN/Inf`.
> - **Linux/multi-GPU note:** Linux presets (default `sm_89`; override `CMAKE_CUDA_ARCHITECTURES` for other GPU architectures) and NCCL paths are compile-verified in hosted Linux CI; run `ctest` on the target machine before long runs. See [docs/DEPLOY_LINUX_MULTIGPU.md](docs/DEPLOY_LINUX_MULTIGPU.md).

> **Phase 5B Addendum — Stage 1 Imitation (offline replay dataset + inverse-dynamics pseudo-labels + Behavioral Cloning):** replays decoded by `rrrocket` contain physical states but **no player control inputs** (`ReplicatedSteer`/`ReplicatedThrottle` exist only as object names), so Phase 5B adds an offline Linux/L40S pipeline that labels simulator transitions (`IDG1`), trains an inverse-dynamics model, pseudo-labels replays (`RLD1` → `PSL1`), and trains a BC policy exported as a portable `.npz`. The C++ trainer gains `--init-policy-weights`, `--eval-only`, and `--eval-report`; Stage 2 configs (`configs/stage2_1v1.json`, `configs/stage2_2v2.json`) provide a 60% setup / 40% normal curriculum handoff, and the RLBot-CUDA bridge reads/exports the Phase 5A architecture (SiLU/GELU, residual blocks, variable widths, portable `.npz`). See [docs/PHASE5B_IMITATION.md](docs/PHASE5B_IMITATION.md), [docs/PHASE5B_RUNBOOK.md](docs/PHASE5B_RUNBOOK.md), and [ADR-010](docs/DECISIONS.md#adr-010-phase-5b--inverse-dynamics-pseudo-labels--behavioral-cloning-stage-1-with-observation-contract); local Windows smoke numbers are recorded in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#phase-5b---imitation-pipeline-measurements); L40S Gate 5B-1/5B-2 runs remain pending server execution ([docs/PHASE5B_RUNBOOK.md](docs/PHASE5B_RUNBOOK.md)).

> **Phase 5C Addendum — Stages 2 & 3 (Freestyle RL rewards + telemetry + external opponent pool self-play):** Stage 2 adds six positive mechanical reward terms (`flip_reset`, `double_tap`, `double_tap_goal`, `musty_flick`, `mechanical_goal`, `air_time`) plus the subtracted anti-reward-hacking penalty `penalty_weights.spin_without_touch`, per-term `reward_*`/`penalty_*` telemetry, and explore/balanced config templates. Stage 3 adds residual style weights, external opponent pools (`pool.json` with `.pt` checkpoint dirs and BC `.npz` bundles, sampling `uniform|elo|latest|weighted`, persisted `POOL_STATE.json` ELO, `pool_*` metrics), `tools/checkpoint_pool.py`, and supervisor reward-hack guards (`--reward-hack-guard`). Per-mode policies/pools stay separate (`1v1`/`2v2`/`3v3`) pending W4/Phase 5D. See [docs/PHASE5C_STAGE2_3.md](docs/PHASE5C_STAGE2_3.md), [docs/PHASE5C_RUNBOOK.md](docs/PHASE5C_RUNBOOK.md), [docs/PHASE5C_CONTRACTS.md](docs/PHASE5C_CONTRACTS.md), and [ADR-011](docs/DECISIONS.md) (Phase 5C). Local RTX 5060 Gate 5C-1 smoke/benchmark measurements are recorded in [docs/BENCHMARKS.md](docs/BENCHMARKS.md); real Ada 4000/L40S runs (Gates 5C-2/5C-3) remain pending server execution and W4 (single padded multi-mode policy) is deferred to Phase 5D.

---

## Ecosystem Overview

| Pillar | Repository | Stack & Role | Verified Baseline |
| :--- | :--- | :--- | :--- |
| **1. Physics Engine** | [`RocketSim`](../RocketSim) (`rocketsim-cuda` `v0.1.10`) | C++20 + CUDA SoA physics (`SimContext`, Soccar 1v0–3v3, 4-wheel suspension, boost pads, `GameEventTracker`, goal-mouth SDF fix in `0.1.10`) | Multi-arena GPU stepping + zero-copy device pointers |
| **2. Python RL Layer** | [`RLGym-CUDA`](../RLGym-CUDA) (`rlgym-cuda` `v0.2.0`) | Python `3.14` + PyTorch `2.11.0+cu128` zero-copy DLPack wrapper matching `RLGym v2` | Up to **`5.08M` env/s** (`1v1`, 3-segment CUDA Graphs) and **`~180k–190k` agent/s** end-to-end PPO (`1v0`, RTX 5060) |
| **3. Native C++ Trainer** | **`GigaLearn-CUDA`** (`v1.1.0` + Phase 5A/5B/5C) | Native C++20 + CUDA `13.4` + LibTorch `2.16.0+cu134` zero-copy PPO engine directly consuming `SimContext` SoA pointers without Python | **`5.57M` env/s** (`1v1`, `11.14M` agent/s) monolithic CUDA Graph rollout; **`609k` overall agent/s** (`1v0`, `26,126` goals in `34.4 s`) & **`629k` overall agent/s** (`1v1`) PPO on RTX 5060 (`sm_120`); CTest `6/6` (`TORCH=OFF`) & `11/11` (`TORCH=ON`) passing; `pytest tests/python` `99 passed` |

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

Phase 4 baseline: CTest `4/4` (`TORCH=OFF`, adds `gigalearn_cuda_phase4`) and `6/6` (`TORCH=ON`, adds `gigalearn_cuda_phase4_torch`); `pytest tests/python` `13/13` (includes rrrocket real-replay extraction). Phase 5A closed at `5/5`, `8/8`, and `20/20`; current Phase 5C totals are `6/6`, `11/11`, and `99 passed` (see the CTest summary below).

---

## Phase 5A (`v1.1.0` + Phase 5A) - Freestyle Architecture, Device Detectors, Guard Eval & Supervisor

- **Network architecture (`--activation`, `--hidden-dims`/`--critic-dims`, `--residual`, `--layer-norm`):**
  - Activations `relu|leaky_relu|tanh|sigmoid|silu|gelu` (default `tanh`). Explicit hidden widths via `--hidden-dims 1024,1024,512,512` (policy) and `--critic-dims ...` (default = policy dims); legacy `--hidden-dim`/`--layers` remain (`256x256` default).
  - `--residual` wraps hidden layers after the first whose input width equals their output width as `y = x + Act(LayerNorm?(Linear(x)))`; the first layer and width-changing layers stay `Linear -> [LayerNorm] -> Act`. With `--residual` off, the legacy `Sequential` layout is unchanged, so existing checkpoints load with identical parity.
  - Topology (`policy_layer_sizes`, `critic_layer_sizes`, `activation`, `add_layer_norm`, `residual`, `has_shared_head`, `shared_head_layers`) is saved in `TRAIN_STATE.json` and validated on resume/rollback.
- **PPO schedules, separate LRs & policy freeze:** `--lr-schedule constant|linear|cosine` (default `constant`), `--lr-final <lr>` (default = base LR), `--policy-lr`, `--critic-lr`, `--shared-head-lr`, and `--freeze-policy-updates N` (first `N` updates step only the critic; policy/shared-head weights stay frozen for BC→RL warmup). Schedule progress is `global_steps_before_update / total_steps`; per-model effective LR = base LR × schedule factor; `lr_policy` / `lr_critic` are emitted in `metrics.jsonl`. `lr_schedule`, `lr_final`, per-model base LRs, `freeze_policy_updates` and `policy_frozen_remaining` persist in `TRAIN_STATE.json`; `ppo.policy_lr`/`ppo.critic_lr`/`ppo.shared_head_lr` hot-reload from `config.json` while schedule and freeze are structural (old checkpoints default to `constant`, `residual=false`, `policy_frozen_remaining=freeze_policy_updates`).
- **13 GPU curriculum state setters:** existing 10 (`KickoffState`, `FuzzedKickoffState`, `RandomState`, `ShotStrikerState`, `SaveDefenseState`, `AerialState`, `AirDribbleSetupState`, `DoubleTapSetupState`, `WallPlayState`, `ReplayState`) plus `WallAirDribbleState` (`wall_air_dribble`), `BackboardDoubleTapState` (`backboard_double_tap`) and `HoodFlickMustyState` (`hood_flick_musty`). `kNumMutators=13`; weights clamp to `[0, 100]` (all-zero falls back to `kickoff=1`) and are sampled on-device with Philox under `--state-setter weighted`; `PackedDynamicConfig::mutator_weights[13]` stays trivially copyable/standard layout for NCCL. Legacy weight indices `0..9` are unchanged; weight indices `10..12` map to enum values `11..13` (enum `10` is `WeightedCurriculum`). Geometry ranges (device RNG, team/side mirrored):

| Setter (weight key, enum) | Setup geometry / ranges |
| :--- | :--- |
| `WallAirDribbleState` (`wall_air_dribble`, `11`) | Attacker on the side wall: `z ∈ [240, 650]`, `y ∈ [-2500, 2500]`, 17 uu off `\|x\| = 4096`; ball `185–250` uu ahead/above off the wall with tangent speed `450–900` and wall-away `150–450` uu/s; car along-wall `450–1100` / away `0–150` uu/s, boost `70–100`. |
| `BackboardDoubleTapState` (`backboard_double_tap`, `12`) | Ball `x ∈ [-650, 650]`, `\|y\| ∈ [4200, 4700]`, `z ∈ [760, 1350]`, timed to reach the backboard (`\|y\| = 5028.75`) in `0.62–1.15 s` at `z_hit ∈ [800, 1300]`; attacker airborne `550–1000` uu toward midfield of the ball, `z ∈ [320, 740]`, boost `60–100`, chase y-speed capped at `30–60%` of the ball's. |
| `HoodFlickMustyState` (`hood_flick_musty`, `13`) | Attacker `x ∈ [-3000, 3000]`, `y = dir_y · [400, 3300]`, speed `600–1300` uu/s toward the opponent goal, left/right yaw bias, 25% slightly airborne (`z 22–55`) else grounded; ball over the hood at local `(fwd 35–60, right 5–22, up 133.5–142)` (center distance ~`137–156` uu, no initial hitbox overlap), boost `55–100`. |

- **Device-side freestyle detectors (`mechanic_detector.cuh/.cu`):** always-on inside `GpuEnvSet::step_core()` with fixed-address POD state and 10 `uint64_t` counters allocated once (no host copies/syncs in the hot path; block-reduced order-independent atomics; CUDA-Graph safe; `reset_masked()` clears only masked env/car state; host reads via `GpuEnvSet::read_mechanic_counters()` only at update/eval boundaries). Detection granularity is one agent step (`tick_skip` physics ticks; 120 ticks = 1 s):
  - `air_dribble_events` — exact wrt provided state at agent-step granularity: `≥3` consecutive qualifying touches (`delta_touches > 0` by an airborne car, ball `z ≥ 250`, gaps `≤ 1.25 s` / 150 ticks); streak resets on ground, ball `z < 250`, or gap timeout; emits once at streak 3.
  - `flip_reset_events` — flag-transition detector, exact given RocketSim semantics (`CarStateSoA` has no dedicated wheel-ball contact field; RocketSim resets jump/flip flags when `≥3` wheel raycasts contact a surface or the ball): airborne car + touch + ball `z ≥ 250` + prior used jump/flip flags restored on the current step; `0.5 s` / 60-tick cooldown. Limitation: on the contact tick `is_on_ground` may read `1`, so car center `z > 120` also qualifies as airborne; ground/wall landings below `120` are not counted.
  - `double_tap_events` / `double_tap_goals` — deterministic same-car state machine: aerial touch → backboard contact (`|y| ≥ 4300`, `z > 650` with velocity toward/reversal or hard `|y| ≥ 4900`) → second aerial touch within `3.0 s`; `2.0 s` follow-up goal window (goal by the same team) and `0.5 s` cooldown.
  - `musty_flick_events` — documented heuristic: touch within `220` uu, flipping/`has_flipped`, inverted/tilted geometry (`up.z ≤ 0.35` or `dot(up, ball-car) ≤ 0.25`), ball `|Δv| ≥ 550` uu/s with `Δv.z ≥ 150` or `dot(Δv, forward) ≤ -150`, `0.75 s` / 90-tick cooldown.
  - `air_time_pct` = `100 × airborne agent-steps / total_agent_steps`; `spin_without_touch_pct` = `100 × airborne spinning agent-steps (|ang_vel| ≥ 2.5 rad/s, no touch in last 1.0 s) / total_agent_steps` (anti-reward-hacking; never-touched cars count immediately).
  - `mechanical_goals` / `mechanical_goal_pct` (SSLR) — goals (rising edge of `arena.is_goal`) whose scoring team emitted any mechanical event in the trailing `5.0 s` / 600-tick window; `pct = 100 × mechanical_goals / total_goals`. No new reward terms in 5A (detectors/telemetry only; reward integration deferred to Phase 5C).
- **`metrics.jsonl` keys:** the existing reward-invariant keys remain (`lr_policy` and `lr_critic` are added to that set), plus 9 freestyle keys emitted on every row: `air_dribble_events`, `flip_reset_events`, `double_tap_events`, `double_tap_goals`, `musty_flick_events`, `mechanical_goals`, `mechanical_goal_pct`, `air_time_pct`, `spin_without_touch_pct`. When guard eval runs on an update, `guard_*` keys are appended on that row only: `guard_winrate`, `guard_air_dribble_per_min`, `guard_flip_reset_per_min`, `guard_double_tap_per_min`, `guard_musty_per_min`, `guard_mechanical_goal_pct`, `guard_freestyle_score`, `guard_episodes`. Full schema: [docs/CONFIG_SCHEMA.md](docs/CONFIG_SCHEMA.md).
- **Deterministic guard eval (`--guard-eval`, opt-in, zero cost when off):** disabled by default (no isolated env/anchor is constructed and no `guard_*` keys are written). Flags: `--guard-interval 50`, `--guard-episodes 100`, `--guard-envs 64` (effective `min(envs, episodes)`), `--guard-step-timeout 20.0`, `--guard-anchor initial|best|checkpoint` (default `initial`). Uses an isolated `GpuEnvSet` (`FuzzedKickoffState`, goal/timeout terminals, default reward, env seed `base_seed ^ 0x5D5D5D5D9E3779B9`) re-seeded before every evaluation with `base_seed ^ 0xABCDEF0123456789` + `reset()`; deterministic argmax inference for current and frozen anchor policies; balanced team assignment by env parity; exactly `guard_episodes` completed episodes. Formulas: `guard_winrate = (wins + 0.5×draws)/episodes`; `sim_minutes = steps × effective_envs × tick_skip × DELTA_TIME / 60`; `guard_*_per_min = events / sim_minutes`; `guard_mechanical_goal_pct = 100 × mechanical_goals / total_goals`; `guard_freestyle_score = weighted_mean(4 rates) + bonus × (guard_mechanical_goal_pct/100)` with defaults all weights `1.0` and bonus `1.0`. The frozen anchor (`shared_head` + `policy`, no grads, eval mode) persists at `<ckpt>/guard_anchor/POLICY.pt` (+ `SHARED_HEAD.pt`); `guard_updates_since_eval` and `guard_last_eval_update` persist in `TRAIN_STATE.json` (old checkpoints default to `0`).
- **Supervisor guard rollback & LLM prompt:** `tools/supervisor.py` reads freestyle and `guard_*` metrics, clamps the 3 new mutator weights and `ppo.policy_lr/critic_lr/shared_head_lr`, and snapshots `pre_edit_guard_winrate` / `pre_edit_guard_freestyle_score` / `pre_edit_guard_metrics` on each edit (`pending_evaluation=true`). A valid guard row after the edit with a relative drop strictly greater than `--rollback-guard-drop` (default `0.15` = 15%) in either `guard_winrate` or `guard_freestyle_score` triggers auto-rollback (restores previous config, writes `rollback_request.json`, logs `decision_log.md`); missing/invalid/`guard_episodes <= 0` rows are ignored. `nan_count > 0` and ELO-drop triggers remain active; `--dry-run` never mutates files. LLM mode prompt/schema: [docs/SUPERVISOR_PROMPT.md](docs/SUPERVISOR_PROMPT.md).

```powershell
# Prepare a writable config for the Phase 5A smoke run
New-Item -ItemType Directory -Force build\runs\phase5a_smoke | Out-Null
Copy-Item docs\example_config.json build\runs\phase5a_smoke\config.json -Force

# 2v2 Phase 5A smoke: variable dims, SiLU + residual + LayerNorm, cosine LR, separate LRs, 1-update policy freeze,
# CUDA Graph + BF16, weighted 13-mutator curriculum, 4-episode guard eval
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe `
  --mode 2v2 --num-envs 128 --rollout-steps 16 --total-steps 524288 --minibatch-size 4096 --epochs 1 `
  --hidden-dims 1024,1024,512,512 --activation silu --residual --layer-norm `
  --lr-schedule cosine --lr-final 5e-5 --policy-lr 1e-4 --critic-lr 3e-4 --freeze-policy-updates 1 `
  --cuda-graph --amp bf16 --state-setter weighted --config build\runs\phase5a_smoke\config.json `
  --metrics-file build\runs\phase5a_smoke\metrics.jsonl --guard-eval --guard-interval 1 --guard-episodes 4 --guard-envs 16

# Guard anchor modes: --guard-anchor initial (default), checkpoint (snapshot from loaded/rolled-back
# checkpoint policy), or best (refresh anchor when a new best checkpoint is saved); e.g. add:
#   --guard-anchor checkpoint

# Supervisor with guard rollback threshold (relative drop > 0.15 in guard_winrate or guard_freestyle_score)
python tools\supervisor.py --mode rule --rollback-guard-drop 0.15 `
  --metrics build\runs\phase5a_smoke\metrics.jsonl --config build\runs\phase5a_smoke\config.json `
  --save-dir build\runs\phase5a_smoke
```

---

## Phase 5B (Stage 1 Imitation) — Replay Dataset, Inverse-Dynamics Pseudo-Labels & BC

Replays decoded by `rrrocket` contain physics states but **no player control inputs**
(`TAGame.Vehicle_TA:ReplicatedSteer`/`ReplicatedThrottle` appear only as object/property names), so
direct supervised `(obs → action)` learning from replays is impossible. Phase 5B solves this with
**inverse-dynamics pseudo-labeling trained on simulator transitions + Behavioral Cloning**, with a
quality gate and a documented state-only fallback. All dataset work runs on the Linux/L40S server;
the local workstation uses only the 300 existing replays for smoke tests.

- **Frozen formats (`tools/imit/contracts.py`, source of truth):** shared container 16-byte-aligned
  envelope `<4sII` + JSON header + little-endian payload for `RLD1` (15 Hz states `9+14*C` floats,
  phases, category bitmask, oversample weights, episodes, replay hashes), `IDG1` (per env-step agent
  transitions `states`/`next_states`/`actions[0..89]`/`mutator_id`/`agent_idx`), `PSL1` (per
  `(state, agent)` row: float16 `probs[.,90]`, `top1`, `confidence`, `entropy`, `valid`), plus an
  uncompressed `.npz` policy bundle (`policy.*`, optional `shared_head.*`, JSON `metadata` v1).
  Category definitions/thresholds mirror `mechanic_detector.cuh` where geometric constants exist;
  oversampling defaults are 1.5x–2.5x (aerial/dense 2.5x). Full contract:
  [docs/PHASE5B_IMITATION.md](docs/PHASE5B_IMITATION.md).
- **Offline pipeline (W1–W3):** `tools/download_replays.py` (Kaggle public API, server-side,
  resume, license "Unknown"), `tools/replay_dataset.py` (+ curated `GLR1` export),
  `gigalearn_cuda_id_data` (`TORCH=OFF` C++/CUDA `IDG1` generator using `GpuEnvSet` + 13 mutators),
  `tools/imit/train_id.py`, `tools/imit/label_replays.py`, `tools/imit/obs_replay.py` (Python
  `DefaultObs` port, `51+19*C`), `tools/imit/train_bc.py`, `tools/imit/evaluate_bc.py`.
- **ID gate (provisional W0):** held-out top-1 `>= 0.65` global and `>= 0.60` aerial, or top-3
  `>= 0.85`; recorded in `id_ckpt/metrics.json` as `global_top1`/`val.top1`, `aerial_top1`,
  `global_top3`/`val.top3`, `gate_passed` (convenience bool: global top-1 or top-3) and
  `gate_aerial_passed` (aerial top-1 threshold). Gate 5B-1 requires the full formula (top-3 OR
  global top-1 + aerial top-1).
  If it fails, the fallback is state-only replay pretraining with filtered `GLR1` +
  `ReplayStateSetter` and direct RL (documented in the runbook).
- **Observation contract (D3):** replay-missing fields default deterministically — boost pads all
  zeros/inactive; `prev_action` zeros at episode start else teacher-forced previous pseudo-label
  top-1 action row; `is_on_ground = car_z <= 35`; `air_time_since_jump` accumulated consecutive
  airborne time capped at `2.0 s`; `has_flipped`/`has_double_jumped`/`is_demoed` false;
  `has_flip_or_jump = is_on_ground or (not flipped and not double_jumped and air_time < 1.25)`.
  The replay→simulator gap is measured via `--eval-only`.
- **Native integration (W4):** `--init-policy-weights <bc_ckpt/policy.npz>` (topology/metadata
  validated against the active model; mutually exclusive with `--resume`), `--eval-only` (requires
  `--guard-eval`; no PPO updates, deterministic guard eval) and `--eval-report <json>` (requires
  `--eval-only`). Schema: [docs/CONFIG_SCHEMA.md](docs/CONFIG_SCHEMA.md).
- **Stage 2 handoff (W4):** `configs/stage2_1v1.json` / `configs/stage2_2v2.json` provide a
  setup-heavy mixed curriculum allocating **0.60 setups / 0.40 normal** across the 13 mutators
  (`aerial`, `air_dribble`, `double_tap`, `wall_play`, `wall_air_dribble`, `backboard_double_tap`,
  `hood_flick_musty` = 0.60; `kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`, `save_defense`,
  `replay` = 0.40) with `policy_lr: 1e-5`, `critic_lr: 3e-4`.
  Run with `--config <run copy>`, `--freeze-policy-updates N`, `--policy-lr 1e-5 --critic-lr 3e-4`,
  `--guard-eval`, and `tools/supervisor.py`.
- **RLBot-CUDA bridge:** updated to read/export Phase 5A/5B architecture policies (`silu`/`gelu`,
  residual blocks, variable layer widths, portable `.npz`) while keeping legacy checkpoints
  compatible; see ADR-010.
- **L40S deploy, setup & CI:** `tools/setup_linux_server.sh --with-imitation` verifies the Python
  venv (`numpy`, `pytest`, `rrrocket`), prints versions, checks disk/RAM, and installs a PyTorch
  wheel only when explicitly requested (`--torch-wheel <spec>`, `--torch-index-url <url>`, or
  `IMIT_TORCH_SPEC`). CI adds a CPU `python-tests` job (`pytest tests/python`). Step-by-step L40S
  commands + Gate 5B-1/5B-2 checklists: [docs/PHASE5B_RUNBOOK.md](docs/PHASE5B_RUNBOOK.md).
- **Dataset license:** "Unknown" — confirm intended use before redistributing replays or derived
  artifacts/checkpoints.

```bash
# Linux/L40S dry-run (2k 1v1 replays; see the runbook for full commands and gates)
./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation
source ~/.venvs/gigalearn/bin/activate
python tools/imit/train_id.py --data data/idg1_1v1 --out id_ckpt --epochs 5 --amp bf16
python tools/imit/label_replays.py --dataset data/rld1_1v1_2k --id-checkpoint id_ckpt --out data/psl_1v1_2k
python tools/imit/train_bc.py --config configs/stage1_bc_1v1.json --dataset data/rld1_1v1_2k \
  --pseudo data/psl_1v1_2k --out bc_ckpt --amp bf16
gigalearn_cuda_train --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 4096 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --eval-only --guard-eval --guard-episodes 16 --init-policy-weights bc_ckpt/policy.npz \
  --eval-report runs/eval_bc.json
```

> **Status note:** Phase 5B W1-W5 are implemented and verified locally (Windows); at Phase 5B
> close `ctest` was `5/5` (`TORCH=OFF`) and `9/9` (`TORCH=ON`, incl. `gigalearn_cuda_phase5b_torch`),
> `pytest tests/python` `70 passed`, RLBot-CUDA bridge `57 passed / 1 skipped` (current Phase 5C
> totals: `6/6`, `11/11`, `99 passed`; see the CTest summary below). The end-to-end local smoke on the existing
> 300-replay sample (no dataset download; CPU PyTorch) recorded real throughput/ID/PSL1/BC/`--eval-only`
> numbers in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#phase-5b---imitation-pipeline-measurements); the
> tiny CPU ID spike did not pass the provisional gate (`gate_passed=false`), so the L40S Gate 5B-1/5B-2
> runs (and state-only fallback decision) remain pending server execution via
> [docs/PHASE5B_RUNBOOK.md](docs/PHASE5B_RUNBOOK.md).

---

## Phase 5C (Stages 2 & 3) — Freestyle RL Rewards, Telemetry & External Opponent Pool Self-Play

Phase 5C completes **Stage 2** (freestyle RL with mechanical rewards + anti-reward-hacking penalty)
and **Stage 3** (residual style + self-play against an external pool of historical/BC policies),
keeping the zero-copy VRAM/CUDA-Graph invariants and per-mode policy/pool isolation. Frozen
contracts live in [`docs/PHASE5C_CONTRACTS.md`](docs/PHASE5C_CONTRACTS.md); architecture and style
profile in [`docs/PHASE5C_STAGE2_3.md`](docs/PHASE5C_STAGE2_3.md); step-by-step Ada 4000 / RTX 5060
smoke + L40S commands in [`docs/PHASE5C_RUNBOOK.md`](docs/PHASE5C_RUNBOOK.md); decision record in
[`docs/DECISIONS.md`](docs/DECISIONS.md) (ADR-011).

- **Stage 2 — Freestyle RL rewards & telemetry (W1):**
  - Six positive mechanical reward terms in `reward_weights` (default `0.0`, clamped `[0, 100]`,
    hot-reloadable): `flip_reset`, `double_tap`, `double_tap_goal`, `musty_flick`,
    `mechanical_goal`, `air_time` (per-step gate: airborne, ball `z >= 250`, car–ball distance
    `<= 450`).
  - New `penalty_weights.spin_without_touch` section (default `0.0`, clamped `[0, 100]`):
    airborne spinning without a recent touch, **subtracted** from reward.
  - `mechanic_detector` remains the single source of truth: it emits per-car, per-step
    `MechanicStepEvents`; `step_core()` runs the detector **before** the reward kernel, which adds
    the new terms via the same `accumulate_reward_term()` helper with full
    `zero_sum`/`team_spirit`/`opponent_scale` support and `PackedDynamicConfig`/NCCL round-trip.
  - Device-side per-term telemetry (no host sync; CUDA-Graph safe): the reward kernel accumulates
    rollout sums of raw weighted term magnitudes in `RewardTermTelemetry.sum_*`; at the update
    boundary the learner divides each sum by `MechanicEventCounters.total_agent_steps` and appends
    the mean raw weighted term magnitude per agent-step before zero-sum redistribution to every
    `metrics.jsonl` row (penalty reported as positive magnitude though subtracted from reward;
    zero-sum/team-spirit redistribution does not change these raw values; `0.0` when inactive):
    `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`, `reward_musty_flick`,
    `reward_mechanical_goal`, `reward_air_time`, `penalty_spin_without_touch`.
- **Stage 3 — External opponent pool, self-play sampling & pool ELO (W2):**
  - `pool.json` manifest (version 1, `mode`, entries with `id`, `path`, `weight`, `elo`, `tag`,
    `source`) pointing to frozen checkpoint directories (`POLICY.pt`, optional `SHARED_HEAD.pt` +
    `TRAIN_STATE.json`) or BC `.npz` bundles; mandatory validation of `obs_dim`, `num_actions`,
    layer sizes, activation, LayerNorm, residual, shared head, and `mode` (policy/shared head only,
    no critic/optimizer).
  - New CLI flags: `--opponent-pool <pool.json or dir>`, `--pool-sampling
    uniform|elo|latest|weighted`, `--pool-skip-incompatible`, `--pool-max-entries <N>`; new dynamic
    config keys `self_play.pool_fraction` `[0, 1]` and `self_play.pool_sampling` (hot-reloadable).
  - Pool selection is conditional on `self_play.pool_fraction`; selected weights are copied
    in-place into the pre-allocated frozen-opponent slot (CUDA-Graph safe). ELO bursts also sample
    the pool, update the `"pool"` rating and per-entry ELO, and persist entry ELOs in
    `<ckpt>/POOL_STATE.json` (restored on resume/rollback, unknown ids ignored).
  - New `metrics.jsonl` keys, emitted only when pool entries > 0: `pool_entries`, `pool_elo`,
    `pool_win_rate` (`-1` until measured), `pool_selected_id` (`""` unless pool drove self-play this
    update).
  - [`tools/checkpoint_pool.py`](tools/checkpoint_pool.py): `validate`, `build` (`--mode`, `--entry`,
    `--entries`/`--entries-json`, `--from-runs`, `--force`, `--json`), `add` (`--force`, `--json`),
    `list`, `promote` (`--top`, `--min-freestyle`, `--min-elo`, `--dry-run`, `--force`, `--json`).
- **Curriculum configs (W3; frozen file names):**
  - Stage 2 exploration: `configs/stage2_1v1_explore.json`, `configs/stage2_2v2_explore.json`.
  - Stage 2 balanced 60/40: `configs/stage2_1v1.json`, `configs/stage2_2v2.json`.
  - Stage 3 style residual + pool: `configs/stage3_1v1.json`, `configs/stage3_2v2.json`,
    `configs/stage3_3v3.json` (3v3 optional; shipped JSON values are authoritative).
  - Warm-start pattern: `--init-policy-weights <bc_ckpt/policy.npz>` + matching topology flags
    (`--hidden-dims`, `--activation`, `--layer-norm`, `--residual`, optional `--shared-head`),
    `--freeze-policy-updates`, separate LRs, `--config <run copy>/config.json`, `--state-setter
    weighted --replay-file <curated GLR1>`, `--guard-eval`, `--cuda-graph --amp bf16`, `--save`,
    `--metrics-file`, `--resume` (mutually exclusive with `--init-policy-weights`).
- **Supervisor & reward-hacking guards (W3):** `tools/supervisor.py` and
  [`docs/SUPERVISOR_PROMPT.md`](docs/SUPERVISOR_PROMPT.md) add bounds/defaults for the new
  reward/penalty/pool keys, prompt/metrics table coverage for `reward_*`/`penalty_*`/`pool_*`, and
  optional `--reward-hack-guard` with `--reward-hack-spin-pct` (25.0), `--reward-hack-spin-rise`
  (5.0) and `--reward-hack-airtime-dominance` (0.8) rollback rules; existing >15% guard rollback,
  NaN and ELO triggers remain active.
- **Per-mode policy & pool rule (D1):** `1v1`, `2v2`, `3v3` have separate policies, configs,
  checkpoints and `pool.json` manifests; a single padded multi-mode policy (W4) is deferred to
  Phase 5D/ADR-011.

```powershell
# Local RTX 5060 Stage 2 smoke (tiny Phase 5B BC fixture; see docs/PHASE5C_RUNBOOK.md for full setup + pool fixture)
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe `
  --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 524288 --minibatch-size 4096 --epochs 1 `
  --hidden-dims 64,64 --activation silu --residual --layer-norm `
  --config build\phase5c_smoke\config.json `
  --init-policy-weights build\phase5c_smoke\bc\policy.npz `
  --freeze-policy-updates 2 --policy-lr 1e-5 --critic-lr 3e-4 `
  --self-play --self-play-chance 0.25 `
  --opponent-pool build\phase5c_smoke\pool --pool-sampling uniform --pool-skip-incompatible --pool-max-entries 16 `
  --save-versions --versions-dir build\phase5c_smoke\versions --version-every-updates 4 `
  --elo --elo-interval 4 --guard-eval --guard-interval 4 --guard-episodes 8 --guard-envs 16 `
  --cuda-graph --amp bf16 --save build\phase5c_smoke\ckpt --save-interval 2 `
  --metrics-file build\phase5c_smoke\metrics.jsonl --seed 42

# Pool tooling
python tools\checkpoint_pool.py validate --pool build\phase5c_smoke\pool\pool.json --json
python tools\checkpoint_pool.py list --pool build\phase5c_smoke\pool\pool.json

# Supervisor dry-run / rule with reward-hack guard (full 24/7 commands in the runbook)
python tools\supervisor.py --mode dry-run --once --metrics build\phase5c_smoke\metrics.jsonl --config build\phase5c_smoke\config.json --log build\phase5c_smoke\decision_log.md --save-dir build\phase5c_smoke\ckpt
python tools\supervisor.py --mode rule --metrics runs\stage3_1v1\metrics.jsonl --config runs\stage3_1v1\config.json --log runs\stage3_1v1\decision_log.md --save-dir runs\stage3_1v1\ckpt --rollback-guard-drop 0.15 --reward-hack-guard
```

Tests & benchmarks (run after Phase 5C changes; actual suite/test counts are verified by CTest/CI
— do not assume counts from older sections):

```powershell
cmake --build --preset win-x64-ninja-release ; ctest --preset win-x64-ninja-release --output-on-failure
cmake --build --preset win-x64-ninja-release-torch ; ctest --preset win-x64-ninja-release-torch --output-on-failure
python -m pytest tests\python -q
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
```

> **Status:** Phase 5C W1–W5 code, configs, tools, docs, CTest/pytest suites and local RTX 5060
> smoke/benchmark measurements cover Gate 5C-1 (real results are recorded in
> [docs/BENCHMARKS.md](docs/BENCHMARKS.md); no fabricated metrics). Real **Ada 4000 Stage 2
> (Gate 5C-2)** and **L40S Stage 3 (Gate 5C-3)** runs remain pending Phase 5B Gates 5B-1/5B-2 and
> server execution; W4 (single padded multi-mode policy) is deferred to Phase 5D/ADR-011. Follow
> [docs/PHASE5C_RUNBOOK.md](docs/PHASE5C_RUNBOOK.md).

---

## Release `v1.1.0` + Phase 5A/5B/5C & CTest Summary

Verified on `NVIDIA GeForce RTX 5060` (`sm_120`, Driver `621.24`, CUDA `13.4`, VS `18.9.2`, LibTorch `2.16.0+cu134`):

| Preset | `GIGALEARN_ENABLE_TORCH` | CTest Result | Covered Suites |
| :--- | :---: | :---: | :--- |
| **`win-x64-ninja-release`** | `OFF` | **`6 / 6` PASS** | `gigalearn_cuda_smoke` (`v1.1.0` + Phase 5A), `gigalearn_cuda_parity` (`7` tests incl. CUDA Graph parity), `gigalearn_cuda_phase4` (curriculum/replay/reward/config tests), `gigalearn_cuda_phase5` (`12` setter tests + `10` detector tests: geometry, determinism, masked reset, weighted curriculum, `PackedDynamicConfig`, CUDA Graph parity), `gigalearn_cuda_phase5c` (`tests/test_phase5c.cu`: `MechanicStepEvents`/detector contracts, reward/penalty/telemetry, config JSON/clamp/`PackedDynamicConfig`), `gigalearn_cuda_vis_test` (UDP loopback JSON/pad-order/quaternion test) |
| **`win-x64-ninja-release-torch`** | `ON` | **`11 / 11` PASS** | All `6` core suites + `gigalearn_cuda_torch_test` (**`9` torch integration tests** incl. CUDA Graph smoke, `bf16`/`fp16` AMP smoke, `PolicyVersionManager` & ELO) + `gigalearn_cuda_phase4_torch` (configurable network, hot-reload, distributed no-op) + `gigalearn_cuda_phase5_torch` (**`9` Phase 5A tests**: SiLU/GELU, variable dims/ModelSet, residual + checkpoint round-trip, LR schedule helpers/validation, policy freeze, phase 5 end-to-end, guard eval validation, guard determinism/anchor persistence, learner guard eval end-to-end) + `gigalearn_cuda_phase5b_torch` (Phase 5B BC/trainer integration) + `gigalearn_cuda_phase5c_torch` (`tests/test_phase5c_torch.cpp`: pool loading/validation, conditional selection/RNG equivalence, sampling modes, pool ELO, `POOL_STATE.json`, CUDA-Graph parity) |

`pytest tests\python -q`: `99 passed` (Phase 4/5A/5B suites plus Phase 5C config templates, `tools/checkpoint_pool.py`, and supervisor reward-hack/bounds/prompt tests).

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

# 3A. Preset 1 (GIGALEARN_ENABLE_TORCH=OFF): smoke + parity + phase4 + phase5 + phase5c + vis_test + rollout bench
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure (OFF) failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build (OFF) failed" }
ctest --preset win-x64-ninja-release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (OFF) failed" }

# 3B. Preset 2 (GIGALEARN_ENABLE_TORCH=ON, CMAKE_PREFIX_PATH=C:/libtorch-cu134):
#     smoke + parity + phase4/phase5/phase5c core + vis_test + torch/phase4/phase5/phase5b/phase5c torch + PPO trainer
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
├── CMakeLists.txt                 # C++20/CUDA build (v1.1.0 + Phase 5A/5B/5C), RocketSim::CUDA & LibTorch targets
├── CMakePresets.json              # win-x64-ninja-release & win-x64-ninja-release-torch presets
├── GEMINI.md                      # Antigravity entrypoint & progressive skill disclosure index
├── LICENSE                        # MIT License
├── README.md                      # This file
├── skills-lock.json               # Exact commit/hash lockfile for all 18 skills
├── configs/
│   ├── stage1_bc_1v1.json         # Phase 5B Stage 1 BC config
│   ├── stage2_1v1_explore.json    # Phase 5C Stage 2 explore (75/25 setup-heavy)
│   ├── stage2_2v2_explore.json
│   ├── stage2_1v1.json            # Phase 5C Stage 2 balanced (60/40)
│   ├── stage2_2v2.json
│   ├── stage3_1v1.json            # Phase 5C Stage 3 style residual + pool (elo)
│   ├── stage3_2v2.json
│   └── stage3_3v3.json
├── benchmarks/
│   └── bench_rollout.cu           # gigalearn_cuda_bench rollout benchmark (eager & --cuda-graph)
├── docs/
│   ├── ARCHITECTURE_MAPPING.md    # Verified 1:1 symbol map: GigaLearn-Original <-> RocketSim-CUDA + Phase 5A modules
│   ├── BENCHMARKS.md              # Phase 1–4 results + Phase 5A/5B/5C notes/results + sanitizer evidence
│   ├── CONFIG_SCHEMA.md           # config.json schema (incl. Phase 5C), CLI/PPO options, metrics.jsonl, guard eval, GLR1
│   ├── DECISIONS.md               # ADRs (ADR-001..ADR-011 covering Phase 0 through Phase 5C)
│   ├── DEPLOY_LINUX_MULTIGPU.md   # Linux/NVIDIA multi-GPU deployment, NCCL & supervisor guide
│   ├── ENVIRONMENT.md             # Audited toolchain, LibTorch 2.16+cu134, CMake presets, L40S/PyTorch offline stack
│   ├── PHASE5B_IMITATION.md       # Phase 5B formats (RLD1/IDG1/PSL1/.npz), obs contract, thresholds, gate/fallback
│   ├── PHASE5B_RUNBOOK.md         # L40S step-by-step dataset/ID/BC/eval runbook, gates & cleanup
│   ├── PHASE5C_CONTRACTS.md       # Phase 5C frozen interfaces (config keys, events, pool schema, supervisor rules)
│   ├── PHASE5C_RUNBOOK.md         # Phase 5C local smoke, Ada 4000/L40S runbook, gates & promotion workflow
│   ├── PHASE5C_STAGE2_3.md        # Phase 5C Stage 2/3 rewards, telemetry, external pool, curriculum & supervision
│   ├── SKILLS.md                  # 1:1 inventory of all 18 installed skills
│   ├── SUPERVISOR_PROMPT.md       # LLM supervisor prompt, PARAM_BOUNDS, reward-hack guard & JSON response schema
│   └── example_config.json        # Schema-compatible sample dynamic config (incl. Phase 5A keys)
├── include/gigalearn_cuda/
│   ├── action_parser.cuh          # DefaultAction 90x8 table, masks, and gather/zero kernels
│   ├── common.cuh                 # Constants, pad permutations, CudaStream, CudaGraphHandle, DeviceBuffer RAII
│   ├── config.hpp                 # DynamicConfig, clamping/serialization & NCCL PackedDynamicConfig
│   ├── distributed.hpp            # Optional NCCL multi-GPU context (no-op when disabled)
│   ├── env_set.cuh                # GpuEnvSet zero-copy rollout orchestrator + mechanic telemetry API
│   ├── experience_buffer.hpp      # Pre-allocated VRAM ExperienceBuffer, active-batch views & randperm
│   ├── gae.hpp                    # LibTorch GAE::compute_cuda wrapper
│   ├── gae_kernel.cuh             # Pure-CUDA GAE reverse-scan kernel launcher
│   ├── learner.hpp                # LearnerConfig, TrainSummary & Learner orchestrator
│   ├── mechanic_detector.cuh      # Phase 5A/5C device-side freestyle detectors, MechanicStepEvents, state & counters
│   ├── models.hpp                 # Model, ModelSet, SiLU/GELU, residual blocks, AMP, masked categorical
│   ├── obs_builder.cuh            # DefaultObs & DefaultObsPadded GPU observation kernels
│   ├── policy_version_manager.hpp # Self-play/ELO, external pool, GuardEvalConfig/GuardEvalResult & anchor persistence
│   ├── ppo_learner.hpp            # PPOLearnerConfig, LR schedules, policy freeze, AmpMode & PPOLearner
│   ├── replay_setter.cuh          # ReplayStateSetter GLR1 device view & bucket weights
│   ├── rocketsimvis_sender.hpp    # Native C++ Winsock2 RocketSimVis UDP sender (zero pybind11)
│   ├── runtime_probe.cuh          # RuntimeProbeResult & probe_runtime() public interface
│   ├── state_setter.cuh           # 13 GPU curriculum mutators, MutatorWeights & Philox RNG init
│   ├── terminal_reward.cuh        # Terminal conditions, fused reward kernels, Phase 5C reward/penalty & RewardTermTelemetry
│   ├── torch_env_view.hpp         # Zero-copy torch::from_blob & CUDAStream bridge
│   ├── version.hpp                # Version macros and constexpr constants (1.1.0)
│   ├── welford_kernel.cuh         # Pure-CUDA scalar & batched Welford (host & device-count) launchers
│   └── welford_stat.hpp           # GPU WelfordStat & BatchedWelfordStat wrappers
├── src/
│   ├── action_parser.cu           # DefaultAction __constant__ tables & CUDA kernels
│   ├── config.cpp                 # Dynamic JSON parse/clamp, packed config & structural mismatch checks
│   ├── distributed.cpp            # NCCL broadcast helpers (no-op without NCCL)
│   ├── env_set.cu                 # GpuEnvSet lifecycle, step/reset hooks, detector telemetry buffers
│   ├── experience_buffer.cpp      # Static VRAM ExperienceBuffer & GPU minibatch indexing
│   ├── gae.cpp                    # Tensor validation & CUDA GAE dispatch
│   ├── gae_kernel.cu              # Coalesced reverse-scan GAE CUDA kernel
│   ├── mechanic_detector.cu       # Device-side freestyle detectors, MechanicStepEvents & block-reduced counter kernel
│   ├── learner.cpp                # Rollout + GAE + PPO + LR schedule/freeze + self-play/ELO + pool metrics + guard eval
│   ├── models.cpp                 # MLP builders (SiLU/GELU, residual), init, AMP, save/load, grad clip
│   ├── obs_builder.cu             # DefaultObs / DefaultObsPadded CUDA kernels
│   ├── policy_version_manager.cpp # Snapshots, ELO, external pool loader/sampling/POOL_STATE + guard eval/anchor
│   ├── ppo_learner.cpp            # Pure-GPU PPO update with AMP, LR schedule helpers & policy freeze
│   ├── replay_setter.cu           # GLR1 replay state setter kernel & upload
│   ├── rocketsimvis_sender.cpp    # Winsock2 UDP socket & single-env RocketSimVis JSON serializer
│   ├── runtime_probe.cu           # CUDA device query + live SimContext(4, 2, stream) probe
│   ├── state_setter.cu            # Philox RNG init, 13 GPU mutators & weighted curriculum selector
│   ├── terminal_reward.cu         # Event deltas, terminal conditions, fused reward kernel & reward-term telemetry
│   ├── torch_env_view.cpp         # External CUDAStream binding & from_blob views
│   ├── train_main.cpp             # gigalearn_cuda_train CLI (network/PPO/guard/amp/graph/self-play/pool/render)
│   ├── welford_kernel.cu          # Chan's parallel Welford CUDA kernels & device-indexed store helpers
│   └── welford_stat.cpp           # GPU WelfordStat / BatchedWelfordStat & JSON persistence
├── tools/
│   ├── checkpoint_pool.py         # Phase 5C pool.json manifest tool (validate/build/add/list/promote)
│   ├── prepare_replays.py         # Replay (.replay/.npy/.npz/synthetic) -> GLR1 converter
│   ├── setup_linux_server.sh      # One-command Linux server setup
│   └── supervisor.py              # Dynamic-config supervisor (rule/LLM/dry-run) + guard/reward-hack rollback
└── tests/
    ├── phase5_detectors.cu        # Synthetic detector/telemetry tests (compiled into gigalearn_cuda_phase5)
    ├── phase5_setters.cu          # Phase 5A setter/config/packed/CUDA-Graph tests (gigalearn_cuda_phase5)
    ├── python/test_tools.py       # pytest suite (20 tests: supervisor, guard rollback, replays)
    ├── python/test_phase5c_configs.py    # Phase 5C config template validation
    ├── python/test_phase5c_pool_tool.py  # Phase 5C checkpoint_pool.py tests
    ├── python/test_phase5c_supervisor.py # Phase 5C supervisor bounds/prompt/reward-hack tests
    ├── test_parity.cu             # CTest gigalearn_cuda_parity (7 differential & CUDA Graph suites)
    ├── test_phase4.cu             # CTest gigalearn_cuda_phase4 (curriculum/replay/reward/config)
    ├── test_phase4_torch.cpp      # CTest gigalearn_cuda_phase4_torch (network/hot-reload/distributed)
    ├── test_phase5.cu             # CTest gigalearn_cuda_phase5 driver (setters + detectors)
    ├── test_phase5_torch.cpp      # CTest gigalearn_cuda_phase5_torch (9 Phase 5A LibTorch/guard tests)
    ├── test_phase5c.cu            # CTest gigalearn_cuda_phase5c (detector events, rewards, telemetry, config)
    ├── test_phase5c_torch.cpp     # CTest gigalearn_cuda_phase5c_torch (pool loader, selection, ELO, POOL_STATE)
    ├── test_smoke.cu              # CTest gigalearn_cuda_smoke executable
    ├── test_torch_integration.cpp # CTest gigalearn_cuda_torch_test (9 LibTorch/PPO/Graph/AMP/ELO tests)
    └── test_vis_sender.cpp        # CTest gigalearn_cuda_vis_test (UDP loopback & JSON schema verification)
```

---

## Documentation

- **[Benchmarks (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)** - Verified Phase 1-4 rollout (`1v1`, `2v2`) and PPO training (`1v0`, `1v1`, `--cuda-graph`, `--amp bf16|fp16`, `--self-play --elo`) plus Phase 4 curriculum/live-supervisor validation, `compute-sanitizer` Windows host evidence, comparison against `RLGym-CUDA`, Phase 5A detector-regression benchmarks (side-by-side baseline vs Phase 5A) and smoke/regression results, and reproducible PowerShell 5.1 commands.
- **[Config Schema (`docs/CONFIG_SCHEMA.md`)](docs/CONFIG_SCHEMA.md)** - `config.json` fields, clamp ranges, network/PPO CLI options, `metrics.jsonl` keys, Phase 5C rewards/penalty/external pool/`POOL_STATE.json`, freestyle detectors, guard eval, and `GLR1` replay format.
- **[Supervisor LLM Prompt (`docs/SUPERVISOR_PROMPT.md`)](docs/SUPERVISOR_PROMPT.md)** - LLM mode prompt template, allowed `PARAM_BOUNDS`, JSON response schema, guard-rollback and anti-reward-hacking rules, and prohibited actions.
- **[Example Config (`docs/example_config.json`)](docs/example_config.json)** - Schema-compatible sample dynamic config including the Phase 5A mutator and PPO LR keys.
- **[Linux Multi-GPU Deploy (`docs/DEPLOY_LINUX_MULTIGPU.md`)](docs/DEPLOY_LINUX_MULTIGPU.md)** - Linux (Ubuntu 22.04/24.04), 1..N NVIDIA GPUs, LibTorch CUDA 13.4, NCCL, supervisor, and `tools/setup_linux_server.sh`.
- **[Environment & Toolchain Audit (`docs/ENVIRONMENT.md`)](docs/ENVIRONMENT.md)** — Verified MSVC/CUDA/CMake/Ninja/RTX 5060 versions, standalone `2.16.0+cu134` LibTorch setup, `RLGym-CUDA\.venv` CUDA 12.8 ABI incompatibility analysis, CMake target isolation, and `RocketSim-CUDA` consumption details.
- **[Architecture & Symbol Mapping (`docs/ARCHITECTURE_MAPPING.md`)](docs/ARCHITECTURE_MAPPING.md)** — Symbol-verified 1:1 mapping from `GigaLearn-Original` (`GGL` and `RLGC`) to `RocketSim-CUDA` SoA pointers (`SimContext`, `BallStateSoA`, `CarStateSoA`, `ArenaStateSoA`, `CarControlsSoA`, `GameEventTracker*`), `RLGym-CUDA` GPU lessons, and Phase 5A modules (detectors, guard eval, models/PPO, 13 mutators, packed config).
- **[Architecture Decision Records (`docs/DECISIONS.md`)](docs/DECISIONS.md)** — ADRs (`ADR-001` through `ADR-011`) covering the C++20/CUDA/LibTorch stack, `RocketSim-CUDA` integration, caller-owned `cudaStream_t`, monolithic CUDA Graph capture, mixed-precision `bf16`/`fp16`, native `RocketSimVis` + `PolicyVersionManager`, Phase 5A freestyle/detector/guard/supervisor decisions, RLBot-CUDA bridge compatibility, Phase 5B inverse-dynamics/BC imitation + observation contract, and Phase 5C Stage 2/3 freestyle rewards, external opponent pool self-play, per-mode policy decision and reward-hacking guards (ADR-011).
- **[Phase 5B Imitation (`docs/PHASE5B_IMITATION.md`)](docs/PHASE5B_IMITATION.md)** — Replay premise (no player inputs), architecture W0–W6, frozen `RLD1`/`IDG1`/`PSL1`/`.npz` formats, replay observation contract, category thresholds/oversampling, inverse-dynamics gate + state-only fallback, Stage 2 handoff, risks R1–R9 and dataset license note.
- **[Phase 5B L40S Runbook (`docs/PHASE5B_RUNBOOK.md`)](docs/PHASE5B_RUNBOOK.md)** — Server environment prep, disk/time estimates, copy-paste commands for the 1v1 dry-run (Gate 5B-1) and full scale (Gate 5B-2), ID gate spike/fallback, config notes and cleanup policy.
- **[Phase 5C Stage 2/3 (`docs/PHASE5C_STAGE2_3.md`)](docs/PHASE5C_STAGE2_3.md)** — Stage 2 freestyle reward/penalty terms, per-term telemetry, Stage 3 external pool/self-play architecture, per-mode pools, style-residual configuration, supervisor reward-hacking guards, and transition/success criteria.
- **[Phase 5C Frozen Contracts (`docs/PHASE5C_CONTRACTS.md`)](docs/PHASE5C_CONTRACTS.md)** — Frozen config keys, `PackedDynamicConfig` layout, `MechanicStepEvents`, reward/telemetry formulas, `pool.json` schema, CLI flags, supervisor bounds/reward-hack rules, and `tools/checkpoint_pool.py` subcommands.
- **[Phase 5C Runbook (`docs/PHASE5C_RUNBOOK.md`)](docs/PHASE5C_RUNBOOK.md)** — Local RTX 5060 smoke/benchmark regression, Ada 4000 Stage 2 (explore → balanced) and L40S Stage 3 commands (PowerShell 5.1 + bash), BC warm-start, pool build/validate/promote workflow, 24/7 supervisor loops, transition/success gates, storage/time estimates and rollback/resume.
- **[Project-Scoped Skills Inventory (`docs/SKILLS.md`)](docs/SKILLS.md)** — 1:1 inventory of all 18 skills in `.agents/skills/` and `skills-lock.json`.

---

## License

MIT License — see [LICENSE](LICENSE).
