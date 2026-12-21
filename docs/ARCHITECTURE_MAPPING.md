# Architecture & Verified Symbol Mapping: `GigaLearn-Original` ↔ `RocketSim-CUDA` ↔ `GigaLearn-CUDA`

This document provides a code-verified technical mapping between:

1. **`GigaLearn-Original`** (`C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-Original`, remote `https://github.com/ZealanL/GigaLearnCPP-Leak.git`, branch `main`, commit `86e11c3881a21225a43c36b14af40f0b3c87e7dd`) — `GigaLearnCPP` (`namespace GGL`) and `RLGymCPP` (`namespace RLGC`).
2. **`RocketSim-CUDA`** (`C:\Users\Choosen\Documents\Estudo-Executor\RocketSim`, `v0.1.10`, commit `a30d0ac2`) — C++20/CUDA SoA physics engine (`rocketsim_cuda::SimContext` and `include/rocketsim_cuda/types/*.cuh`).
3. **`GigaLearn-CUDA`** (`v0.1.0` Phase 0 scaffold → Phase 1–3 implementation) — GPU-native C++20 + CUDA + LibTorch PPO architecture with **zero host-device transfers in the rollout/learning hot path**.

Every class, struct, enum, method, field, header path, and tensor layout below was verified directly against files on disk.

---

## 1. Execution Model Comparison

| Pipeline Stage | `GigaLearn-Original` (`GGL` + `RLGC`) | `RLGym-CUDA` (`v0.2.0` Python) | `GigaLearn-CUDA` (Target C++20 / CUDA / LibTorch) |
| :--- | :--- | :--- | :--- |
| **Physics** | CPU `RocketSim::Arena*` per env stepped via `RLGC::EnvSet` + `g_ThreadPool` | `rocketsim_cuda::SimContext` via `RocketSimBatchedEnv` (default stream `0`, DLPack) | `rocketsim_cuda::SimContext(num_envs, cars_per_env, stream)` linked statically via `RocketSim::CUDA` on a **caller-owned non-default `cudaStream_t`** |
| **GameState Snapshot** | `RLGC::GameState` + `std::vector<RLGC::Player>` rebuilt on CPU every step | Zero-copy DLPack `torch.Tensor` views over `SimContext` SoA buffers | Direct CUDA kernel reads of `BallStateSoA`, `CarStateSoA`, `ArenaStateSoA`, `GameEventTracker*SoA` + `torch::from_blob` zero-copy GPU views |
| **Obs / Action / Reward / Done** | Virtual C++ methods iterating per player on CPU (`ObsBuilder`, `Reward`, `ActionParser`, `TerminalCondition`) | Vectorized eager PyTorch ops or 3-segment `torch.cuda.CUDAGraph` | Fused CUDA kernels operating directly on `SimContext` SoA pointers (`[num_envs, cars_per_env, ...]`) in VRAM |
| **Reset / StateMutator** | `RLGC::EnvSet::ResetArena(int)` calling `StateSetter::ResetArena(Arena*)` on CPU | `env.reset_masked(mask)` + GPU tensor setters (`set_ball_state`, `set_car_state`, `set_pad_state`) | GPU RNG state-setter kernels + `SimContext::ResetEnvironmentsMasked` / `ResetEnvironmentsIndexed` + `Set*StateFromTensor` |
| **Inference & Experience** | CPU `DimList2<float>` copied to LibTorch `torch::Tensor` on GPU; `ExperienceBuffer::_GetSamples` copies index tensors from CPU | GPU tensors in `examples/train_ppo_gpu.py` (`torch.Tensor` on `cuda:0`) | Pre-allocated GPU `ExperienceTensors` ring/rollout buffer + `torch::from_blob` views + GPU index gathering |
| **GAE & Normalization** | `GGL::GAE::Compute` copies `rews`, `terminals`, `valPreds` to CPU `const_data_ptr`, loops `std::vector<float>`, uploads back; `WelfordStat` runs on CPU | GPU reverse scan in Python/PyTorch | Custom CUDA scan / warp-parallel `GAE` kernel + GPU `WelfordStat` reduction on device |
| **Metrics & Rendering** | Embedded `pybind11` (`MetricSender` -> `metric_receiver.py`, `RenderSender` -> `render_receiver.py`) | `RocketSimVisRenderer` slices single `env_idx` over UDP JSON (`127.0.0.1:9273`) | Native C++ async UDP JSON packet for single `env_idx` (`RocketSimVis`) + native C++ JSON/stdout/HTTP/metrics sink (zero `pybind11`) |

---

## 2. `GigaLearnCPP` (`namespace GGL`) → `GigaLearn-CUDA` Mapping

Verified against `GigaLearn-Original/GigaLearnCPP/src/`:

| `GigaLearn-Original` Symbol | Verified Path (`GigaLearnCPP/src/...`) | Original Responsibilities & Sub-Symbols | `GigaLearn-CUDA` Target Design |
| :--- | :--- | :--- | :--- |
| **`Learner`**, **`LearnerConfig`**, **`LearnerDeviceType`**, **`StepCallbackFn`** | `public/GigaLearnCPP/Learner.h`, `Learner.cpp`, `LearnerConfig.h` | Owns `EnvSet*`, `PPOLearner*`, `PolicyVersionManager*`, `WelfordStat* returnStat`, `BatchedWelfordStat* obsStat`, `MetricSender*`, `RenderSender*`; `LearnerDeviceType { AUTO, CPU, GPU_CUDA }`; `Start()`, `StartTransferLearn()`, `Save()`, `Load()`, `SaveStats()`, `LoadStats()` | Native CUDA orchestrator (`GigaLearn` Phase 2+): owns caller `cudaStream_t`, `SimContext`, GPU `ExperienceBuffer`, `PPOLearner`, device-side `WelfordStat`, and optional single-env UDP renderer; no `pybind11::initialize_interpreter()` |
| **`PPOLearner`**, **`PPOLearnerConfig`**, **`TransferLearnConfig`** | `private/GigaLearnCPP/PPO/PPOLearner.h`, `.cpp`, `public/GigaLearnCPP/PPO/PPOLearnerConfig.h`, `TransferLearnConfig.h` | `MakeModels()`, `InferPolicyProbsFromModels()`, `InferActionsFromModels()`, `InferActions()`, `InferCritic()`, `Learn()`, `TransferLearn()`, `SaveTo()`, `LoadFrom()`, `SetLearningRates()`, `GetPolicyModels()`; supports `useHalfPrecision`, `maskEntropy`, `overbatching`, `guidingPolicyModels` | LibTorch C++20 `ModelSet` running directly on GPU obs/mask tensors wrapped via `torch::from_blob` on the shared/ordered CUDA stream; `c10::cuda::CUDAStream` ensures LibTorch ops serialize cleanly with `SimContext` kernels |
| **`ExperienceBuffer`**, **`ExperienceTensors`** | `private/GigaLearnCPP/PPO/ExperienceBuffer.h`, `.cpp` | `ExperienceTensors { states, actions, logProbs, targetValues, actionMasks, advantages }`; `_GetSamples()`, `GetAllBatchesShuffled(batchSize, overbatching)` (CPU `std::iota` + `std::shuffle` + CPU `torch::tensor(IList)` upload) | Static pre-allocated GPU `ExperienceTensors` `[T * N * C, ...]` in VRAM + `torch::randperm(..., torch::kCUDA)` minibatch indexing (zero `std::vector` index uploads) |
| **`GAE::Compute`** | `private/GigaLearnCPP/PPO/GAE.h`, `.cpp` | Computes `outAdvantages`, `outValues`, `outReturns`, `outRewClipPortion` over `RLGC::TerminalType::{NORMAL, TRUNCATED}` on **CPU** (`rews.const_data_ptr<float>()` reverse loop) | Custom CUDA GAE kernel across `[T, N * C]` trajectories in VRAM (one thread per `(env, agent)` trajectory scanning `t = T-1 .. 0`), eliminating host syncs and PCIe copies |
| **`Model`**, **`ModelSet`**, **`ModelConfig`**, **`PartialModelConfig`**, **`ModelOptimType`**, **`ModelActivationType`** | `public/GigaLearnCPP/Util/ModelConfig.h`, `private/GigaLearnCPP/Util/Models.h`, `.cpp` | `ModelOptimType { ADAM, ADAMW, ADAGRAD, RMSPROP, MAGSGD }`; `ModelActivationType { RELU, LEAKY_RELU, SIGMOID, TANH }`; `Model::Forward(input, halfPrec)`, `Save()`, `Load()`, `MakeClone()`, `ModelSet` (`shared_head`, `policy`, `critic`) | Preserved LibTorch `torch::nn::Module` / `Sequential` (`shared_head`, `policy`, `critic`), with static input/output buffers compatible with CUDA Graph capture in Phase 3 |
| **`MagSGD`** | `private/GigaLearnCPP/Util/MagSGD.h` | Subclasses `torch::optim::SGD`; computes global L2 grad norm across parameter groups (`.cpu().item<float>()` in original) and divides gradients before `SGD::step()` | Keep optional `MagSGD` semantics but compute global grad norm on GPU (`torch::sqrt(total_sq)`) without `.cpu().item<float>()` host synchronization |
| **`WelfordStat`**, **`BatchedWelfordStat`**, **`AvgTracker`**, **`MutAvgTracker`** | `private/GigaLearnCPP/Util/WelfordStat.h`, `public/GigaLearnCPP/Util/AvgTracker.h` | Running mean/variance (`ToJSON`/`ReadFromJSON`) and scalar average accumulators (`MutAvgTracker` mutex-guarded) | Device-side Welford / running stats accumulators on GPU tensors; host JSON serialization only at checkpoint save intervals |
| **`PolicyVersionManager`**, **`PolicyVersion`**, **`SkillRating`**, **`SkillTrackerConfig`** | `private/GigaLearnCPP/PolicyVersionManager.h`, `public/GigaLearnCPP/SkillTrackerConfig.h` | Periodic policy snapshots (`tsPerVersion`, `maxOldVersions`), `trainAgainstOldVersions`, `RunSkillMatches()` using a dedicated CPU `RLGC::EnvSet` (`SkillTrackerConfig::numArenas`) | Phase 3 batched GPU self-play & skill evaluation running `SimContext` arenas directly on GPU (assigning old `ModelSet` policies to team slices) |
| **`InferUnit`** | `public/GigaLearnCPP/Util/InferUnit.h` | Standalone inference wrapper (`InferAction()`, `BatchInferActions()`) taking `ObsBuilder*`, `ActionParser*`, `ModelSet*` | Lightweight C++/LibTorch inference unit for evaluation/RLBot deployment |
| **`MetricSender`**, **`RenderSender`**, **`Report`** | `public/GigaLearnCPP/Util/MetricSender.h`, `RenderSender.h`, `Report.h` | `Report` metric dict/averages; `MetricSender` embeds Python (`python_scripts.metric_receiver`); `RenderSender` serializes `GameState` to JSON and calls `python_scripts.render_receiver` | Replace `pybind11` entirely: native C++ `Report` logger (console/CSV/JSONL/WandB relay) + native C++ Winsock/POSIX UDP sender slicing `env_idx` from GPU VRAM to `RocketSimVis` (`127.0.0.1:9273`) |

---

## 3. `RLGymCPP` (`namespace RLGC`) → `RocketSim-CUDA` Mapping

Verified against `GigaLearn-Original/GigaLearnCPP/RLGymCPP/src/RLGymCPP/` and `RocketSim/include/rocketsim_cuda/`:

### 3.1 Environment, State, and Events

| `RLGymCPP` Symbol (`RLGym-Original`) | `RocketSim-CUDA` Equivalent (`sim_context.cuh` & `types/*.cuh`) | Notes & Zero-Copy Mapping |
| :--- | :--- | :--- |
| `RLGC::EnvSet`, `EnvSetConfig`, `EnvCreateResult`, `EnvState` (`EnvSet/EnvSet.h`) | `rocketsim_cuda::SimContext` (`num_envs`, `cars_per_env`, `stream`) | Replaces `std::vector<Arena*>`, `std::vector<GameEventTracker*>`, and `g_ThreadPool` with a single batched `SimContext` |
| `EnvSet::StepFirstHalf()` / `StepSecondHalf()` / `Sync()` | `SimContext::Step(batch_size, actions_tensor)` (called `tick_skip` times) | Asynchronous launch on `SimContext::GetStream()`; no thread-pool barriers |
| `EnvSet::ResetArena(int)` / `EnvSet::Reset()` | `SimContext::ResetToDefault()`, `ResetEnvironmentsIndexed(...)`, `ResetEnvironmentsMasked(d_reset_mask)` | Masked selective reset in VRAM lets finished arenas reset while active arenas continue uninterrupted |
| `RLGC::GameState` (`Gamestates/GameState.h`): `ball`, `players`, `goalScored`, `boostPads`, `boostPadTimers`, `lastTickCount` | `BallStateSoA` (`GetBallState()`), `CarStateSoA` (`GetCarState()`), `ArenaStateSoA` (`GetArenaState()`) | `ArenaStateSoA` holds `is_goal`, `scoring_team`, `is_out_of_bounds`, `tick_count`, `terminated`, `truncated`, `rewards`, `pad_is_active[34]`, `pad_cooldown[34]` |
| `RLGC::Player` (`Gamestates/Player.h`): `carId`, `team`, `ballTouchedStep`, `ballTouchedTick`, `prevAction`, `CarState` fields | `CarStateSoA` (`team`, `ball_touched`, `last_controls_*`, `pos_*`, `vel_*`, `q_*`, `ang_vel_*`, `boost`, `is_on_ground`, `is_supersonic`, `is_demoed`, `demo_respawn_timer`, `has_jumped`, `has_double_jumped`, `has_flipped`, `is_flipping`, `air_time`, `air_time_since_jump`, `world_contact_*`, `car_contact_*`, `ball_hit_*`) | `CarStateSoA` exposes all fields as 128-byte-aligned SoA device arrays of length `num_envs * cars_per_env` |
| `RLGC::PlayerEventState`: `goal`, `save`, `assist`, `shot`, `shotPass`, `bump`, `bumped`, `demo`, `demoed` | `GameEventTrackerCarEventsSoA` (`step_touches`, `step_shots`, `step_saves`, `step_goals`, `step_assists`, plus `total_*`), `GameEventTrackerEnvStateSoA` (`ball_shot`, `ball_shot_goal_team`, `shot_cooldown`, `ball_scored_last`), plus `CarStateSoA` (`car_contact_*`, `is_demoed`) | Note: `shotPass` / `bump` / `bumped` / `demo` attacker-victim attribution can be derived in GPU reward/event kernels from `car_contact_other_car_id`, `car_contact_cooldown_timer`, and `is_demoed` transitions |

### 3.2 `ObsBuilder`, `ActionParser`, `StateSetter`, `TerminalCondition`, `Reward`

| `RLGymCPP` Module & Verified Symbols | `RocketSim-CUDA` Inputs & Mutators | `GigaLearn-CUDA` GPU Kernel Strategy |
| :--- | :--- | :--- |
| **`ObsBuilder`**, **`DefaultObs`**, **`DefaultObsPadded`**, **`AdvancedObs`** (`ObsBuilders/*.h`) | `BallStateSoA`, `CarStateSoA`, `ArenaStateSoA::pad_is_active`, `ArenaStateSoA::pad_cooldown`, `CarControlsSoA` | Launch a fused CUDA kernel writing directly into pre-allocated `[num_envs, cars_per_env, obs_dim]` float32 buffer in VRAM (`obs_dim` static; `DefaultObsPadded` pads up to `maxPlayers` with deterministic or GPU-PRNG teammate/opponent ordering); convert `Quat(q_w, q_x, q_y, q_z)` directly to `forward`/`up` basis vectors and apply team `(-x, -y, z)` mirroring on device |
| **`ActionParser`**, **`DefaultAction`** (`ActionParsers/*.h` — `actions`, `groundMask`, `airMask`, `jumpMask`, `boostMask`, `GetActionMask()`) | `SimContext::Step(..., actions_tensor)` (`[total_cars, 8]` float32) or `CarControlsSoA` (`GetControls()`) | Store the 90-action `DefaultAction` lookup table (`[90, 8]`) and 4 bitmasks (`groundMask`, `airMask`, `jumpMask`, `boostMask`) in `__constant__` or GPU global memory; one CUDA kernel computes `[total_cars, 90]` `uint8_t` masks from `CarStateSoA` (`is_on_ground`, `boost`, `has_double_jumped`, `has_flipped`, `air_time_since_jump`, `world_contact_*`), and after sampling gathers `[total_cars]` indices into `[total_cars, 8]` `actions_tensor` |
| **`StateSetter`**, **`KickoffState`**, **`FuzzedKickoffState`**, **`RandomState`**, **`CombinedState`** (`StateSetters/*.h`) | `ResetToDefault()`, `ResetEnvironmentsMasked(d_reset_mask)`, `SetBallStateFromTensor(...)`, `SetCarStateFromTensor(...)`, `SetPadStateFromTensor(...)`, `ResetGameEventsIndexed(...)` | For masked resets (`d_reset_mask[env] == 1`): `KickoffState` / `FuzzedKickoffState` use GPU Philox/curand RNG to pick kickoff formation + jitter and write via `SetBallStateFromTensor` / `SetCarStateFromTensor`; `RandomState` samples random ball/car positions, velocities, orientations, and boost in VRAM |
| **`TerminalCondition`**, **`TerminalType { NOT_TERMINAL, NORMAL, TRUNCATED }`**, **`GoalScoreCondition`**, **`NoTouchCondition`** (`TerminalConditions/*.h`) | `ArenaStateSoA` (`is_goal`, `is_out_of_bounds`, `tick_count`, `terminated`, `truncated`), `GameEventTrackerCarEventsSoA::step_touches`, `CarStateSoA::ball_touched` | Per-step CUDA kernel tracks `ticks_since_touch[env]`, sets `terminated[env] = 1` (`NORMAL`) on `is_goal[env]`, sets `truncated[env] = 1` (`TRUNCATED`) when `ticks_since_touch * tick_skip * dt >= maxTime`, and emits `d_reset_mask[env] = terminated[env] \| truncated[env]` |
| **`Reward`**, **`WeightedReward`**, **`ZeroSumReward`**, **`PlayerDataEventReward`** (`PlayerGoalReward`, `AssistReward`, `ShotReward`, `ShotPassReward`, `SaveReward`, `BumpReward`, `BumpedPenalty`, `DemoReward`, `DemoedPenalty`), **`GoalReward`**, **`VelocityReward`**, **`VelocityBallToGoalReward`**, **`VelocityPlayerToBallReward`**, **`FaceBallReward`**, **`TouchBallReward`**, **`SpeedReward`**, **`WavedashReward`**, **`PickupBoostReward`**, **`SaveBoostReward`**, **`AirReward`**, **`TouchAccelReward`**, **`StrongTouchReward`** (`Rewards/*.h`) | `ArenaStateSoA` (`is_goal`, `scoring_team`, `rewards`), `BallStateSoA`, `CarStateSoA`, `GameEventTrackerCarEventsSoA` (`step_touches`, `step_shots`, `step_saves`, `step_goals`, `step_assists`), plus prev-step GPU state ring (`prev_ball_vel`, `prev_car_boost`, `prev_is_on_ground`, `prev_is_flipping`) | Fused multi-term reward CUDA kernel per environment/car computing weighted sums + `ZeroSumReward` team-spirit & opponent-mean subtraction in shared memory/registers, writing `[num_envs, cars_per_env]` directly to VRAM; prev-step state required by `WavedashReward`, `PickupBoostReward`, `TouchAccelReward`, and `StrongTouchReward` lives in a small pre-allocated device snapshot struct |

---

## 4. `RocketSim-CUDA` Device API Reference (`sim_context.cuh` & `types/*.cuh`)

Verified directly in `C:\Users\Choosen\Documents\Estudo-Executor\RocketSim\include\rocketsim_cuda\`:

- **`SimContext` Constructor & Lifecycle:**
  - `SimContext(uint32_t num_envs = 1, uint32_t cars_per_env = 1, cudaStream_t stream = nullptr)`
  - `GetNumEnvs()`, `GetCarsPerEnv()`, `GetTotalCars()`, `GetAllocatedBytes()`, `GetStream()`, `GetBallPitchFloats()`, `GetCarPitchFloats()`
- **SoA State Accessors (128-byte-aligned device pointers):**
  - `GetBallState()` → `BallStateSoA&` (`pos_x/y/z`, `vel_x/y/z`, `q_w/x/y/z`, `ang_vel_x/y/z`, Heatseeker `hs_*`, Dropshot `ds_*`)
  - `GetCarState()` → `CarStateSoA&` (`pos_*`, `vel_*`, `q_*`, `ang_vel_*`, `boost`, `time_since_boosted`, `boosting_time`, `is_boosting`, `is_on_ground`, `wheel_contact_0..3`, `suspension_length_0..3`, `has_jumped`, `is_jumping`, `jump_time`, `has_double_jumped`, `air_time`, `air_time_since_jump`, `has_flipped`, `is_flipping`, `flip_time`, `flip_rel_torque_*`, `is_auto_flipping`, `auto_flip_timer`, `auto_flip_torque_scale`, `handbrake_val`, `is_supersonic`, `supersonic_time`, `is_demoed`, `demo_respawn_timer`, `team`, `hitbox_type`, `world_contact_*`, `car_contact_*`, `ball_hit_*`, `ball_touched`, `last_controls_*`, `wheel_*`, `pos_bt_*`, `vel_bt_*`)
  - `GetArenaState()` → `ArenaStateSoA&` (`is_goal`, `scoring_team`, `is_out_of_bounds`, `tick_count`, `terminated`, `truncated`, `rewards`, `pad_is_active`, `pad_cooldown`)
  - `GetControls()` → `CarControlsSoA&` (`throttle`, `steer`, `pitch`, `yaw`, `roll`, `boost`, `jump`, `handbrake`)
  - `GetCarConfig()` / `GetMutatorConfig()` / `GetArenaConfig()` → `CarConfigSoA&` / `MutatorConfigSoA&` / `ArenaConfigSoA&`
  - `GetRewards()`, `GetTerminated()`, `GetTruncated()`
- **Reset, Mutators, Stepping, Prediction & Events:**
  - `ResetToDefault()`, `ResetEnvironmentsIndexed(const int32_t* / int64_t* d_env_indices, uint32_t num_resets)`, `ResetEnvironmentsMasked(const uint8_t* d_reset_mask)`
  - `SetBallStateFromTensor(...)` (`num_cols` default `13`), `SetCarStateFromTensor(...)` (`num_cols` default `14`), `SetPadStateFromTensor(...)` (`MAX_BOOST_PADS = 34`)
  - `Step(uint32_t batch_size = 0, const float* actions_tensor = nullptr)`
  - `UpdateGameEvents(float delta_time = DELTA_TIME, uint32_t delta_ticks = 1)`, `ResetGameEvents(int32_t env_idx = -1)`, `ResetGameEventsIndexed(const int32_t* d_env_indices, uint32_t num_resets)`
  - `EvaluateIsBallProbablyGoingIn(float max_time = 2.0f, float extra_margin = 0.0f)`, `GetIsBallProbablyGoingIn()`, `GetBallProbablyGoingInGoalTeam()`, `PredictBallTrajectory(...)`

---

## 5. Verified Lessons from `RLGym-CUDA` (`docs/BENCHMARKS.md` & `docs/ARCHITECTURE_MAPPING.md`)

1. **Caller-Owned `cudaStream_t` vs. Legacy Stream `0`:**
   In `RLGym-CUDA`, `RocketSimBatchedEnv.sim.get_stream()` returned `0` (legacy default stream), which forced `CUDAGraphEnvWrapper` to split capture into 3 PyTorch graph segments (`_graph_pre`, `sim.step_actions`, `_graph_post_step`, `sim.reset_masked`, `_graph_post_reset`) around stream-0 calls (`5.08M` env/s `1v1`, `-88.4%` CPU dispatch overhead). In `GigaLearn-CUDA`, `SimContext` is constructed directly in C++ with an explicit non-default stream (`cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)`), eliminating stream-0 capture conflicts and enabling unified end-to-end CUDA Graph capture.
2. **`rocketsim-cuda 0.1.10` Soccar Goal-Mouth SDF Fix:**
   Versions `0.1.8` and `0.1.9` only entered the goal-cavity branch when `y_abs >= 5120.0`, causing interior shots to bounce off an invisible wall at `y_abs ~ 5028.75` (`0` goals across `20.97M` steps). Commit `9033b396` (`0.1.10`) fixed `arena_sdf_and_normal` for `y_abs < 5120.0` (immediately producing `52` goals across `32` updates in `1v1`). `GigaLearn-CUDA` links against `RocketSim >= 0.1.10`.
3. **Action Column Order (`[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`):**
   Both `RocketSim-CUDA` (`CarControlsSoA` / `Step(..., actions_tensor)`) and `GigaLearn-Original` (`RLGC::Action` in `BasicTypes/Action.h` and `DefaultAction.cpp`) strictly use `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]` (**`pitch` at index 2, `yaw` at index 3**). *(Note: `RLGym-Original`'s `ActionParser` docstring had a known typo swapping `yaw` and `pitch`, while its `LookupTableAction` and `RocketSimEngine` used `pitch, yaw`.)*
4. **`has_flipped` vs. `has_flip` Semantics:**
   `CarStateSoA.has_flipped` is `1` when the car **has already flipped** since leaving the ground. In `GigaLearn-Original` (`DefaultAction::GetActionMask`), flip availability (`HasFlipOrJump()`) depends on `!has_double_jumped && !has_flipped && air_time_since_jump < DOUBLEJUMP_MAX_DELAY` (plus `is_on_ground` / turtled contact). GPU action-masking and observation kernels must compute flip availability from `has_jumped`, `has_double_jumped`, `has_flipped`, and `air_time_since_jump` rather than treating `has_flipped == 1` as "flip available".
5. **Quaternion Representation vs. Basis Vectors:**
   `BallStateSoA` and `CarStateSoA` store unit quaternions `(q_w, q_x, q_y, q_z)`, whereas `GigaLearn-Original` (`DefaultObs`, `AdvancedObs`, `FaceBallReward`, `RenderSender`) consumes `rotMat.forward`, `rotMat.right`, and `rotMat.up`. GPU observation/reward kernels convert `(q_w, q_x, q_y, q_z)` to `forward`/`up` in registers via closed-form quaternion arithmetic with zero intermediate VRAM allocations.
