# Architecture & Verified Symbol Mapping: `GigaLearn-Original` ↔ `RocketSim-CUDA` ↔ `GigaLearn-CUDA`

This document provides a code-verified technical mapping between:

1. **`GigaLearn-Original`** (`C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-Original`, remote `https://github.com/ZealanL/GigaLearnCPP-Leak.git`, branch `main`, commit `86e11c3881a21225a43c36b14af40f0b3c87e7dd`) — `GigaLearnCPP` (`namespace GGL`) and `RLGymCPP` (`namespace RLGC`).
2. **`RocketSim-CUDA`** (`C:\Users\Choosen\Documents\Estudo-Executor\RocketSim`, `v0.1.10`, commit `a30d0ac2`) — C++20/CUDA SoA physics engine (`rocketsim_cuda::SimContext` and `include/rocketsim_cuda/types/*.cuh`).
3. **`GigaLearn-CUDA`** (`v0.1.0` Phase 0 scaffold → Phase 1–5A implementation) — GPU-native C++20 + CUDA + LibTorch PPO architecture with **zero host-device transfers in the rollout/learning hot path**.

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

---

## 6. Phase 5A Additions (Verified on Disk)

No `GigaLearn-Original` counterpart exists for the freestyle detectors, guard eval, or the new residual/PPO extensions; the table records the actual `GigaLearn-CUDA` symbols and their hooks.

### 6.1 Device-Side Freestyle Detectors & Telemetry

| Module / Symbol | File | Responsibilities & Hooks |
| :--- | :--- | :--- |
| `MechanicEventCounters` (10 `uint64_t` fields: `air_dribble_events`, `flip_reset_events`, `double_tap_events`, `double_tap_goals`, `musty_flick_events`, `mechanical_goals`, `air_steps`, `spin_without_touch_steps`, `total_agent_steps`, `total_goals`) | `include/gigalearn_cuda/mechanic_detector.cuh` | Aggregated device counters since last `reset_mechanic_counters()`; read to host only at update/eval boundaries. |
| `MechanicDetectorEnvState` (`team_mech_window[2]`, `prev_ball_vel_*`, `prev_is_goal`) | `include/gigalearn_cuda/mechanic_detector.cuh` | Per-env POD detector state (5 s mechanical-goal wave per team, pre-step ball velocity fallback, goal rising-edge latch). |
| `MechanicDetectorCarState` (air-dribble streak/gap/emitted; flip-reset prev flags + cooldown; double-tap stage/timers/goal team/cooldown; musty cooldown; spin touch-grace state) | `include/gigalearn_cuda/mechanic_detector.cuh` | Per-car POD detector state (`num_envs * cars_per_env`). |
| `MechanicDetectorBuffers`, `MechanicDetectorStateView`, `mechanic_detector::*` thresholds/constants | `include/gigalearn_cuda/mechanic_detector.cuh` | RAII fixed-address VRAM allocation (`env_state`, `car_state`, `counters`), async zeroing, threshold single source of truth. |
| `launch_update_mechanic_detectors`, `launch_update_mechanic_detectors_raw`, `launch_reset_mechanic_detector_state`, `launch_reset_mechanic_detector_state_masked`, `launch_zero_mechanic_counters`; kernels `k_update_mechanic_detectors`, `k_reset_mechanic_detector_state[_masked]` | `src/mechanic_detector.cu` | Single fused-ish detector kernel per agent step (`block-reduced` integer `atomicAdd` aggregation); raw entry point for synthetic tests. |
| `GpuEnvSet::step_core()` hook | `src/env_set.cu` | Calls `launch_update_mechanic_detectors(...)` after `launch_compute_deltas_and_terminals_device()` and `launch_compute_rewards_fused_device()` (reads `EventCountersSoA` deltas / prev ball velocity). |
| `GpuEnvSet::reset()`, `GpuEnvSet::reset_masked()` | `src/env_set.cu` | `reset()` zeroes per-env/car state + aggregate counters; `reset_masked()` calls `launch_reset_mechanic_detector_state_masked(mask, ...)` and never touches aggregate counters. |
| `GpuEnvSet::reset_mechanic_counters()`, `read_mechanic_counters(MechanicEventCounters&)`, `d_mechanic_counters()`, `d_mechanic_env_state()`, `d_mechanic_car_state()`, `detector_buffers_` | `include/gigalearn_cuda/env_set.cuh`, `src/env_set.cu` | Boundary-only D2H copy + stream sync in `read_mechanic_counters()`; buffer accessors for tests/parity. |
| `Learner` metric assembly | `src/learner.cpp` | Reads counters after the PPO update via `env_set_->read_mechanic_counters()`, computes `mechanical_goal_pct`, `air_time_pct`, `spin_without_touch_pct`, appends the 9 freestyle keys after `lr_critic` on every `metrics.jsonl` row; `guard_*` keys appended only when `guard_result.ran`. |

### 6.2 Guard Evaluation & Supervisor

| Module / Symbol | File | Responsibilities & Hooks |
| :--- | :--- | :--- |
| `GuardEvalConfig` (`enabled`, `interval_updates`, `episodes`, `num_envs`, `step_timeout_seconds`, `Anchor {Initial, Best, Checkpoint}`, freestyle weights + mechanical-goal bonus), `GuardEvalResult` (`ran`, `episodes`, wins/losses/draws, `win_rate`, per-min rates, `mechanical_goal_pct`, `freestyle_score`, `counters`), `validate_guard_eval_config` | `include/gigalearn_cuda/policy_version_manager.hpp`, `src/policy_version_manager.cpp` | Fixed-seed deterministic evaluation contract; validation when enabled (even `cars_per_env >= 2`, `interval_updates >= 1`, `episodes >= 1`, `num_envs >= 1`, finite `step_timeout_seconds > 0`, finite non-negative weights). |
| `PolicyVersionManager::init_or_update_guard_anchor`, `has_guard_anchor`, `guard_anchor_models`, `save_guard_anchor`, `load_guard_anchor`, `run_guard_eval` | `include/gigalearn_cuda/policy_version_manager.hpp`, `src/policy_version_manager.cpp` | Frozen anchor (`shared_head` + `policy`, no grads, eval mode) persisted at `<ckpt>/guard_anchor/POLICY.pt` (+ `SHARED_HEAD.pt`, no optimizer); isolated `guard_env_set_` / `guard_env_view_` (`FuzzedKickoffState`, goal/timeout terminals, default reward, env seed `base_seed ^ 0x5D5D5D5D9E3779B9`, fixed re-seed `base_seed ^ 0xABCDEF0123456789` + `reset()` per eval), balanced team indices (`guard_cur_indices_` / `guard_anc_indices_`), quotas summing to `episodes`, deterministic argmax inference, `read_mechanic_counters()` at end, step-cap guard. Members declared before `guard_env_set_` for ADR-003 teardown order. |
| `Learner` guard wiring | `src/learner.cpp`, `src/train_main.cpp` | CLI `--guard-eval`, `--guard-interval`, `--guard-episodes`, `--guard-envs`, `--guard-step-timeout`, `--guard-anchor`; rank-0 only, disabled on non-zero ranks; persists/saves anchor, `guard_updates_since_eval`, `guard_last_eval_update`; calls `run_guard_eval()` when `guard_updates_since_eval_ >= interval_updates`; no isolated env/anchor created when disabled. |
| `tools/supervisor.py` guard rollback | `tools/supervisor.py` | `PARAM_BOUNDS` adds 3 mutators + `ppo.policy_lr/critic_lr/shared_head_lr`; `FREESTYLE_METRIC_KEYS` (9), `GUARD_METRIC_KEYS` (7); `default_rollback_state()` adds `pre_edit_guard_winrate`, `pre_edit_guard_freestyle_score`, `pre_edit_guard_metrics`, `pending_evaluation`; `check_rollback(..., rollback_guard_drop=0.15)`; `_build_llm_prompt()` references `docs/SUPERVISOR_PROMPT.md`. |

### 6.3 Network Architecture & PPO Extensions

| Module / Symbol | File | Responsibilities & Hooks |
| :--- | :--- | :--- |
| `ModelActivationType::{SiLU, GELU}`, `PartialModelConfig::residual`, `ActivationImpl`, `ResidualBlockImpl` (`linear`, optional `layer_norm`, `activation`, `forward` returns `input + out`) | `include/gigalearn_cuda/models.hpp`, `src/models.cpp` | `--activation silu|gelu`; `--residual` uses `ResidualBlock` for hidden layers `layer_idx > 0` with `last_size == width` (`y = x + Act(LayerNorm?(Linear(x)))`), otherwise legacy `Linear -> [LayerNorm] -> Act`; `residual=false` keeps legacy `seq_` module layout/keys. |
| `Model::seq_` save/load (`torch::save`/`torch::load`, `collect_seq_param_shapes`, `*_OPTIM.pt`) | `src/models.cpp` | Checkpoint serialization unchanged; shape mismatch checked before/after load; old checkpoints load when residual=false and same topology. |
| `LRScheduleType`, `parse_lr_schedule`, `lr_schedule_name`, `lr_schedule_factor`; `PPOLearnerConfig::{lr_schedule, lr_final, shared_head_lr}`; `PPOLearner::{set_policy_frozen, policy_frozen}` | `include/gigalearn_cuda/ppo_learner.hpp`, `src/ppo_learner.cpp` | Constant/linear/cosine LR factor helpers; `set_policy_frozen` gates policy/shared-head optimizer steps while critic trains. |
| `ModelSet::set_learning_rates(policy_lr, critic_lr, shared_head_lr)`, `Learner` schedule/freeze loop | `include/gigalearn_cuda/models.hpp`, `src/models.cpp`, `src/learner.cpp` | `Learner` computes `progress = global_steps_ / total_steps`, applies per-model effective LRs before `ppo_->learn`, decrements `policy_frozen_remaining_` after each update; persists `lr_schedule`, `lr_final`, `policy_lr`, `critic_lr`, `shared_head_lr`, `freeze_policy_updates`, `policy_frozen_remaining` in `TRAIN_STATE.json`; emits `lr_policy`/`lr_critic` in `metrics.jsonl`. |

### 6.4 13 State Setters & Dynamic/NCCL Config

| Module / Symbol | File | Responsibilities & Hooks |
| :--- | :--- | :--- |
| `StateSetterMode::{WallAirDribbleState=11, BackboardDoubleTapState=12, HoodFlickMustyState=13}`, `kNumMutators=13`, `MutatorWeights::weights[13]` | `include/gigalearn_cuda/state_setter.cuh` | Legacy modes `0..9` unchanged; weight indices `0..9` map 1:1 to modes `0..9`, weight indices `10..12` map to modes `11..13` (`selected_mode += 1` when `>= 10`; enum `10` is `WeightedCurriculum`). |
| `apply_wall_air_dribble_env`, `apply_backboard_double_tap_env`, `apply_hood_flick_musty_env`, kernel `k_apply_curriculum_state_setter` | `src/state_setter.cu` | Philox device RNG setups: side-wall air dribble (`z 240–650`, ball `185–250` uu off wall, boost `70–100`), backboard double tap (ball `|y| 4200–4700`, `z 760–1350`, timed `0.62–1.15 s` to `|y|=5028.75`, airborne chaser boost `60–100`), hood flick/musty (`x ±3000`, `y dir*400..3300`, speed `600–1300`, ball over hood ~`137–156` uu, boost `55–100`); team/side mirroring; on-device weighted selection with clamp/fallback; replay weight zeroed when no replay data. |
| `DynamicMutatorWeightsConfig::{wall_air_dribble, backboard_double_tap, hood_flick_musty}`, `DynamicPPOConfig::{policy_lr, critic_lr, shared_head_lr}`, `PackedDynamicConfig::mutator_weights[13]`, `ppo_policy_lr/ppo_critic_lr/ppo_shared_head_lr`, `static_assert` trivially-copyable/standard-layout, `pack_dynamic_config`/`unpack_dynamic_config`, `to_mutator_weights` | `include/gigalearn_cuda/config.hpp`, `src/config.cpp` | Dynamic JSON parsing/serialization, clamp (`mutator_weights` `[0,100]`, per-model LRs `[1e-6,1e-2]` when `>= 0` with `-1` inherit sentinel), all-zero mutator fallback `kickoff=1`; POD payload broadcast by `src/distributed.cpp` over NCCL without CUDA Graph recapture. |
