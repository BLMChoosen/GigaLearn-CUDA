#pragma once

#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/replay_setter.cuh"

#include <curand_kernel.h>
#include <rocketsim_cuda/sim_context.cuh>

#include <cstdint>

namespace gigalearn_cuda {

enum class StateSetterMode : uint8_t {
    KickoffState = 0,
    FuzzedKickoffState = 1,
    RandomState = 2,
    ShotStrikerState = 3,
    SaveDefenseState = 4,
    AerialState = 5,
    AirDribbleSetupState = 6,
    DoubleTapSetupState = 7,
    WallPlayState = 8,
    ReplayState = 9,
    WeightedCurriculum = 10,
    WallAirDribbleState = 11,
    BackboardDoubleTapState = 12,
    HoodFlickMustyState = 13
};

inline constexpr uint32_t kNumMutators = 13; // indices 0..12

struct MutatorWeights {
    float weights[kNumMutators] = {
        1.0f, // 0: kickoff
        0.0f, // 1: fuzzed_kickoff
        0.0f, // 2: random
        0.0f, // 3: shot_striker
        0.0f, // 4: save_defense
        0.0f, // 5: aerial
        0.0f, // 6: air_dribble
        0.0f, // 7: double_tap
        0.0f, // 8: wall_play
        0.0f, // 9: replay
        0.0f, // 10: wall_air_dribble
        0.0f, // 11: backboard_double_tap
        0.0f  // 12: hood_flick_musty
    };
};

struct RandomStateConfig {
    bool rand_ball_speed = true;
    bool rand_car_speed = true;
    bool cars_on_ground = false;
};

void launch_init_rng(
    curandStatePhilox4_32_10_t* d_rng_states,
    uint32_t total_cars,
    uint64_t seed,
    cudaStream_t stream);

// Backward-compatible 8-arg overload (forwards with d_mutator_weights=nullptr, empty ReplayDeviceView)
void launch_apply_state_setter(
    rocketsim_cuda::SimContext& sim_ctx,
    StateSetterMode mode,
    const RandomStateConfig& rand_cfg,
    const uint8_t* d_reset_mask,
    curandStatePhilox4_32_10_t* d_rng_states,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream);

// Full 10-arg curriculum + replay overload
void launch_apply_state_setter(
    rocketsim_cuda::SimContext& sim_ctx,
    StateSetterMode mode,
    const RandomStateConfig& rand_cfg,
    const uint8_t* d_reset_mask,
    curandStatePhilox4_32_10_t* d_rng_states,
    const float* d_mutator_weights,
    const ReplayDeviceView& replay_view,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream);

} // namespace gigalearn_cuda
