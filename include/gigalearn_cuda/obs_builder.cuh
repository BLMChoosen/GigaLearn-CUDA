#pragma once

#include "gigalearn_cuda/common.cuh"

#include <curand_kernel.h>
#include <rocketsim_cuda/types/arena_state.cuh>
#include <rocketsim_cuda/types/ball_state.cuh>
#include <rocketsim_cuda/types/car_state.cuh>

#include <cstdint>

namespace gigalearn_cuda {

enum class ObsMode : uint8_t {
    DefaultObs = 0,
    DefaultObsPadded = 1
};

struct ObsConfig {
    ObsMode mode = ObsMode::DefaultObs;
    uint32_t max_players = 3; // Per-team capacity for DefaultObsPadded (1..4, total slots = 2 * max_players)
    float pos_coef_x = 1.0f / constants::SIDE_WALL_X;
    float pos_coef_y = 1.0f / constants::BACK_WALL_Y;
    float pos_coef_z = 1.0f / constants::CEILING_Z;
    float vel_coef = 1.0f / constants::CAR_MAX_SPEED;
    float ang_vel_coef = 1.0f / constants::CAR_MAX_ANG_VEL;
    bool shuffle_padded = true;
};

void validate_obs_config(uint32_t cars_per_env, const ObsConfig& cfg);

[[nodiscard]] uint32_t compute_obs_dim(uint32_t cars_per_env, const ObsConfig& cfg);

void launch_build_obs(
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::ArenaStateSoA& arena,
    const float* d_parsed_actions,
    curandStatePhilox4_32_10_t* d_rng_states,
    float* d_obs,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t obs_dim,
    const ObsConfig& cfg,
    cudaStream_t stream);

} // namespace gigalearn_cuda
