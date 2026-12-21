#pragma once

#include "gigalearn_cuda/common.cuh"

#include <curand_kernel.h>
#include <rocketsim_cuda/sim_context.cuh>

#include <cstdint>

namespace gigalearn_cuda {

enum class StateSetterMode : uint8_t {
    KickoffState = 0,
    FuzzedKickoffState = 1,
    RandomState = 2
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

void launch_apply_state_setter(
    rocketsim_cuda::SimContext& sim_ctx,
    StateSetterMode mode,
    const RandomStateConfig& rand_cfg,
    const uint8_t* d_reset_mask,
    curandStatePhilox4_32_10_t* d_rng_states,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream);

} // namespace gigalearn_cuda
