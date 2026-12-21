#pragma once

#include "gigalearn_cuda/common.cuh"

#include <rocketsim_cuda/types/car_state.cuh>

#include <array>
#include <cstdint>

namespace gigalearn_cuda {

struct DefaultActionMasks {
    std::array<uint8_t, constants::NUM_DISCRETE_ACTIONS> ground{};
    std::array<uint8_t, constants::NUM_DISCRETE_ACTIONS> air{};
    std::array<uint8_t, constants::NUM_DISCRETE_ACTIONS> jump{};
    std::array<uint8_t, constants::NUM_DISCRETE_ACTIONS> boost{};
};

[[nodiscard]] const std::array<
    std::array<float, constants::ACTION_ELEM_COUNT>,
    constants::NUM_DISCRETE_ACTIONS>&
default_action_table();

[[nodiscard]] const DefaultActionMasks& default_action_masks();

void launch_gather_actions(
    const int32_t* d_actions,
    float* d_parsed_actions,
    uint32_t total_cars,
    cudaStream_t stream);

void launch_zero_masked_actions(
    const uint8_t* d_reset_mask,
    float* d_parsed_actions,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream);

void launch_build_action_masks(
    const rocketsim_cuda::CarStateSoA& cars,
    uint8_t* d_action_masks,
    uint32_t total_cars,
    cudaStream_t stream);

} // namespace gigalearn_cuda
