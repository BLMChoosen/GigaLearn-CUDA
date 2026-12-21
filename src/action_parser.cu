#include "gigalearn_cuda/action_parser.cuh"

#include <stdexcept>

namespace gigalearn_cuda {

namespace {

struct ConstantActionData {
    float actions[constants::NUM_DISCRETE_ACTIONS][constants::ACTION_ELEM_COUNT];
    uint8_t ground[constants::NUM_DISCRETE_ACTIONS];
    uint8_t air[constants::NUM_DISCRETE_ACTIONS];
    uint8_t jump[constants::NUM_DISCRETE_ACTIONS];
    uint8_t boost[constants::NUM_DISCRETE_ACTIONS];
};

constexpr ConstantActionData build_constant_action_data() noexcept {
    ConstantActionData data{};
    constexpr float kBoolVals[2] = {0.0f, 1.0f};
    constexpr float kFloatVals[3] = {-1.0f, 0.0f, 1.0f};

    uint32_t idx = 0;

    // Ground actions (indices 0..23, num_ground = 24)
    for (float throttle : kFloatVals) {
        for (float steer : kFloatVals) {
            for (float boost : kBoolVals) {
                for (float handbrake : kBoolVals) {
                    if (boost == 1.0f && throttle != 1.0f) {
                        continue;
                    }
                    data.actions[idx][0] = throttle;
                    data.actions[idx][1] = steer;
                    data.actions[idx][2] = 0.0f;
                    data.actions[idx][3] = steer;
                    data.actions[idx][4] = 0.0f;
                    data.actions[idx][5] = 0.0f;
                    data.actions[idx][6] = boost;
                    data.actions[idx][7] = handbrake;
                    ++idx;
                }
            }
        }
    }

    const uint32_t num_ground = idx;

    // Aerial actions (indices 24..89, 66 actions)
    for (float pitch : kFloatVals) {
        for (float yaw : kFloatVals) {
            for (float roll : kFloatVals) {
                for (float jump : kBoolVals) {
                    for (float boost : kBoolVals) {
                        if (jump == 1.0f && yaw != 0.0f) {
                            continue;
                        }
                        if (pitch == 0.0f && roll == 0.0f && jump == 0.0f) {
                            continue;
                        }
                        const float handbrake =
                            (jump == 1.0f && (pitch != 0.0f || yaw != 0.0f || roll != 0.0f))
                                ? 1.0f
                                : 0.0f;
                        data.actions[idx][0] = boost;
                        data.actions[idx][1] = yaw;
                        data.actions[idx][2] = pitch;
                        data.actions[idx][3] = yaw;
                        data.actions[idx][4] = roll;
                        data.actions[idx][5] = jump;
                        data.actions[idx][6] = boost;
                        data.actions[idx][7] = handbrake;
                        ++idx;
                    }
                }
            }
        }
    }

    for (uint32_t i = 0; i < constants::NUM_DISCRETE_ACTIONS; ++i) {
        const float throttle = data.actions[i][0];
        const float yaw = data.actions[i][3];
        const float jump = data.actions[i][5];
        const float boost = data.actions[i][6];
        const float handbrake = data.actions[i][7];

        data.jump[i] = (jump != 0.0f) ? 1 : 0;
        data.boost[i] = (boost != 0.0f) ? 1 : 0;
        data.ground[i] = (i < num_ground) ? 1 : 0;

        bool is_air = false;
        if (i > num_ground && jump == 0.0f) {
            is_air = true;
        }
        if (i < num_ground) {
            if (throttle == boost && ((yaw != 0.0f) == (handbrake != 0.0f))) {
                is_air = true;
            }
        }
        data.air[i] = is_air ? 1 : 0;
    }

    return data;
}

constexpr ConstantActionData kHostActionData = build_constant_action_data();

static_assert(kHostActionData.actions[0][0] == -1.0f);
static_assert(kHostActionData.actions[23][7] == 1.0f);
static_assert(kHostActionData.actions[24][0] == 0.0f);
static_assert(kHostActionData.actions[89][6] == 1.0f);
static_assert(kHostActionData.air[24] == 0);

} // namespace

static __constant__ ConstantActionData c_action_data = build_constant_action_data();

namespace {

__global__ void k_gather_actions(
    const int32_t* __restrict__ d_actions,
    float* __restrict__ d_parsed_actions,
    uint32_t total_cars)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t car_idx = tid >> 3;
    if (car_idx >= total_cars) {
        return;
    }

    const uint32_t col = tid & 7U;
    int32_t action_idx = d_actions[car_idx];
    if (action_idx < 0) {
        action_idx = 0;
    } else if (action_idx >= static_cast<int32_t>(constants::NUM_DISCRETE_ACTIONS)) {
        action_idx = static_cast<int32_t>(constants::NUM_DISCRETE_ACTIONS) - 1;
    }

    d_parsed_actions[tid] = c_action_data.actions[action_idx][col];
}

__global__ void k_zero_masked_actions(
    const uint8_t* __restrict__ d_reset_mask,
    float* __restrict__ d_parsed_actions,
    uint32_t total_cars,
    uint32_t cars_per_env)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t car_idx = tid >> 3;
    if (car_idx >= total_cars) {
        return;
    }

    const uint32_t env_idx = car_idx / cars_per_env;
    if (d_reset_mask[env_idx] != 0) {
        d_parsed_actions[tid] = 0.0f;
    }
}

__global__ void k_build_action_masks(
    rocketsim_cuda::CarStateSoA cars,
    uint8_t* __restrict__ d_action_masks,
    uint32_t total_cars)
{
    // 1 warp (32 lanes) per car -> 4 cars per 128-thread block, coalesced byte stores
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t car_idx = tid >> 5;
    if (car_idx >= total_cars) {
        return;
    }

    const uint32_t lane = tid & 31U;

    const uint8_t is_on_ground = cars.is_on_ground ? cars.is_on_ground[car_idx] : 1;
    const float boost = cars.boost ? cars.boost[car_idx] : 0.0f;
    const uint8_t has_flipped = cars.has_flipped ? cars.has_flipped[car_idx] : 0;
    const uint8_t has_double_jumped =
        cars.has_double_jumped ? cars.has_double_jumped[car_idx] : 0;
    const float air_time_since_jump =
        cars.air_time_since_jump ? cars.air_time_since_jump[car_idx] : 0.0f;
    const uint8_t world_has_contact =
        cars.world_contact_has_contact ? cars.world_contact_has_contact[car_idx] : 0;
    const float world_normal_z =
        cars.world_contact_normal_z ? cars.world_contact_normal_z[car_idx] : 0.0f;

    const bool use_ground = (is_on_ground != 0);
    const bool zero_boost = (boost <= 0.0f);
    const bool is_turtled = (world_has_contact != 0) && (world_normal_z > 0.9f);
    const bool allow_jump =
        has_flip_or_jump(is_on_ground, has_flipped, has_double_jumped, air_time_since_jump) ||
        is_turtled;

    uint8_t* const out_row = d_action_masks + static_cast<size_t>(car_idx) * constants::NUM_DISCRETE_ACTIONS;

    for (uint32_t a = lane; a < constants::NUM_DISCRETE_ACTIONS; a += 32U) {
        uint8_t val = use_ground ? c_action_data.ground[a] : c_action_data.air[a];
        if (zero_boost) {
            val &= static_cast<uint8_t>(~c_action_data.boost[a]);
        }
        if (allow_jump) {
            val |= c_action_data.jump[a];
        }
        out_row[a] = val;
    }
}

} // namespace

const std::array<
    std::array<float, constants::ACTION_ELEM_COUNT>,
    constants::NUM_DISCRETE_ACTIONS>&
default_action_table() {
    static const auto table = [] {
        std::array<
            std::array<float, constants::ACTION_ELEM_COUNT>,
            constants::NUM_DISCRETE_ACTIONS>
            out{};
        for (uint32_t i = 0; i < constants::NUM_DISCRETE_ACTIONS; ++i) {
            for (uint32_t k = 0; k < constants::ACTION_ELEM_COUNT; ++k) {
                out[i][k] = kHostActionData.actions[i][k];
            }
        }
        return out;
    }();
    return table;
}

const DefaultActionMasks& default_action_masks() {
    static const DefaultActionMasks masks = [] {
        DefaultActionMasks out{};
        for (uint32_t i = 0; i < constants::NUM_DISCRETE_ACTIONS; ++i) {
            out.ground[i] = kHostActionData.ground[i];
            out.air[i] = kHostActionData.air[i];
            out.jump[i] = kHostActionData.jump[i];
            out.boost[i] = kHostActionData.boost[i];
        }
        return out;
    }();
    return masks;
}

void launch_gather_actions(
    const int32_t* d_actions,
    float* d_parsed_actions,
    uint32_t total_cars,
    cudaStream_t stream)
{
    if (total_cars == 0) {
        return;
    }
    if (!d_actions || !d_parsed_actions) {
        throw std::invalid_argument("launch_gather_actions received null device pointer");
    }

    constexpr uint32_t kBlockSize = 256;
    const uint32_t total_threads = total_cars * constants::ACTION_ELEM_COUNT;
    const uint32_t grid_size = (total_threads + kBlockSize - 1U) / kBlockSize;

    k_gather_actions<<<grid_size, kBlockSize, 0, stream>>>(
        d_actions, d_parsed_actions, total_cars);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_zero_masked_actions(
    const uint8_t* d_reset_mask,
    float* d_parsed_actions,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream)
{
    if (num_envs == 0 || cars_per_env == 0) {
        return;
    }
    if (!d_reset_mask || !d_parsed_actions) {
        throw std::invalid_argument("launch_zero_masked_actions received null device pointer");
    }

    const uint32_t total_cars = num_envs * cars_per_env;
    constexpr uint32_t kBlockSize = 256;
    const uint32_t total_threads = total_cars * constants::ACTION_ELEM_COUNT;
    const uint32_t grid_size = (total_threads + kBlockSize - 1U) / kBlockSize;

    k_zero_masked_actions<<<grid_size, kBlockSize, 0, stream>>>(
        d_reset_mask, d_parsed_actions, total_cars, cars_per_env);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_build_action_masks(
    const rocketsim_cuda::CarStateSoA& cars,
    uint8_t* d_action_masks,
    uint32_t total_cars,
    cudaStream_t stream)
{
    if (total_cars == 0) {
        return;
    }
    if (!d_action_masks) {
        throw std::invalid_argument("launch_build_action_masks received null output pointer");
    }

    // 4 cars per block (32 lanes/car * 4 = 128 threads)
    constexpr uint32_t kCarsPerBlock = 4;
    constexpr uint32_t kBlockSize = kCarsPerBlock * 32U;
    const uint32_t grid_size = (total_cars + kCarsPerBlock - 1U) / kCarsPerBlock;

    k_build_action_masks<<<grid_size, kBlockSize, 0, stream>>>(
        cars, d_action_masks, total_cars);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

} // namespace gigalearn_cuda
