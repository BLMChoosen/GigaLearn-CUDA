#include "gigalearn_cuda/action_parser.cuh"
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/obs_builder.cuh"
#include "gigalearn_cuda/state_setter.cuh"
#include "gigalearn_cuda/terminal_reward.cuh"

#include <rocketsim_cuda/sim_context.cuh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace gigalearn_cuda;

constexpr float kTol = 1e-5f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

[[noreturn]] void fail_with(const std::string& msg, const char* file, int line) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw std::runtime_error(oss.str());
}

#define PARITY_CHECK(cond)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fail_with(std::string("Check failed: ") + #cond, __FILE__, __LINE__); \
        }                                                                      \
    } while (false)

#define PARITY_CHECK_MSG(cond, msg_expr)                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::ostringstream _oss;                                           \
            _oss << msg_expr;                                                  \
            fail_with(_oss.str(), __FILE__, __LINE__);                         \
        }                                                                      \
    } while (false)

#define PARITY_CHECK_NEAR(actual, expected, tol)                               \
    do {                                                                       \
        const float _a = static_cast<float>(actual);                           \
        const float _e = static_cast<float>(expected);                         \
        const float _t = static_cast<float>(tol);                            \
        if (!std::isfinite(_a) || std::fabs(_a - _e) > _t) {                   \
            std::ostringstream _oss;                                           \
            _oss << "Check near failed: " << #actual << "=" << _a              \
                 << " vs expected " << #expected << "=" << _e                  \
                 << " (diff=" << std::fabs(_a - _e) << ", tol=" << _t << ")";  \
            fail_with(_oss.str(), __FILE__, __LINE__);                         \
        }                                                                      \
    } while (false)

template <typename T>
std::vector<T> download_sync(const T* d_ptr, std::size_t count, cudaStream_t stream) {
    std::vector<T> host(count);
    if (count > 0) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            host.data(), d_ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
}

template <typename T>
void upload_async(T* d_ptr, const std::vector<T>& host, cudaStream_t stream) {
    if (!host.empty()) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            d_ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
}

__global__ void k_fill_step_actions(
    int32_t* __restrict__ d_actions,
    uint32_t total_cars,
    uint32_t step_idx)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_cars) {
        return;
    }
    uint32_t x = idx ^ (step_idx * 0x9E3779B9u + 0x85EBCA6Bu);
    x = ((x >> 16) ^ x) * 0x45D9F3Bu;
    x = ((x >> 16) ^ x) * 0x45D9F3Bu;
    x = (x >> 16) ^ x;
    d_actions[idx] = static_cast<int32_t>(x % constants::NUM_DISCRETE_ACTIONS);
}

void launch_fill_step_actions(
    int32_t* d_actions,
    uint32_t total_cars,
    uint32_t step_idx,
    cudaStream_t stream)
{
    constexpr uint32_t kBlock = 128;
    const uint32_t grid = (total_cars + kBlock - 1U) / kBlock;
    k_fill_step_actions<<<grid, kBlock, 0, stream>>>(d_actions, total_cars, step_idx);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

// Independent reference generator matching GigaLearn-Original/DefaultAction.cpp
struct ReferenceDefaultAction {
    std::vector<std::array<float, 8>> actions;
    std::vector<uint8_t> ground_mask;
    std::vector<uint8_t> air_mask;
    std::vector<uint8_t> jump_mask;
    std::vector<uint8_t> boost_mask;
};

ReferenceDefaultAction build_reference_default_action() {
    ReferenceDefaultAction ref;
    constexpr float R_B[] = {0.0f, 1.0f};
    constexpr float R_F[] = {-1.0f, 0.0f, 1.0f};

    for (float throttle : R_F) {
        for (float steer : R_F) {
            for (float boost : R_B) {
                for (float handbrake : R_B) {
                    if (boost == 1.0f && throttle != 1.0f) {
                        continue;
                    }
                    ref.actions.push_back({throttle, steer, 0.0f, steer, 0.0f, 0.0f, boost, handbrake});
                }
            }
        }
    }

    const std::size_t num_ground = ref.actions.size();

    for (float pitch : R_F) {
        for (float yaw : R_F) {
            for (float roll : R_F) {
                for (float jump : R_B) {
                    for (float boost : R_B) {
                        if (jump == 1.0f && yaw != 0.0f) {
                            continue;
                        }
                        if (pitch == roll && roll == jump && jump == 0.0f) {
                            continue;
                        }
                        const float handbrake =
                            (jump == 1.0f && (pitch != 0.0f || yaw != 0.0f || roll != 0.0f)) ? 1.0f : 0.0f;
                        ref.actions.push_back({boost, yaw, pitch, yaw, roll, jump, boost, handbrake});
                    }
                }
            }
        }
    }

    ref.ground_mask.resize(ref.actions.size(), 0);
    ref.air_mask.resize(ref.actions.size(), 0);
    ref.jump_mask.resize(ref.actions.size(), 0);
    ref.boost_mask.resize(ref.actions.size(), 0);

    for (std::size_t i = 0; i < ref.actions.size(); ++i) {
        const auto& a = ref.actions[i];
        if (a[5] != 0.0f) ref.jump_mask[i] = 1;
        if (a[6] != 0.0f) ref.boost_mask[i] = 1;
        if (i < num_ground) ref.ground_mask[i] = 1;
        if (i > num_ground && a[5] == 0.0f) ref.air_mask[i] = 1;
        if (i < num_ground) {
            if (a[0] == a[6] && ((a[3] != 0.0f) == (a[7] != 0.0f))) {
                ref.air_mask[i] = 1;
            }
        }
    }
    return ref;
}

uint32_t popcount_u8(const uint8_t* ptr, std::size_t count) {
    uint32_t sum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (ptr[i] != 0) {
            ++sum;
        }
    }
    return sum;
}

// =============================================================================
// Test 1: DefaultAction 90x8 & Masking
// =============================================================================
void test_default_action_and_masks() {
    const ReferenceDefaultAction ref = build_reference_default_action();
    PARITY_CHECK(ref.actions.size() == 90);

    const auto& table = default_action_table();
    const DefaultActionMasks& masks = default_action_masks();

    for (std::size_t i = 0; i < 90; ++i) {
        for (std::size_t k = 0; k < 8; ++k) {
            PARITY_CHECK_MSG(
                table[i][k] == ref.actions[i][k],
                "Table mismatch at row=" << i << " col=" << k
                    << ": got " << table[i][k] << ", expected " << ref.actions[i][k]);
        }
        PARITY_CHECK(masks.ground[i] == ref.ground_mask[i]);
        PARITY_CHECK(masks.air[i] == ref.air_mask[i]);
        PARITY_CHECK(masks.jump[i] == ref.jump_mask[i]);
        PARITY_CHECK(masks.boost[i] == ref.boost_mask[i]);
    }

    const std::array<float, 8> expected_r0{-1, -1, 0, -1, 0, 0, 0, 0};
    const std::array<float, 8> expected_r23{1, 1, 0, 1, 0, 0, 1, 1};
    const std::array<float, 8> expected_r24{0, -1, -1, -1, -1, 0, 0, 0};
    const std::array<float, 8> expected_r89{1, 1, 1, 1, 1, 0, 1, 0};
    PARITY_CHECK(table[0] == expected_r0);
    PARITY_CHECK(table[23] == expected_r23);
    PARITY_CHECK(table[24] == expected_r24);
    PARITY_CHECK(table[89] == expected_r89);

    PARITY_CHECK(popcount_u8(masks.ground.data(), 90) == 24);
    PARITY_CHECK(popcount_u8(masks.air.data(), 90) == 53);
    PARITY_CHECK(masks.air[24] == 0);
    PARITY_CHECK(popcount_u8(masks.jump.data(), 90) == 18);
    PARITY_CHECK(popcount_u8(masks.boost.data(), 90) == 39);

    // GPU gather (with out-of-range clamping) and GPU action mask verification
    CudaStream stream;
    const std::vector<int32_t> host_indices{-5, 0, 23, 24, 57, 89, 999};
    const std::vector<uint32_t> expected_rows{0, 0, 23, 24, 57, 89, 89};
    const uint32_t gather_cars = static_cast<uint32_t>(host_indices.size());

    DeviceBuffer<int32_t> d_indices(gather_cars);
    DeviceBuffer<float> d_parsed(gather_cars * 8U);
    upload_async(d_indices.data(), host_indices, stream.get());
    launch_gather_actions(d_indices.data(), d_parsed.data(), gather_cars, stream.get());
    const std::vector<float> host_parsed = download_sync(d_parsed.data(), gather_cars * 8U, stream.get());

    for (uint32_t c = 0; c < gather_cars; ++c) {
        const uint32_t r = expected_rows[c];
        for (uint32_t k = 0; k < 8; ++k) {
            PARITY_CHECK(host_parsed[c * 8U + k] == table[r][k]);
        }
    }

    // 3 envs * 2 cars = 6 test cases for launch_build_action_masks
    rocketsim_cuda::SimContext sim(3, 2, stream.get());
    std::vector<rocketsim_cuda::CarStatePOD> cars(6);

    // Case 0: Ground + boost=50 -> 42
    cars[0].is_on_ground = 1;
    cars[0].boost = 50.0f;

    // Case 1: Ground + boost=0 -> 36
    cars[1].is_on_ground = 1;
    cars[1].boost = 0.0f;

    // Case 2: Air + boost=0 + has_flipped=1 + !turtled -> 26
    cars[2].is_on_ground = 0;
    cars[2].boost = 0.0f;
    cars[2].has_flipped = 1;
    cars[2].has_double_jumped = 0;
    cars[2].air_time_since_jump = 0.5f;
    cars[2].world_contact_has_contact = 0;

    // Case 3: Air + boost=0 + flip available -> 44
    cars[3].is_on_ground = 0;
    cars[3].boost = 0.0f;
    cars[3].has_flipped = 0;
    cars[3].has_double_jumped = 0;
    cars[3].air_time_since_jump = 0.5f;
    cars[3].world_contact_has_contact = 0;

    // Case 4: Turtled air car (has_contact=1, normal_z=0.95f) -> 44
    cars[4].is_on_ground = 0;
    cars[4].boost = 0.0f;
    cars[4].has_flipped = 1;
    cars[4].has_double_jumped = 1;
    cars[4].air_time_since_jump = 2.0f;
    cars[4].world_contact_has_contact = 1;
    cars[4].world_contact_normal = rocketsim_cuda::Vec3(0.0f, 0.0f, 0.95f);

    // Case 5: Air + wall contact below turtled threshold (normal_z=0.85f) -> 26
    cars[5].is_on_ground = 0;
    cars[5].boost = 0.0f;
    cars[5].has_flipped = 1;
    cars[5].has_double_jumped = 0;
    cars[5].air_time_since_jump = 0.5f;
    cars[5].world_contact_has_contact = 1;
    cars[5].world_contact_normal = rocketsim_cuda::Vec3(0.0f, 0.0f, 0.85f);

    sim.CopyCarStateToDevice(cars.data(), 0, 6);
    DeviceBuffer<uint8_t> d_masks(6U * 90U);
    launch_build_action_masks(sim.GetCarState(), d_masks.data(), 6, stream.get());
    const std::vector<uint8_t> host_masks = download_sync(d_masks.data(), 6U * 90U, stream.get());

    const std::array<uint32_t, 6> expected_counts{42, 36, 26, 44, 44, 26};
    for (uint32_t c = 0; c < 6; ++c) {
        const uint8_t* row = host_masks.data() + c * 90U;
        const uint32_t cnt = popcount_u8(row, 90);
        PARITY_CHECK_MSG(
            cnt == expected_counts[c],
            "Action mask popcount mismatch for case " << c
                << ": got " << cnt << ", expected " << expected_counts[c]);

        for (uint32_t a = 0; a < 90; ++a) {
            uint8_t exp = (cars[c].is_on_ground != 0) ? ref.ground_mask[a] : ref.air_mask[a];
            if (cars[c].boost <= 0.0f) {
                exp &= static_cast<uint8_t>(~ref.boost_mask[a]);
            }
            const bool allow_jump =
                has_flip_or_jump(
                    cars[c].is_on_ground,
                    cars[c].has_flipped,
                    cars[c].has_double_jumped,
                    cars[c].air_time_since_jump) ||
                (cars[c].world_contact_has_contact != 0 && cars[c].world_contact_normal.z > 0.9f);
            if (allow_jump) {
                exp |= ref.jump_mask[a];
            }
            PARITY_CHECK_MSG(
                row[a] == exp,
                "Action mask element mismatch at case=" << c << " action=" << a);
        }
    }
}

// =============================================================================
// Test 2: DefaultObs & DefaultObsPadded
// =============================================================================
void build_state_a(
    rocketsim_cuda::SimContext& sim,
    cudaStream_t stream,
    bool mirrored)
{
    const float m = mirrored ? -1.0f : 1.0f;

    rocketsim_cuda::BallStatePOD ball{};
    ball.pos = rocketsim_cuda::Vec3(1024.0f * m, -2560.0f * m, 511.0f);
    ball.vel = rocketsim_cuda::Vec3(1150.0f * m, 575.0f * m, -230.0f);
    ball.ang_vel = rocketsim_cuda::Vec3(1.1f * m, -2.2f * m, 3.3f);
    ball.quat = rocketsim_cuda::Quat::identity();
    sim.CopyBallStateToDevice(&ball, 0, 1);

    std::vector<rocketsim_cuda::CarStatePOD> cars(2);
    // In State A, cars[0] (Blue) and cars[1] (Orange) are already exact (-x, -y, z) mirrors,
    // so mirroring the arena + swapping teams maps Blue<->Orange cleanly onto the same slots.
    cars[0].team = 0;
    cars[0].pos = rocketsim_cuda::Vec3(0.0f, -2560.0f, 17.0f);
    cars[0].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, kInvSqrt2);
    cars[0].vel = rocketsim_cuda::Vec3(0.0f, 1150.0f, 0.0f);
    cars[0].ang_vel = rocketsim_cuda::Vec3(0.0f, 0.0f, 0.0f);
    cars[0].boost = 50.0f;
    cars[0].is_on_ground = 1;
    cars[0].has_flipped = 0;
    cars[0].has_double_jumped = 0;
    cars[0].air_time_since_jump = 0.0f;
    cars[0].is_demoed = 0;

    cars[1].team = 1;
    cars[1].pos = rocketsim_cuda::Vec3(0.0f, 2560.0f, 17.0f);
    cars[1].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, -kInvSqrt2);
    cars[1].vel = rocketsim_cuda::Vec3(0.0f, -1150.0f, 0.0f);
    cars[1].ang_vel = rocketsim_cuda::Vec3(0.0f, 0.0f, 0.0f);
    cars[1].boost = 50.0f;
    cars[1].is_on_ground = 1;
    cars[1].has_flipped = 0;
    cars[1].has_double_jumped = 0;
    cars[1].air_time_since_jump = 0.0f;
    cars[1].is_demoed = 0;
    sim.CopyCarStateToDevice(cars.data(), 0, 2);

    // State A: RocketSim pad 4 = 0 (Blue idx 3, Orange idx 30).
    // Mirrored(State A): RocketSim pad 3 = 0 (mirrored (-3072,-4096) -> (+3072,+4096)), pad 4 = 1.
    std::vector<uint8_t> pads(constants::MAX_BOOST_PADS, 1);
    std::vector<float> cooldowns(constants::MAX_BOOST_PADS, 0.0f);
    const uint32_t inactive_pad = mirrored ? 3U : 4U;
    pads[inactive_pad] = 0;
    cooldowns[inactive_pad] = 5.0f;

    DeviceBuffer<uint8_t> d_pads(constants::MAX_BOOST_PADS);
    DeviceBuffer<float> d_cd(constants::MAX_BOOST_PADS);
    upload_async(d_pads.data(), pads, stream);
    upload_async(d_cd.data(), cooldowns, stream);
    sim.SetPadStateFromTensor(
        d_pads.data(), constants::MAX_BOOST_PADS, 1,
        d_cd.data(), constants::MAX_BOOST_PADS, 1,
        1, 0, nullptr);
}

void test_default_obs_and_padded() {
    CudaStream stream;
    ObsConfig cfg{};
    cfg.mode = ObsMode::DefaultObs;
    const uint32_t obs_dim = compute_obs_dim(2, cfg);
    PARITY_CHECK(obs_dim == 89);

    rocketsim_cuda::SimContext sim(1, 2, stream.get());
    DeviceBuffer<float> d_prev_act(2U * 8U);
    d_prev_act.zero_async(stream.get());
    DeviceBuffer<float> d_obs(2U * obs_dim);

    // 2a. Fixed State A exact 89-float check
    build_state_a(sim, stream.get(), false);
    launch_build_obs(
        sim.GetBallState(), sim.GetCarState(), sim.GetArenaState(),
        d_prev_act.data(), nullptr, d_obs.data(),
        1, 2, obs_dim, cfg, stream.get());
    const std::vector<float> obs_state_a = download_sync(d_obs.data(), 2U * obs_dim, stream.get());

    std::array<float, 89> expected{};
    // Ball
    expected[0] = 0.25f; expected[1] = -0.5f; expected[2] = 0.25f;
    expected[3] = 0.5f;  expected[4] = 0.25f; expected[5] = -0.1f;
    expected[6] = 0.2f;  expected[7] = -0.4f; expected[8] = 0.6f;
    // prevAction [9..16] = 0
    // Pads [17..50]: all 1 except Blue pad index 3 (RocketSim pad 4)
    for (uint32_t p = 0; p < 34; ++p) {
        expected[17U + p] = (p == 3U) ? 0.0f : 1.0f;
    }
    // Self [51..69]
    expected[51] = 0.0f; expected[52] = -0.5f; expected[53] = 17.0f / 2044.0f;
    expected[54] = 0.0f; expected[55] = 1.0f;  expected[56] = 0.0f; // fwd
    expected[57] = 0.0f; expected[58] = 0.0f;  expected[59] = 1.0f; // up
    expected[60] = 0.0f; expected[61] = 0.5f;  expected[62] = 0.0f; // vel
    expected[63] = 0.0f; expected[64] = 0.0f;  expected[65] = 0.0f; // ang_vel
    expected[66] = 0.5f; expected[67] = 1.0f;  expected[68] = 1.0f; expected[69] = 0.0f;
    // Opponent [70..88]
    expected[70] = 0.0f; expected[71] = 0.5f;  expected[72] = 17.0f / 2044.0f;
    expected[73] = 0.0f; expected[74] = -1.0f; expected[75] = 0.0f; // fwd
    expected[76] = 0.0f; expected[77] = 0.0f;  expected[78] = 1.0f; // up
    expected[79] = 0.0f; expected[80] = -0.5f; expected[81] = 0.0f; // vel
    expected[82] = 0.0f; expected[83] = 0.0f;  expected[84] = 0.0f; // ang_vel
    expected[85] = 0.5f; expected[86] = 1.0f;  expected[87] = 1.0f; expected[88] = 0.0f;

    for (uint32_t i = 0; i < 89; ++i) {
        PARITY_CHECK_NEAR(obs_state_a[i], expected[i], kTol);
    }
    // Check Orange car's pad mapping in State A: RocketSim pad 4 -> Orange pad index 30
    for (uint32_t p = 0; p < 34; ++p) {
        const float exp_pad = (p == 30U) ? 0.0f : 1.0f;
        PARITY_CHECK_NEAR(obs_state_a[89U + 17U + p], exp_pad, kTol);
    }

    // 2b (i). Blue_obs(State A) vs Orange_obs(Mirrored(State A))
    build_state_a(sim, stream.get(), true);
    launch_build_obs(
        sim.GetBallState(), sim.GetCarState(), sim.GetArenaState(),
        d_prev_act.data(), nullptr, d_obs.data(),
        1, 2, obs_dim, cfg, stream.get());
    const std::vector<float> obs_mirrored = download_sync(d_obs.data(), 2U * obs_dim, stream.get());
    for (uint32_t i = 0; i < 89; ++i) {
        PARITY_CHECK_NEAR(obs_mirrored[89U + i], obs_state_a[i], kTol);
    }

    // 2b (ii). Same-arena symmetric state (ball at (0,0,511), mirrored cars & symmetric pads 3=0,4=0)
    {
        rocketsim_cuda::BallStatePOD sym_ball{};
        sym_ball.pos = rocketsim_cuda::Vec3(0.0f, 0.0f, 511.0f);
        sym_ball.vel = rocketsim_cuda::Vec3(0.0f, 0.0f, -230.0f);
        sym_ball.ang_vel = rocketsim_cuda::Vec3(0.0f, 0.0f, 1.1f);
        sim.CopyBallStateToDevice(&sym_ball, 0, 1);

        std::vector<rocketsim_cuda::CarStatePOD> sym_cars(2);
        sym_cars[0].team = 0;
        sym_cars[0].pos = rocketsim_cuda::Vec3(512.0f, -1280.0f, 17.0f);
        sym_cars[0].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, kInvSqrt2);
        sym_cars[0].vel = rocketsim_cuda::Vec3(230.0f, 1150.0f, 0.0f);
        sym_cars[0].ang_vel = rocketsim_cuda::Vec3(0.5f, -1.0f, 2.0f);
        sym_cars[0].boost = 75.0f;

        sym_cars[1].team = 1;
        sym_cars[1].pos = rocketsim_cuda::Vec3(-512.0f, 1280.0f, 17.0f);
        sym_cars[1].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, -kInvSqrt2);
        sym_cars[1].vel = rocketsim_cuda::Vec3(-230.0f, -1150.0f, 0.0f);
        sym_cars[1].ang_vel = rocketsim_cuda::Vec3(-0.5f, 1.0f, 2.0f);
        sym_cars[1].boost = 75.0f;
        sim.CopyCarStateToDevice(sym_cars.data(), 0, 2);

        std::vector<uint8_t> sym_pads(constants::MAX_BOOST_PADS, 1);
        sym_pads[3] = 0;
        sym_pads[4] = 0;
        DeviceBuffer<uint8_t> d_sym_pads(constants::MAX_BOOST_PADS);
        upload_async(d_sym_pads.data(), sym_pads, stream.get());
        sim.SetPadStateFromTensor(
            d_sym_pads.data(), constants::MAX_BOOST_PADS, 1,
            nullptr, 0, 1, 1, 0, nullptr);

        launch_build_obs(
            sim.GetBallState(), sim.GetCarState(), sim.GetArenaState(),
            d_prev_act.data(), nullptr, d_obs.data(),
            1, 2, obs_dim, cfg, stream.get());
        const std::vector<float> obs_sym = download_sync(d_obs.data(), 2U * obs_dim, stream.get());
        for (uint32_t i = 0; i < 89; ++i) {
            PARITY_CHECK_NEAR(obs_sym[i], obs_sym[89U + i], kTol);
        }
    }

    // 2c. has_flip polarity across all 4 airborne combinations
    {
        rocketsim_cuda::SimContext sim_flip(2, 2, stream.get());
        std::vector<rocketsim_cuda::CarStatePOD> flip_cars(4);
        for (auto& c : flip_cars) {
            c.is_on_ground = 0;
        }
        flip_cars[0].has_flipped = 0; flip_cars[0].has_double_jumped = 0; flip_cars[0].air_time_since_jump = 0.50f;
        flip_cars[1].has_flipped = 1; flip_cars[1].has_double_jumped = 0; flip_cars[1].air_time_since_jump = 0.50f;
        flip_cars[2].has_flipped = 0; flip_cars[2].has_double_jumped = 1; flip_cars[2].air_time_since_jump = 0.50f;
        flip_cars[3].has_flipped = 0; flip_cars[3].has_double_jumped = 0; flip_cars[3].air_time_since_jump = 1.30f;
        sim_flip.CopyCarStateToDevice(flip_cars.data(), 0, 4);

        DeviceBuffer<float> d_zero_act(4U * 8U);
        d_zero_act.zero_async(stream.get());
        DeviceBuffer<float> d_flip_obs(4U * obs_dim);
        launch_build_obs(
            sim_flip.GetBallState(), sim_flip.GetCarState(), sim_flip.GetArenaState(),
            d_zero_act.data(), nullptr, d_flip_obs.data(),
            2, 2, obs_dim, cfg, stream.get());
        const std::vector<float> flip_obs = download_sync(d_flip_obs.data(), 4U * obs_dim, stream.get());
        const std::array<float, 4> expected_flip{1.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0; c < 4; ++c) {
            PARITY_CHECK_NEAR(flip_obs[c * obs_dim + 51U + 17U], expected_flip[c], kTol);
        }
    }

    // 2d. DefaultObsPadded(max_players=3, cars_per_env=2) -> obs_dim = 165
    {
        ObsConfig pcfg{};
        pcfg.mode = ObsMode::DefaultObsPadded;
        pcfg.max_players = 3;
        pcfg.shuffle_padded = false;
        const uint32_t padded_dim = compute_obs_dim(2, pcfg);
        PARITY_CHECK(padded_dim == 165);

        build_state_a(sim, stream.get(), false);
        DeviceBuffer<float> d_padded_obs(2U * padded_dim);
        launch_build_obs(
            sim.GetBallState(), sim.GetCarState(), sim.GetArenaState(),
            d_prev_act.data(), nullptr, d_padded_obs.data(),
            1, 2, padded_dim, pcfg, stream.get());
        const std::vector<float> padded_det =
            download_sync(d_padded_obs.data(), 2U * padded_dim, stream.get());

        // Self [0..69] matches DefaultObs State A
        for (uint32_t i = 0; i < 70; ++i) {
            PARITY_CHECK_NEAR(padded_det[i], obs_state_a[i], kTol);
        }
        // Ally slots [70..107] all 0.0f
        for (uint32_t i = 70; i < 108; ++i) {
            PARITY_CHECK_NEAR(padded_det[i], 0.0f, kTol);
        }
        // Opponent slot 0 [108..126] matches opponent block [70..88], slots 1 & 2 [127..164] all 0.0f
        for (uint32_t k = 0; k < 19; ++k) {
            PARITY_CHECK_NEAR(padded_det[108U + k], obs_state_a[70U + k], kTol);
        }
        for (uint32_t i = 127; i < 165; ++i) {
            PARITY_CHECK_NEAR(padded_det[i], 0.0f, kTol);
        }

        // shuffle_padded = true: verify set equality across 16 copies
        pcfg.shuffle_padded = true;
        constexpr uint32_t kNumCopies = 16;
        rocketsim_cuda::SimContext sim_shuf(kNumCopies, 2, stream.get());
        std::vector<rocketsim_cuda::CarStatePOD> shuf_cars(kNumCopies * 2U);
        std::vector<rocketsim_cuda::BallStatePOD> shuf_balls(kNumCopies);
        for (uint32_t e = 0; e < kNumCopies; ++e) {
            shuf_balls[e].pos = rocketsim_cuda::Vec3(1024.0f, -2560.0f, 511.0f);
            shuf_cars[e * 2U + 0U].team = 0;
            shuf_cars[e * 2U + 0U].pos = rocketsim_cuda::Vec3(0.0f, -2560.0f, 17.0f);
            shuf_cars[e * 2U + 0U].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, kInvSqrt2);
            shuf_cars[e * 2U + 0U].vel = rocketsim_cuda::Vec3(0.0f, 1150.0f, 0.0f);
            shuf_cars[e * 2U + 0U].boost = 50.0f;

            shuf_cars[e * 2U + 1U].team = 1;
            shuf_cars[e * 2U + 1U].pos = rocketsim_cuda::Vec3(0.0f, 2560.0f, 17.0f);
            shuf_cars[e * 2U + 1U].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, -kInvSqrt2);
            shuf_cars[e * 2U + 1U].vel = rocketsim_cuda::Vec3(0.0f, -1150.0f, 0.0f);
            shuf_cars[e * 2U + 1U].boost = 50.0f;
        }
        sim_shuf.CopyBallStateToDevice(shuf_balls.data(), 0, kNumCopies);
        sim_shuf.CopyCarStateToDevice(shuf_cars.data(), 0, kNumCopies * 2U);

        DeviceBuffer<float> d_shuf_act(kNumCopies * 2U * 8U);
        d_shuf_act.zero_async(stream.get());
        DeviceBuffer<curandStatePhilox4_32_10_t> d_rng(kNumCopies * 2U);
        launch_init_rng(d_rng.data(), kNumCopies * 2U, 777ULL, stream.get());
        DeviceBuffer<float> d_shuf_obs(kNumCopies * 2U * padded_dim);

        launch_build_obs(
            sim_shuf.GetBallState(), sim_shuf.GetCarState(), sim_shuf.GetArenaState(),
            d_shuf_act.data(), d_rng.data(), d_shuf_obs.data(),
            kNumCopies, 2, padded_dim, pcfg, stream.get());
        const std::vector<float> shuf_obs =
            download_sync(d_shuf_obs.data(), kNumCopies * 2U * padded_dim, stream.get());

        uint32_t opp_slot_mask = 0;
        for (uint32_t e = 0; e < kNumCopies; ++e) {
            const float* row = shuf_obs.data() + static_cast<std::size_t>(e * 2U) * padded_dim;
            for (uint32_t i = 70; i < 108; ++i) {
                PARITY_CHECK_NEAR(row[i], 0.0f, kTol);
            }
            int matched_slot = -1;
            int zero_slots = 0;
            for (int slot = 0; slot < 3; ++slot) {
                const float* sptr = row + 108 + slot * 19;
                bool is_zero = true;
                bool matches_opp = true;
                for (int k = 0; k < 19; ++k) {
                    if (std::fabs(sptr[k]) > kTol) is_zero = false;
                    if (std::fabs(sptr[k] - obs_state_a[70U + k]) > kTol) matches_opp = false;
                }
                if (is_zero) ++zero_slots;
                if (matches_opp) {
                    PARITY_CHECK(matched_slot == -1);
                    matched_slot = slot;
                }
            }
            PARITY_CHECK(matched_slot >= 0);
            PARITY_CHECK(zero_slots == 2);
            opp_slot_mask |= (1U << matched_slot);
        }
        PARITY_CHECK(opp_slot_mask > 1U);
    }
}

// =============================================================================
// Test 3: KickoffState, FuzzedKickoffState, RandomState
// =============================================================================
void test_state_setters() {
    // 3a. KickoffState
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 8;
        cfg.cars_per_env = 4;
        cfg.state_setter_mode = StateSetterMode::KickoffState;
        GpuEnvSet env(cfg);

        std::vector<rocketsim_cuda::BallStatePOD> balls(cfg.num_envs);
        std::vector<rocketsim_cuda::CarStatePOD> cars(env.total_cars());
        env.sim_context().CopyBallStateToHost(balls.data(), 0, cfg.num_envs);
        env.sim_context().CopyCarStateToHost(cars.data(), 0, env.total_cars());
        const std::vector<float> obs =
            download_sync(env.obs(), static_cast<std::size_t>(env.total_cars()) * env.obs_dim(), env.stream());
        const std::vector<uint8_t> pads =
            download_sync(env.sim_context().GetArenaState().pad_is_active,
                          static_cast<std::size_t>(cfg.num_envs) * constants::MAX_BOOST_PADS,
                          env.stream());

        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            PARITY_CHECK_NEAR(balls[e].pos.x, 0.0f, kTol);
            PARITY_CHECK_NEAR(balls[e].pos.y, 0.0f, kTol);
            PARITY_CHECK_NEAR(balls[e].pos.z, 93.15f, kTol);
            PARITY_CHECK_NEAR(balls[e].vel.x, 0.0f, kTol);
            PARITY_CHECK_NEAR(balls[e].vel.y, 0.0f, kTol);
            PARITY_CHECK_NEAR(balls[e].vel.z, 0.0f, kTol);
            for (uint32_t p = 0; p < constants::MAX_BOOST_PADS; ++p) {
                PARITY_CHECK(pads[e * constants::MAX_BOOST_PADS + p] == 1U);
            }
        }
        for (uint32_t c = 0; c < env.total_cars(); ++c) {
            PARITY_CHECK(std::isfinite(cars[c].pos.x) && std::isfinite(cars[c].pos.y));
            PARITY_CHECK_NEAR(cars[c].pos.z, 17.0f, kTol);
            PARITY_CHECK(cars[c].is_on_ground == 1U);
            for (uint32_t k = 0; k < 8; ++k) {
                PARITY_CHECK_NEAR(obs[static_cast<std::size_t>(c) * env.obs_dim() + 9U + k], 0.0f, kTol);
            }
        }
    }

    // 3b. FuzzedKickoffState
    {
        GpuEnvSetConfig base_cfg{};
        base_cfg.num_envs = 16;
        base_cfg.cars_per_env = 2;
        base_cfg.seed = 12345ULL;
        base_cfg.state_setter_mode = StateSetterMode::KickoffState;
        GpuEnvSet base_env(base_cfg);

        GpuEnvSetConfig fuzz_cfg = base_cfg;
        fuzz_cfg.state_setter_mode = StateSetterMode::FuzzedKickoffState;
        GpuEnvSet fuzz_a(fuzz_cfg);
        GpuEnvSet fuzz_b(fuzz_cfg);

        GpuEnvSetConfig fuzz_other_cfg = fuzz_cfg;
        fuzz_other_cfg.seed = 99999ULL;
        GpuEnvSet fuzz_c(fuzz_other_cfg);

        const uint32_t total = fuzz_a.total_cars();
        std::vector<rocketsim_cuda::CarStatePOD> c_base(total), c_a(total), c_b(total), c_c(total);
        base_env.sim_context().CopyCarStateToHost(c_base.data(), 0, total);
        fuzz_a.sim_context().CopyCarStateToHost(c_a.data(), 0, total);
        fuzz_b.sim_context().CopyCarStateToHost(c_b.data(), 0, total);
        fuzz_c.sim_context().CopyCarStateToHost(c_c.data(), 0, total);

        const std::vector<float> bt_x = download_sync(fuzz_a.sim_context().GetCarState().pos_bt_x, total, fuzz_a.stream());
        const std::vector<float> bt_y = download_sync(fuzz_a.sim_context().GetCarState().pos_bt_y, total, fuzz_a.stream());
        const std::vector<float> bt_z = download_sync(fuzz_a.sim_context().GetCarState().pos_bt_z, total, fuzz_a.stream());

        bool any_shifted = false;
        bool any_diff_seed = false;
        for (uint32_t c = 0; c < total; ++c) {
            const float dx = std::fabs(c_a[c].pos.x - c_base[c].pos.x);
            const float dy = std::fabs(c_a[c].pos.y - c_base[c].pos.y);
            const float dz = std::fabs(c_a[c].pos.z - c_base[c].pos.z);
            PARITY_CHECK(dx <= 0.1f + 1e-5f);
            PARITY_CHECK(dy <= 0.1f + 1e-5f);
            PARITY_CHECK(dz <= 0.1f + 1e-5f);
            if (dx > 1e-5f || dy > 1e-5f || dz > 1e-5f) {
                any_shifted = true;
            }
            PARITY_CHECK_NEAR(bt_x[c], c_a[c].pos.x * 0.02f, kTol);
            PARITY_CHECK_NEAR(bt_y[c], c_a[c].pos.y * 0.02f, kTol);
            PARITY_CHECK_NEAR(bt_z[c], c_a[c].pos.z * 0.02f, kTol);

            // Deterministic per seed
            PARITY_CHECK(c_a[c].pos.x == c_b[c].pos.x);
            PARITY_CHECK(c_a[c].pos.y == c_b[c].pos.y);
            PARITY_CHECK(c_a[c].pos.z == c_b[c].pos.z);
            if (c_a[c].pos.x != c_c[c].pos.x) {
                any_diff_seed = true;
            }
        }
        PARITY_CHECK(any_shifted);
        PARITY_CHECK(any_diff_seed);
    }

    // 3c. RandomState (air+ground) & cars_on_ground=true
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 64;
        cfg.cars_per_env = 4;
        cfg.seed = 2026ULL;
        cfg.state_setter_mode = StateSetterMode::RandomState;
        cfg.random_state_config = RandomStateConfig{true, true, false};
        GpuEnvSet env(cfg);

        std::vector<rocketsim_cuda::BallStatePOD> balls(cfg.num_envs);
        std::vector<rocketsim_cuda::CarStatePOD> cars(env.total_cars());
        env.sim_context().CopyBallStateToHost(balls.data(), 0, cfg.num_envs);
        env.sim_context().CopyCarStateToHost(cars.data(), 0, env.total_cars());
        const std::vector<float> obs =
            download_sync(env.obs(), static_cast<std::size_t>(env.total_cars()) * env.obs_dim(), env.stream());

        for (float v : obs) {
            PARITY_CHECK(std::isfinite(v));
        }

        bool distinct_balls = false;
        bool saw_air = false;
        bool saw_ground = false;
        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            const auto& b = balls[e];
            PARITY_CHECK(std::isfinite(b.pos.x) && std::isfinite(b.pos.y) && std::isfinite(b.pos.z));
            PARITY_CHECK(std::isfinite(b.vel.x) && std::isfinite(b.vel.y) && std::isfinite(b.vel.z));
            PARITY_CHECK(std::fabs(b.pos.x) <= 3500.0f);
            PARITY_CHECK(std::fabs(b.pos.y) <= 4000.0f);
            PARITY_CHECK(b.pos.z >= 92.75f && b.pos.z <= 1820.0f);
            if (e > 0 && std::fabs(b.pos.x - balls[0].pos.x) > 1e-3f) {
                distinct_balls = true;
            }
        }
        PARITY_CHECK(distinct_balls);

        for (uint32_t c = 0; c < env.total_cars(); ++c) {
            const auto& car = cars[c];
            PARITY_CHECK(std::isfinite(car.pos.x) && std::isfinite(car.pos.y) && std::isfinite(car.pos.z));
            PARITY_CHECK(std::isfinite(car.vel.x) && std::isfinite(car.vel.y) && std::isfinite(car.vel.z));
            PARITY_CHECK(std::fabs(car.pos.x) <= 3500.0f);
            PARITY_CHECK(std::fabs(car.pos.y) <= 4000.0f);
            PARITY_CHECK(car.boost >= 0.0f && car.boost <= 100.0f);
            if (car.is_on_ground != 0) {
                saw_ground = true;
                PARITY_CHECK_NEAR(car.pos.z, 17.0f, kTol);
            } else {
                saw_air = true;
                PARITY_CHECK(car.pos.z >= 150.0f && car.pos.z <= 1820.0f);
            }
            const float qnorm = std::sqrt(
                car.quat.w * car.quat.w + car.quat.x * car.quat.x +
                car.quat.y * car.quat.y + car.quat.z * car.quat.z);
            PARITY_CHECK_NEAR(qnorm, 1.0f, 1e-4f);
        }
        PARITY_CHECK(saw_ground && saw_air);

        // cars_on_ground = true
        cfg.num_envs = 32;
        cfg.cars_per_env = 2;
        cfg.random_state_config = RandomStateConfig{false, false, true};
        GpuEnvSet ground_env(cfg);
        std::vector<rocketsim_cuda::CarStatePOD> gcars(ground_env.total_cars());
        ground_env.sim_context().CopyCarStateToHost(gcars.data(), 0, ground_env.total_cars());
        for (const auto& car : gcars) {
            PARITY_CHECK(car.is_on_ground == 1U);
            PARITY_CHECK_NEAR(car.pos.z, 17.0f, kTol);
            PARITY_CHECK_NEAR(car.vel.x, 0.0f, kTol);
            PARITY_CHECK_NEAR(car.vel.y, 0.0f, kTol);
            PARITY_CHECK_NEAR(car.vel.z, 0.0f, kTol);
            PARITY_CHECK_NEAR(car.ang_vel.x, 0.0f, kTol);
            PARITY_CHECK_NEAR(car.ang_vel.y, 0.0f, kTol);
            PARITY_CHECK_NEAR(car.ang_vel.z, 0.0f, kTol);
        }
    }
}

// =============================================================================
// Test 4: GoalScoreCondition, NoTouchCondition, TimeoutCondition
// =============================================================================
void test_terminal_conditions() {
    // 4a. GoalScoreCondition
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 2;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 8;
        cfg.terminal_config = TerminalConfig{true, false, false, 10.0f, false, 300.0f};
        GpuEnvSet env(cfg);

        std::vector<rocketsim_cuda::BallStatePOD> balls(2);
        balls[0].pos = rocketsim_cuda::Vec3(0.0f, 5250.0f, 200.0f);
        balls[0].vel = rocketsim_cuda::Vec3(0.0f, 0.0f, 0.0f);
        balls[1].pos = rocketsim_cuda::Vec3(0.0f, 0.0f, 93.15f);
        balls[1].vel = rocketsim_cuda::Vec3(0.0f, 0.0f, 0.0f);
        env.sim_context().CopyBallStateToDevice(balls.data(), 0, 2);

        DeviceBuffer<int32_t> d_actions(env.total_cars());
        d_actions.zero_async(env.stream());
        env.step(d_actions.data());

        const auto term = download_sync(env.terminated(), 2, env.stream());
        const auto trunc = download_sync(env.truncated(), 2, env.stream());
        const auto rmask = download_sync(env.reset_mask(), 2, env.stream());
        PARITY_CHECK(term == (std::vector<uint8_t>{1, 0}));
        PARITY_CHECK(trunc == (std::vector<uint8_t>{0, 0}));
        PARITY_CHECK(rmask == (std::vector<uint8_t>{1, 0}));
    }

    // 4b. NoTouchCondition(0.5f) with tick_skip=8 -> truncates at 64 >= 60 ticks, resets on touch
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 1;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 8;
        cfg.terminal_config = TerminalConfig{false, false, true, 0.5f, false, 300.0f};
        GpuEnvSet env(cfg);

        DeviceBuffer<int32_t> d_actions(2);
        d_actions.zero_async(env.stream());

        for (int s = 1; s <= 7; ++s) {
            env.step(d_actions.data(), 8);
            const auto term = download_sync(env.terminated(), 1, env.stream());
            const auto trunc = download_sync(env.truncated(), 1, env.stream());
            const auto rmask = download_sync(env.reset_mask(), 1, env.stream());
            PARITY_CHECK(term[0] == 0U);
            PARITY_CHECK_MSG(trunc[0] == 0U, "Unexpected no-touch truncation at step " << s);
            PARITY_CHECK(rmask[0] == 0U);
        }

        env.step(d_actions.data(), 8); // 64 >= 60 ticks
        {
            const auto term = download_sync(env.terminated(), 1, env.stream());
            const auto trunc = download_sync(env.truncated(), 1, env.stream());
            const auto rmask = download_sync(env.reset_mask(), 1, env.stream());
            PARITY_CHECK(term[0] == 0U);
            PARITY_CHECK(trunc[0] == 1U);
            PARITY_CHECK(rmask[0] == 1U);
        }

        // Verify counter resets on touch
        env.reset();
        for (int s = 1; s <= 6; ++s) {
            env.step(d_actions.data(), 8); // 48 ticks
            PARITY_CHECK(download_sync(env.truncated(), 1, env.stream())[0] == 0U);
        }

        // Force a ball touch during the next 8-tick step
        rocketsim_cuda::BallStatePOD ball{};
        ball.pos = rocketsim_cuda::Vec3(0.0f, 0.0f, 93.15f);
        ball.vel = rocketsim_cuda::Vec3(0.0f, 0.0f, 0.0f);
        env.sim_context().CopyBallStateToDevice(&ball, 0, 1);

        std::vector<rocketsim_cuda::CarStatePOD> cars(2);
        cars[0].team = 0;
        cars[0].pos = rocketsim_cuda::Vec3(0.0f, -165.0f, 17.0f);
        cars[0].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, kInvSqrt2);
        cars[0].vel = rocketsim_cuda::Vec3(0.0f, 2200.0f, 0.0f);
        cars[1].team = 1;
        cars[1].pos = rocketsim_cuda::Vec3(0.0f, 2560.0f, 17.0f);
        cars[1].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, -kInvSqrt2);
        env.sim_context().CopyCarStateToDevice(cars.data(), 0, 2);

        env.step(d_actions.data(), 8);
        PARITY_CHECK(download_sync(env.truncated(), 1, env.stream())[0] == 0U);

        // Move car back away from ball so no further touches occur; needs 8 full steps (64 ticks)
        env.sim_context().CopyBallStateToDevice(&ball, 0, 1);
        cars[0].pos = rocketsim_cuda::Vec3(0.0f, -2560.0f, 17.0f);
        cars[0].vel = rocketsim_cuda::Vec3(0.0f, 0.0f, 0.0f);
        env.sim_context().CopyCarStateToDevice(cars.data(), 0, 2);

        for (int s = 1; s <= 7; ++s) {
            env.step(d_actions.data(), 8);
            PARITY_CHECK_MSG(
                download_sync(env.truncated(), 1, env.stream())[0] == 0U,
                "NoTouch counter did not reset properly on touch (truncated at post-touch step " << s << ")");
        }
        env.step(d_actions.data(), 8);
        PARITY_CHECK(download_sync(env.truncated(), 1, env.stream())[0] == 1U);
    }

    // 4c. TimeoutCondition(0.5f) exact 60 ticks & GoalScoreCondition priority
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 1;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 12;
        cfg.terminal_config = TerminalConfig{true, false, false, 10.0f, true, 0.5f};
        GpuEnvSet env(cfg);

        DeviceBuffer<int32_t> d_actions(2);
        d_actions.zero_async(env.stream());

        for (int s = 1; s <= 4; ++s) {
            env.step(d_actions.data(), 12); // 12, 24, 36, 48
            PARITY_CHECK(download_sync(env.truncated(), 1, env.stream())[0] == 0U);
            PARITY_CHECK(download_sync(env.terminated(), 1, env.stream())[0] == 0U);
        }
        env.step(d_actions.data(), 12); // 60 == round(0.5 * 120)
        PARITY_CHECK(download_sync(env.terminated(), 1, env.stream())[0] == 0U);
        PARITY_CHECK(download_sync(env.truncated(), 1, env.stream())[0] == 1U);
        PARITY_CHECK(download_sync(env.reset_mask(), 1, env.stream())[0] == 1U);

        // Goal + Timeout simultaneously -> terminated=1, truncated=0
        env.reset();
        for (int s = 1; s <= 4; ++s) {
            env.step(d_actions.data(), 12);
        }
        rocketsim_cuda::BallStatePOD goal_ball{};
        goal_ball.pos = rocketsim_cuda::Vec3(0.0f, 5250.0f, 200.0f);
        env.sim_context().CopyBallStateToDevice(&goal_ball, 0, 1);

        env.step(d_actions.data(), 12); // 60 ticks + goal
        PARITY_CHECK(download_sync(env.terminated(), 1, env.stream())[0] == 1U);
        PARITY_CHECK(download_sync(env.truncated(), 1, env.stream())[0] == 0U);
        PARITY_CHECK(download_sync(env.reset_mask(), 1, env.stream())[0] == 1U);
    }
}

// =============================================================================
// Test 5: CommonRewards & ZeroSumReward
// =============================================================================
void test_rewards_and_zero_sum() {
    CudaStream stream;

    // 5a. Direct analytical checks for AlignBallGoal, VelocityBallToGoal, VelocityPlayerToBall, SaveBoost
    {
        rocketsim_cuda::SimContext sim(1, 2, stream.get());
        DeviceEventBuffers ev;
        ev.allocate(1, 2);
        ev.zero_async(stream.get());
        DeviceBuffer<float> d_rewards(2);

        rocketsim_cuda::BallStatePOD ball{};
        ball.pos = rocketsim_cuda::Vec3(0.0f, 0.0f, 93.15f);
        ball.vel = rocketsim_cuda::Vec3(0.0f, 3000.0f, 0.0f);
        sim.CopyBallStateToDevice(&ball, 0, 1);

        std::vector<rocketsim_cuda::CarStatePOD> cars(2);
        cars[0].team = 0;
        cars[0].pos = rocketsim_cuda::Vec3(0.0f, -1000.0f, 17.0f);
        cars[0].vel = rocketsim_cuda::Vec3(0.0f, 1150.0f, 0.0f);
        cars[0].boost = 25.0f;

        cars[1].team = 1;
        cars[1].pos = rocketsim_cuda::Vec3(0.0f, 1000.0f, 17.0f);
        cars[1].vel = rocketsim_cuda::Vec3(0.0f, -1150.0f, 0.0f);
        cars[1].boost = 64.0f;
        sim.CopyCarStateToDevice(cars.data(), 0, 2);

        // AlignBallGoalReward(1, 1) -> ~0.9949677f for Blue
        {
            RewardConfig rcfg{};
            rcfg.align_ball_goal.weight = 1.0f;
            rcfg.align_ball_goal.defense = 1.0f;
            rcfg.align_ball_goal.offense = 1.0f;
            launch_compute_rewards_fused(
                sim.GetArenaState(), sim.GetBallState(), sim.GetCarState(),
                ev.view(), rcfg, 1, 2, d_rewards.data(), stream.get());
            const auto rew = download_sync(d_rewards.data(), 2, stream.get());
            PARITY_CHECK_NEAR(rew[0], 0.9949677f, kTol);
            PARITY_CHECK_NEAR(rew[1], 0.9949677f, kTol);
        }

        // VelocityBallToGoalReward -> ~ +0.499639f Blue, ~ -0.499639f Orange
        {
            RewardConfig rcfg{};
            rcfg.velocity_ball_to_goal.weight = 1.0f;
            launch_compute_rewards_fused(
                sim.GetArenaState(), sim.GetBallState(), sim.GetCarState(),
                ev.view(), rcfg, 1, 2, d_rewards.data(), stream.get());
            const auto rew = download_sync(d_rewards.data(), 2, stream.get());
            const float dz = constants::ORANGE_GOAL_BACK.z - 93.15f;
            const float expected_blue =
                (3000.0f / 6000.0f) * (6000.0f / std::sqrt(6000.0f * 6000.0f + dz * dz));
            PARITY_CHECK_NEAR(rew[0], expected_blue, kTol);
            PARITY_CHECK_NEAR(rew[1], -expected_blue, kTol);
        }

        // VelocityPlayerToBallReward
        {
            RewardConfig rcfg{};
            rcfg.velocity_player_to_ball.weight = 1.0f;
            launch_compute_rewards_fused(
                sim.GetArenaState(), sim.GetBallState(), sim.GetCarState(),
                ev.view(), rcfg, 1, 2, d_rewards.data(), stream.get());
            const auto rew = download_sync(d_rewards.data(), 2, stream.get());
            const float dz = 93.15f - 17.0f;
            const float expected_v2b =
                (1150.0f / 2300.0f) * (1000.0f / std::sqrt(1000.0f * 1000.0f + dz * dz));
            PARITY_CHECK_NEAR(rew[0], expected_v2b, kTol);
            PARITY_CHECK_NEAR(rew[1], expected_v2b, kTol);
        }

        // SaveBoostReward(exponent=0.5f)
        {
            RewardConfig rcfg{};
            rcfg.save_boost.weight = 1.0f;
            rcfg.save_boost.exponent = 0.5f;
            launch_compute_rewards_fused(
                sim.GetArenaState(), sim.GetBallState(), sim.GetCarState(),
                ev.view(), rcfg, 1, 2, d_rewards.data(), stream.get());
            const auto rew = download_sync(d_rewards.data(), 2, stream.get());
            PARITY_CHECK_NEAR(rew[0], 0.5f, kTol);
            PARITY_CHECK_NEAR(rew[1], 0.8f, kTol);
        }
    }

    // 5b. GoalReward, TouchReward (substep touch across tick_skip=8), and EventReward (delta across touch + goal)
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 1;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 8;
        cfg.terminal_config = TerminalConfig{true, false, false, 10.0f, false, 300.0f};
        cfg.reward_config.goal.weight = 10.0f;
        cfg.reward_config.goal.concede_scale = -1.0f;
        GpuEnvSet goal_env(cfg);

        rocketsim_cuda::BallStatePOD goal_ball{};
        goal_ball.pos = rocketsim_cuda::Vec3(0.0f, 5250.0f, 200.0f);
        goal_env.sim_context().CopyBallStateToDevice(&goal_ball, 0, 1);

        DeviceBuffer<int32_t> d_actions(2);
        d_actions.zero_async(goal_env.stream());
        goal_env.step(d_actions.data(), 1);
        const auto rew = download_sync(goal_env.rewards(), 2, goal_env.stream());
        PARITY_CHECK_NEAR(rew[0], 10.0f, kTol);
        PARITY_CHECK_NEAR(rew[1], -10.0f, kTol);
    }

    // TouchReward across tick_skip = 8 (intermediate substep touch)
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 1;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 8;
        cfg.reward_config.touch.weight = 3.0f;
        GpuEnvSet env(cfg);

        rocketsim_cuda::BallStatePOD ball{};
        ball.pos = rocketsim_cuda::Vec3(0.0f, 0.0f, 93.15f);
        env.sim_context().CopyBallStateToDevice(&ball, 0, 1);

        std::vector<rocketsim_cuda::CarStatePOD> cars(2);
        cars[0].team = 0;
        cars[0].pos = rocketsim_cuda::Vec3(0.0f, -165.0f, 17.0f);
        cars[0].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, kInvSqrt2);
        cars[0].vel = rocketsim_cuda::Vec3(0.0f, 2200.0f, 0.0f);
        cars[1].team = 1;
        cars[1].pos = rocketsim_cuda::Vec3(0.0f, 2560.0f, 17.0f);
        cars[1].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, -kInvSqrt2);
        env.sim_context().CopyCarStateToDevice(cars.data(), 0, 2);

        DeviceBuffer<int32_t> d_actions(2);
        d_actions.zero_async(env.stream());
        env.step(d_actions.data(), 8);

        const auto rew = download_sync(env.rewards(), 2, env.stream());
        PARITY_CHECK_NEAR(rew[0], 3.0f, kTol);
        PARITY_CHECK_NEAR(rew[1], 0.0f, kTol);
    }

    // EventReward by uint32_t delta across touch + goal
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 1;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 8;
        cfg.reward_config.event.weight = 1.0f;
        cfg.reward_config.event.touch_w = 2.0f;
        cfg.reward_config.event.goal_w = 5.0f;
        GpuEnvSet env(cfg);

        rocketsim_cuda::BallStatePOD ball{};
        ball.pos = rocketsim_cuda::Vec3(0.0f, 5110.0f, 93.15f);
        env.sim_context().CopyBallStateToDevice(&ball, 0, 1);

        std::vector<rocketsim_cuda::CarStatePOD> cars(2);
        cars[0].team = 0;
        cars[0].pos = rocketsim_cuda::Vec3(0.0f, 4950.0f, 17.0f);
        cars[0].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, kInvSqrt2);
        cars[0].vel = rocketsim_cuda::Vec3(0.0f, 2200.0f, 0.0f);
        cars[1].team = 1;
        cars[1].pos = rocketsim_cuda::Vec3(0.0f, -2560.0f, 17.0f);
        cars[1].quat = rocketsim_cuda::Quat(kInvSqrt2, 0.0f, 0.0f, -kInvSqrt2);
        env.sim_context().CopyCarStateToDevice(cars.data(), 0, 2);

        const auto pre_touches = download_sync(
            env.sim_context().GetGameEventCarEvents().total_touches, 2, env.stream());
        const auto pre_goals = download_sync(
            env.sim_context().GetGameEventCarEvents().total_goals, 2, env.stream());

        DeviceBuffer<int32_t> d_actions(2);
        d_actions.zero_async(env.stream());
        env.step(d_actions.data(), 8);

        const auto post_touches = download_sync(
            env.sim_context().GetGameEventCarEvents().total_touches, 2, env.stream());
        const auto post_goals = download_sync(
            env.sim_context().GetGameEventCarEvents().total_goals, 2, env.stream());
        const auto rew = download_sync(env.rewards(), 2, env.stream());

        const uint32_t dt0 = post_touches[0] - pre_touches[0];
        const uint32_t dg0 = post_goals[0] - pre_goals[0];
        PARITY_CHECK(dt0 >= 1U);
        PARITY_CHECK(dg0 == 1U);
        PARITY_CHECK_NEAR(rew[0], 2.0f * static_cast<float>(dt0) + 5.0f * static_cast<float>(dg0), kTol);
        PARITY_CHECK_NEAR(rew[1], 0.0f, kTol);
    }

    // 5c. ZeroSumReward(team_spirit=0.5f, opponent_scale=1.0f) in 2v2
    {
        rocketsim_cuda::SimContext sim(1, 4, stream.get());
        DeviceEventBuffers ev;
        ev.allocate(1, 4);
        ev.zero_async(stream.get());
        DeviceBuffer<float> d_rewards(4);

        rocketsim_cuda::BallStatePOD ball{};
        ball.pos = rocketsim_cuda::Vec3(0.0f, 0.0f, 93.15f);
        sim.CopyBallStateToDevice(&ball, 0, 1);

        std::vector<rocketsim_cuda::CarStatePOD> cars(4);
        // Car 0, 2 = Blue; Car 1, 3 = Orange
        cars[0].team = 0; cars[0].pos = rocketsim_cuda::Vec3(0.0f, -1000.0f, 93.15f); cars[0].vel = rocketsim_cuda::Vec3(0.0f, 2300.0f, 0.0f);
        cars[1].team = 1; cars[1].pos = rocketsim_cuda::Vec3(0.0f,  1000.0f, 93.15f); cars[1].vel = rocketsim_cuda::Vec3(0.0f, -1150.0f, 0.0f);
        cars[2].team = 0; cars[2].pos = rocketsim_cuda::Vec3(-1000.0f, 0.0f, 93.15f); cars[2].vel = rocketsim_cuda::Vec3(575.0f, 0.0f, 0.0f);
        cars[3].team = 1; cars[3].pos = rocketsim_cuda::Vec3(1000.0f,  0.0f, 93.15f); cars[3].vel = rocketsim_cuda::Vec3(1150.0f, 0.0f, 0.0f);
        sim.CopyCarStateToDevice(cars.data(), 0, 4);

        RewardConfig rcfg{};
        rcfg.velocity_player_to_ball.weight = 1.0f;
        rcfg.velocity_player_to_ball.zero_sum = ZeroSumTermConfig{true, 0.5f, 1.0f};
        launch_compute_rewards_fused(
            sim.GetArenaState(), sim.GetBallState(), sim.GetCarState(),
            ev.view(), rcfg, 1, 4, d_rewards.data(), stream.get());
        const auto rew = download_sync(d_rewards.data(), 4, stream.get());

        // Expected raw: c0 = +1.0, c1 = +0.5, c2 = +0.25, c3 = -0.5
        // Blue avg = 0.625, Orange avg = 0.0
        const std::array<float, 4> raw{1.0f, 0.5f, 0.25f, -0.5f};
        const float avg_b = 0.5f * (raw[0] + raw[2]);
        const float avg_o = 0.5f * (raw[1] + raw[3]);
        const std::array<float, 4> exp_zs{
            raw[0] * 0.5f + avg_b * 0.5f - avg_o,
            raw[1] * 0.5f + avg_o * 0.5f - avg_b,
            raw[2] * 0.5f + avg_b * 0.5f - avg_o,
            raw[3] * 0.5f + avg_o * 0.5f - avg_b
        };
        float sum = 0.0f;
        for (int c = 0; c < 4; ++c) {
            PARITY_CHECK_NEAR(rew[c], exp_zs[c], kTol);
            sum += rew[c];
        }
        PARITY_CHECK_NEAR(sum, 0.0f, kTol);
    }
}

// =============================================================================
// Test 6: reset_masked Isolation, Pointer Stability, and No NaN/Inf
// =============================================================================
void test_reset_masked_isolation_and_stability() {
    // 6a. reset_masked isolation
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 4;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 8;
        cfg.state_setter_mode = StateSetterMode::KickoffState;
        cfg.terminal_config = TerminalConfig{true, false, false, 10.0f, false, 300.0f};
        cfg.reward_config.goal.weight = 10.0f;
        cfg.reward_config.goal.concede_scale = -1.0f;
        GpuEnvSet env(cfg);

        std::vector<rocketsim_cuda::BallStatePOD> balls(4);
        balls[0].pos = rocketsim_cuda::Vec3(0.0f, 5250.0f, 200.0f); // env 0 in Orange net
        for (int e = 1; e < 4; ++e) {
            balls[e].pos = rocketsim_cuda::Vec3(0.0f, 0.0f, 93.15f);
        }
        env.sim_context().CopyBallStateToDevice(balls.data(), 0, 4);

        // Use action 23 ({1, 1, 0, 1, 0, 0, 1, 1}) so prevAction is non-zero
        std::vector<int32_t> host_actions(env.total_cars(), 23);
        DeviceBuffer<int32_t> d_actions(env.total_cars());
        upload_async(d_actions.data(), host_actions, env.stream());

        env.step(d_actions.data());

        const auto pre_term = download_sync(env.terminated(), 4, env.stream());
        const auto pre_trunc = download_sync(env.truncated(), 4, env.stream());
        const auto pre_rmask = download_sync(env.reset_mask(), 4, env.stream());
        const auto pre_rew = download_sync(env.rewards(), 8, env.stream());
        const auto pre_obs = download_sync(env.obs(), 8U * env.obs_dim(), env.stream());

        PARITY_CHECK(pre_term == (std::vector<uint8_t>{1, 0, 0, 0}));
        PARITY_CHECK(pre_trunc == (std::vector<uint8_t>{0, 0, 0, 0}));
        PARITY_CHECK(pre_rmask == (std::vector<uint8_t>{1, 0, 0, 0}));
        PARITY_CHECK_NEAR(pre_rew[0], 10.0f, kTol);
        PARITY_CHECK_NEAR(pre_rew[1], -10.0f, kTol);
        for (int c = 2; c < 8; ++c) {
            PARITY_CHECK_NEAR(pre_rew[c], 0.0f, kTol);
        }

        // Now reset_masked: rewards/terminated/truncated MUST stay intact while env 0 obs resets
        env.reset_masked();

        const auto post_term = download_sync(env.terminated(), 4, env.stream());
        const auto post_trunc = download_sync(env.truncated(), 4, env.stream());
        const auto post_rew = download_sync(env.rewards(), 8, env.stream());
        const auto post_obs = download_sync(env.obs(), 8U * env.obs_dim(), env.stream());

        PARITY_CHECK(post_term == pre_term);
        PARITY_CHECK(post_trunc == pre_trunc);
        for (int c = 0; c < 8; ++c) {
            PARITY_CHECK_NEAR(post_rew[c], pre_rew[c], kTol);
        }

        // Env 0 (cars 0, 1) obs must reflect kickoff ball (0, 0, 93.15/2044) and prevAction == 0
        for (uint32_t c = 0; c < 2; ++c) {
            const float* row = post_obs.data() + static_cast<std::size_t>(c) * env.obs_dim();
            PARITY_CHECK_NEAR(row[0], 0.0f, kTol);
            PARITY_CHECK_NEAR(row[1], 0.0f, kTol);
            PARITY_CHECK_NEAR(row[2], 93.15f / constants::CEILING_Z, kTol);
            for (uint32_t k = 0; k < 8; ++k) {
                PARITY_CHECK_NEAR(row[9U + k], 0.0f, kTol);
            }
        }
        // Envs 1..3 (cars 2..7) obs must remain bit-identical to pre_obs (including non-zero prevAction)
        for (uint32_t i = 2U * env.obs_dim(); i < 8U * env.obs_dim(); ++i) {
            PARITY_CHECK(post_obs[i] == pre_obs[i]);
        }
        PARITY_CHECK_NEAR(post_obs[2U * env.obs_dim() + 9U], 1.0f, kTol);
    }

    // 6b. 100 steps of step_and_reset with RandomState + all rewards + pointer stability + zero NaN/Inf
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 64;
        cfg.cars_per_env = 4;
        cfg.default_tick_skip = 8;
        cfg.seed = 424242ULL;
        cfg.state_setter_mode = StateSetterMode::RandomState;
        cfg.random_state_config = RandomStateConfig{true, true, false};
        cfg.terminal_config = TerminalConfig{true, false, true, 2.0f, true, 10.0f};
        cfg.reward_config.goal = GoalRewardConfig{10.0f, -1.0f, {true, 0.5f, 1.0f}};
        cfg.reward_config.touch = TouchRewardConfig{1.0f, {false, 0.0f, 1.0f}};
        cfg.reward_config.event = EventRewardConfig{1.0f, 0.5f, 1.0f, 1.0f, 2.0f, 0.5f, {false, 0.0f, 1.0f}};
        cfg.reward_config.velocity_ball_to_goal = VelocityBallToGoalRewardConfig{0.5f, false, {true, 0.5f, 1.0f}};
        cfg.reward_config.velocity_player_to_ball = VelocityPlayerToBallRewardConfig{0.2f, {false, 0.0f, 1.0f}};
        cfg.reward_config.align_ball_goal = AlignBallGoalRewardConfig{0.1f, 1.0f, 1.0f, {false, 0.0f, 1.0f}};
        cfg.reward_config.save_boost = SaveBoostRewardConfig{0.1f, 0.5f, {false, 0.0f, 1.0f}};

        GpuEnvSet env(cfg);

        const float* const ptr_obs = env.obs();
        const uint8_t* const ptr_masks = env.action_masks();
        const float* const ptr_parsed = env.parsed_actions();
        const float* const ptr_rewards = env.rewards();
        const uint8_t* const ptr_term = env.terminated();
        const uint8_t* const ptr_trunc = env.truncated();
        const uint8_t* const ptr_rmask = env.reset_mask();

        DeviceBuffer<int32_t> d_actions(env.total_cars());
        for (uint32_t step = 0; step < 100; ++step) {
            launch_fill_step_actions(d_actions.data(), env.total_cars(), step, env.stream());
            env.step_and_reset(d_actions.data());
        }

        PARITY_CHECK(env.obs() == ptr_obs);
        PARITY_CHECK(env.action_masks() == ptr_masks);
        PARITY_CHECK(env.parsed_actions() == ptr_parsed);
        PARITY_CHECK(env.rewards() == ptr_rewards);
        PARITY_CHECK(env.terminated() == ptr_term);
        PARITY_CHECK(env.truncated() == ptr_trunc);
        PARITY_CHECK(env.reset_mask() == ptr_rmask);

        const std::vector<float> final_obs = download_sync(
            env.obs(), static_cast<std::size_t>(env.total_cars()) * env.obs_dim(), env.stream());
        const std::vector<float> final_rew = download_sync(
            env.rewards(), env.total_cars(), env.stream());

        for (float v : final_obs) {
            PARITY_CHECK(std::isfinite(v));
        }
        for (float v : final_rew) {
            PARITY_CHECK(std::isfinite(v));
        }
    }
}

// =============================================================================
// Test 7: CUDA Graph step_and_reset Equivalence
// =============================================================================
template <typename T>
void check_bit_identical(
    const std::vector<T>& actual,
    const std::vector<T>& expected,
    const char* label,
    uint32_t step)
{
    PARITY_CHECK_MSG(
        actual.size() == expected.size(),
        label << " size mismatch at step " << step
              << ": actual=" << actual.size() << " expected=" << expected.size());
    if (!actual.empty()) {
        const int cmp = std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T));
        if (cmp != 0) {
            for (std::size_t i = 0; i < actual.size(); ++i) {
                if (std::memcmp(&actual[i], &expected[i], sizeof(T)) != 0) {
                    std::ostringstream oss;
                    oss << label << " bit-parity mismatch at step " << step
                        << " index " << i;
                    fail_with(oss.str(), __FILE__, __LINE__);
                }
            }
        }
    }
}

template <typename FieldT>
bool field_bit_equal(const FieldT& a, const FieldT& b) {
    return std::memcmp(&a, &b, sizeof(FieldT)) == 0;
}

void check_vec3_bit_identical(
    const rocketsim_cuda::Vec3& a,
    const rocketsim_cuda::Vec3& b,
    const char* label,
    uint32_t step,
    std::size_t idx)
{
    PARITY_CHECK(std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z));
    PARITY_CHECK_MSG(
        field_bit_equal(a.x, b.x) && field_bit_equal(a.y, b.y) && field_bit_equal(a.z, b.z),
        label << " bit-parity mismatch at step " << step << " index " << idx);
}

void check_quat_bit_identical(
    const rocketsim_cuda::Quat& a,
    const rocketsim_cuda::Quat& b,
    const char* label,
    uint32_t step,
    std::size_t idx)
{
    PARITY_CHECK(std::isfinite(a.w) && std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z));
    PARITY_CHECK_MSG(
        field_bit_equal(a.w, b.w) && field_bit_equal(a.x, b.x) &&
        field_bit_equal(a.y, b.y) && field_bit_equal(a.z, b.z),
        label << " bit-parity mismatch at step " << step << " index " << idx);
}

void check_balls_bit_identical(
    const std::vector<rocketsim_cuda::BallStatePOD>& actual,
    const std::vector<rocketsim_cuda::BallStatePOD>& expected,
    uint32_t step)
{
    PARITY_CHECK(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check_vec3_bit_identical(actual[i].pos, expected[i].pos, "ball.pos", step, i);
        check_vec3_bit_identical(actual[i].vel, expected[i].vel, "ball.vel", step, i);
        check_quat_bit_identical(actual[i].quat, expected[i].quat, "ball.quat", step, i);
        check_vec3_bit_identical(actual[i].ang_vel, expected[i].ang_vel, "ball.ang_vel", step, i);
    }
}

void check_cars_bit_identical(
    const std::vector<rocketsim_cuda::CarStatePOD>& actual,
    const std::vector<rocketsim_cuda::CarStatePOD>& expected,
    uint32_t step)
{
    PARITY_CHECK(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto& a = actual[i];
        const auto& b = expected[i];
        check_vec3_bit_identical(a.pos, b.pos, "car.pos", step, i);
        check_vec3_bit_identical(a.vel, b.vel, "car.vel", step, i);
        check_quat_bit_identical(a.quat, b.quat, "car.quat", step, i);
        check_vec3_bit_identical(a.ang_vel, b.ang_vel, "car.ang_vel", step, i);
        PARITY_CHECK(std::isfinite(a.boost) && field_bit_equal(a.boost, b.boost));
        PARITY_CHECK(a.is_on_ground == b.is_on_ground);
        PARITY_CHECK(a.has_jumped == b.has_jumped);
        PARITY_CHECK(a.has_double_jumped == b.has_double_jumped);
        PARITY_CHECK(a.has_flipped == b.has_flipped);
        PARITY_CHECK(a.is_demoed == b.is_demoed);
        PARITY_CHECK(a.is_supersonic == b.is_supersonic);
        PARITY_CHECK(std::isfinite(a.demo_respawn_timer) && field_bit_equal(a.demo_respawn_timer, b.demo_respawn_timer));
        PARITY_CHECK(a.ball_touched == b.ball_touched);
        PARITY_CHECK(a.team == b.team);
        PARITY_CHECK(a.hitbox_type == b.hitbox_type);
        PARITY_CHECK(field_bit_equal(a.wheels_with_contact, b.wheels_with_contact));
        PARITY_CHECK(field_bit_equal(a.suspension_lengths, b.suspension_lengths));
        PARITY_CHECK(a.is_boosting == b.is_boosting);
        PARITY_CHECK(field_bit_equal(a.boosting_time, b.boosting_time));
        PARITY_CHECK(field_bit_equal(a.handbrake_val, b.handbrake_val));
        PARITY_CHECK(a.is_jumping == b.is_jumping);
        PARITY_CHECK(field_bit_equal(a.jump_time, b.jump_time));
        PARITY_CHECK(field_bit_equal(a.air_time_since_jump, b.air_time_since_jump));
        PARITY_CHECK(field_bit_equal(a.flip_time, b.flip_time));
        PARITY_CHECK(a.is_flipping == b.is_flipping);
        PARITY_CHECK(field_bit_equal(a.last_controls.throttle, b.last_controls.throttle));
        PARITY_CHECK(field_bit_equal(a.last_controls.steer, b.last_controls.steer));
        PARITY_CHECK(field_bit_equal(a.last_controls.pitch, b.last_controls.pitch));
        PARITY_CHECK(field_bit_equal(a.last_controls.yaw, b.last_controls.yaw));
        PARITY_CHECK(field_bit_equal(a.last_controls.roll, b.last_controls.roll));
        PARITY_CHECK(a.last_controls.boost == b.last_controls.boost);
        PARITY_CHECK(a.last_controls.jump == b.last_controls.jump);
        PARITY_CHECK(a.last_controls.handbrake == b.last_controls.handbrake);
        PARITY_CHECK(field_bit_equal(a.time_since_boosted, b.time_since_boosted));
        PARITY_CHECK(field_bit_equal(a.air_time, b.air_time));
        check_vec3_bit_identical(a.flip_rel_torque, b.flip_rel_torque, "car.flip_rel_torque", step, i);
        PARITY_CHECK(a.is_auto_flipping == b.is_auto_flipping);
        PARITY_CHECK(field_bit_equal(a.auto_flip_timer, b.auto_flip_timer));
        PARITY_CHECK(field_bit_equal(a.auto_flip_torque_scale, b.auto_flip_torque_scale));
        PARITY_CHECK(field_bit_equal(a.supersonic_time, b.supersonic_time));
        PARITY_CHECK(a.world_contact_has_contact == b.world_contact_has_contact);
        check_vec3_bit_identical(a.world_contact_normal, b.world_contact_normal, "car.world_contact_normal", step, i);
        PARITY_CHECK(a.car_contact_other_car_id == b.car_contact_other_car_id);
        PARITY_CHECK(field_bit_equal(a.car_contact_cooldown_timer, b.car_contact_cooldown_timer));
        PARITY_CHECK(a.ball_hit_is_valid == b.ball_hit_is_valid);
        check_vec3_bit_identical(a.ball_hit_rel_pos, b.ball_hit_rel_pos, "car.ball_hit_rel_pos", step, i);
        check_vec3_bit_identical(a.ball_hit_extra_hit_force, b.ball_hit_extra_hit_force, "car.ball_hit_extra_hit_force", step, i);
        PARITY_CHECK(a.ball_hit_tick_count == b.ball_hit_tick_count);
    }
}

void verify_env_bit_parity(GpuEnvSet& graphed, GpuEnvSet& eager, uint32_t step, bool* out_any_reset = nullptr) {
    const std::size_t obs_count = static_cast<std::size_t>(eager.total_cars()) * eager.obs_dim();
    const std::size_t mask_count = static_cast<std::size_t>(eager.total_cars()) * eager.num_actions();

    const auto g_obs = download_sync(graphed.obs(), obs_count, graphed.stream());
    const auto e_obs = download_sync(eager.obs(), obs_count, eager.stream());
    for (float v : g_obs) {
        PARITY_CHECK(std::isfinite(v));
    }
    check_bit_identical(g_obs, e_obs, "obs", step);

    const auto g_masks = download_sync(graphed.action_masks(), mask_count, graphed.stream());
    const auto e_masks = download_sync(eager.action_masks(), mask_count, eager.stream());
    check_bit_identical(g_masks, e_masks, "action_masks", step);

    const auto g_parsed = download_sync(
        graphed.parsed_actions(), static_cast<std::size_t>(eager.total_cars()) * 8U, graphed.stream());
    const auto e_parsed = download_sync(
        eager.parsed_actions(), static_cast<std::size_t>(eager.total_cars()) * 8U, eager.stream());
    for (float v : g_parsed) {
        PARITY_CHECK(std::isfinite(v));
    }
    check_bit_identical(g_parsed, e_parsed, "parsed_actions", step);

    const auto g_rew = download_sync(graphed.rewards(), eager.total_cars(), graphed.stream());
    const auto e_rew = download_sync(eager.rewards(), eager.total_cars(), eager.stream());
    for (float v : g_rew) {
        PARITY_CHECK(std::isfinite(v));
    }
    check_bit_identical(g_rew, e_rew, "rewards", step);

    const auto g_term = download_sync(graphed.terminated(), eager.num_envs(), graphed.stream());
    const auto e_term = download_sync(eager.terminated(), eager.num_envs(), eager.stream());
    check_bit_identical(g_term, e_term, "terminated", step);

    const auto g_trunc = download_sync(graphed.truncated(), eager.num_envs(), graphed.stream());
    const auto e_trunc = download_sync(eager.truncated(), eager.num_envs(), eager.stream());
    check_bit_identical(g_trunc, e_trunc, "truncated", step);

    const auto g_rmask = download_sync(graphed.reset_mask(), eager.num_envs(), graphed.stream());
    const auto e_rmask = download_sync(eager.reset_mask(), eager.num_envs(), eager.stream());
    check_bit_identical(g_rmask, e_rmask, "reset_mask", step);

    if (out_any_reset != nullptr) {
        for (uint8_t m : g_rmask) {
            if (m != 0U) {
                *out_any_reset = true;
                break;
            }
        }
    }

    const auto g_dt = download_sync(graphed.delta_touches(), eager.total_cars(), graphed.stream());
    const auto e_dt = download_sync(eager.delta_touches(), eager.total_cars(), eager.stream());
    check_bit_identical(g_dt, e_dt, "delta_touches", step);

    const auto g_dg = download_sync(graphed.delta_goals(), eager.total_cars(), graphed.stream());
    const auto e_dg = download_sync(eager.delta_goals(), eager.total_cars(), eager.stream());
    check_bit_identical(g_dg, e_dg, "delta_goals", step);

    std::vector<rocketsim_cuda::BallStatePOD> g_balls(eager.num_envs()), e_balls(eager.num_envs());
    graphed.sim_context().CopyBallStateToHost(g_balls.data(), 0, eager.num_envs());
    eager.sim_context().CopyBallStateToHost(e_balls.data(), 0, eager.num_envs());
    check_balls_bit_identical(g_balls, e_balls, step);

    std::vector<rocketsim_cuda::CarStatePOD> g_cars(eager.total_cars()), e_cars(eager.total_cars());
    graphed.sim_context().CopyCarStateToHost(g_cars.data(), 0, eager.total_cars());
    eager.sim_context().CopyCarStateToHost(e_cars.data(), 0, eager.total_cars());
    check_cars_bit_identical(g_cars, e_cars, step);
}

void test_cuda_graph_step_and_reset_equivalence() {
    // 7a. DefaultObs + RandomState + all rewards + cache-key re-capture (action pointer & tick_skip) + resets
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 32;
        cfg.cars_per_env = 4;
        cfg.default_tick_skip = 8;
        cfg.seed = 1337ULL;
        cfg.obs_config.mode = ObsMode::DefaultObs;
        cfg.state_setter_mode = StateSetterMode::RandomState;
        cfg.random_state_config = RandomStateConfig{true, true, false};
        cfg.terminal_config = TerminalConfig{true, false, true, 0.5f, true, 1.0f};
        cfg.reward_config.goal = GoalRewardConfig{10.0f, -1.0f, {true, 0.5f, 1.0f}};
        cfg.reward_config.touch = TouchRewardConfig{1.0f, {false, 0.0f, 1.0f}};
        cfg.reward_config.event = EventRewardConfig{1.0f, 0.5f, 1.0f, 1.0f, 2.0f, 0.5f, {false, 0.0f, 1.0f}};
        cfg.reward_config.velocity_ball_to_goal = VelocityBallToGoalRewardConfig{0.5f, false, {true, 0.5f, 1.0f}};
        cfg.reward_config.velocity_player_to_ball = VelocityPlayerToBallRewardConfig{0.2f, {false, 0.0f, 1.0f}};
        cfg.reward_config.align_ball_goal = AlignBallGoalRewardConfig{0.1f, 1.0f, 1.0f, {false, 0.0f, 1.0f}};
        cfg.reward_config.save_boost = SaveBoostRewardConfig{0.1f, 0.5f, {false, 0.0f, 1.0f}};

        GpuEnvSet eager_env(cfg);
        GpuEnvSet graphed_env(cfg);

        DeviceBuffer<int32_t> d_actions_eager(eager_env.total_cars());
        DeviceBuffer<int32_t> d_actions_g1(graphed_env.total_cars());
        DeviceBuffer<int32_t> d_actions_g2(graphed_env.total_cars());

        verify_env_bit_parity(graphed_env, eager_env, 0);

        bool any_reset = false;
        for (uint32_t step = 1; step <= 24; ++step) {
            const uint32_t tick_skip = (step >= 18U) ? 4U : 0U;
            DeviceBuffer<int32_t>& d_actions_g = (step >= 12U) ? d_actions_g2 : d_actions_g1;

            launch_fill_step_actions(d_actions_eager.data(), eager_env.total_cars(), step, eager_env.stream());
            launch_fill_step_actions(d_actions_g.data(), graphed_env.total_cars(), step, graphed_env.stream());

            eager_env.step_and_reset(d_actions_eager.data(), tick_skip);
            graphed_env.step_and_reset_graphed(d_actions_g.data(), tick_skip);

            verify_env_bit_parity(graphed_env, eager_env, step, &any_reset);
        }
        PARITY_CHECK(any_reset);

        // Verify explicit invalidate + reset + move-construct / move-assign preserve parity
        eager_env.reset();
        graphed_env.invalidate_cuda_graph();
        graphed_env.reset();
        verify_env_bit_parity(graphed_env, eager_env, 25);

        GpuEnvSet moved_env(std::move(graphed_env));
        for (uint32_t step = 26; step <= 29; ++step) {
            launch_fill_step_actions(d_actions_eager.data(), eager_env.total_cars(), step, eager_env.stream());
            launch_fill_step_actions(d_actions_g2.data(), moved_env.total_cars(), step, moved_env.stream());

            eager_env.step_and_reset(d_actions_eager.data());
            moved_env.step_and_reset_graphed(d_actions_g2.data());
            verify_env_bit_parity(moved_env, eager_env, step);
        }

        GpuEnvSet assigned_env(cfg);
        launch_fill_step_actions(d_actions_g1.data(), assigned_env.total_cars(), 1, assigned_env.stream());
        assigned_env.step_and_reset_graphed(d_actions_g1.data());
        assigned_env = std::move(moved_env);
        for (uint32_t step = 30; step <= 32; ++step) {
            launch_fill_step_actions(d_actions_eager.data(), eager_env.total_cars(), step, eager_env.stream());
            launch_fill_step_actions(d_actions_g2.data(), assigned_env.total_cars(), step, assigned_env.stream());

            eager_env.step_and_reset(d_actions_eager.data());
            assigned_env.step_and_reset_graphed(d_actions_g2.data());
            verify_env_bit_parity(assigned_env, eager_env, step);
        }
    }

    // 7b. DefaultObsPadded + shuffle_padded=true RNG advancement parity
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 16;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 8;
        cfg.seed = 98765ULL;
        cfg.obs_config.mode = ObsMode::DefaultObsPadded;
        cfg.obs_config.max_players = 3;
        cfg.obs_config.shuffle_padded = true;
        cfg.state_setter_mode = StateSetterMode::RandomState;
        cfg.random_state_config = RandomStateConfig{true, true, false};
        cfg.terminal_config = TerminalConfig{true, false, false, 10.0f, true, 0.5f};

        GpuEnvSet eager_env(cfg);
        GpuEnvSet graphed_env(cfg);

        DeviceBuffer<int32_t> d_actions_eager(eager_env.total_cars());
        DeviceBuffer<int32_t> d_actions_graphed(graphed_env.total_cars());

        verify_env_bit_parity(graphed_env, eager_env, 100);

        bool any_reset = false;
        for (uint32_t step = 101; step <= 116; ++step) {
            launch_fill_step_actions(d_actions_eager.data(), eager_env.total_cars(), step, eager_env.stream());
            launch_fill_step_actions(d_actions_graphed.data(), graphed_env.total_cars(), step, graphed_env.stream());

            eager_env.step_and_reset(d_actions_eager.data());
            graphed_env.step_and_reset_graphed(d_actions_graphed.data());
            verify_env_bit_parity(graphed_env, eager_env, step, &any_reset);
        }
        PARITY_CHECK(any_reset);
    }
}

struct TestCase {
    const char* name;
    void (*fn)();
};

} // namespace

int main() {
    const std::array<TestCase, 7> tests{{
        {"Test 1: DefaultAction 90x8 & Masking", test_default_action_and_masks},
        {"Test 2: DefaultObs & DefaultObsPadded", test_default_obs_and_padded},
        {"Test 3: KickoffState, FuzzedKickoffState, RandomState", test_state_setters},
        {"Test 4: GoalScoreCondition, NoTouchCondition, TimeoutCondition", test_terminal_conditions},
        {"Test 5: CommonRewards & ZeroSumReward", test_rewards_and_zero_sum},
        {"Test 6: reset_masked Isolation, Pointer Stability, No NaN/Inf", test_reset_masked_isolation_and_stability},
        {"Test 7: CUDA Graph step_and_reset Equivalence", test_cuda_graph_step_and_reset_equivalence}
    }};

    uint32_t passed = 0;
    uint32_t failed = 0;

    for (const auto& t : tests) {
        try {
            t.fn();
            std::cout << "[PASS] " << t.name << "\n";
            ++passed;
        } catch (const std::exception& ex) {
            std::cerr << "[FAIL] " << t.name << "\n  " << ex.what() << "\n";
            ++failed;
        } catch (...) {
            std::cerr << "[FAIL] " << t.name << "\n  Unknown exception\n";
            ++failed;
        }
    }

    std::cout << "Parity Summary: " << passed << " passed, " << failed << " failed.\n";
    return (failed == 0U) ? 0 : 1;
}
