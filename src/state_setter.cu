#include "gigalearn_cuda/state_setter.cuh"

#include <rocketsim_cuda/math/quat.cuh>

#include <cmath>
#include <stdexcept>

namespace gigalearn_cuda {

namespace {

inline constexpr float kFuzzPosRange = 0.1f;
inline constexpr float kRandomXMax = 3500.0f;
inline constexpr float kRandomYMax = 4000.0f;
inline constexpr float kRandomZMax = 1820.0f;
inline constexpr float kRandomBallZMin = 92.75f;
inline constexpr float kRandomCarZMin = 150.0f;
inline constexpr float kRandomBallMaxSpeed = 4000.0f;
inline constexpr float kRandomBallMaxAngVel = 4.0f;
inline constexpr float kCarRestZ = 17.0f;
inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kUuToBt = 0.02f;

__device__ __forceinline__ float rand_float(
    curandStatePhilox4_32_10_t& rng,
    float min_val,
    float max_val)
{
    return min_val + (max_val - min_val) * curand_uniform(&rng);
}

__device__ __forceinline__ Float3 rand_unit_vec(curandStatePhilox4_32_10_t& rng) {
    for (int attempt = 0; attempt < 16; ++attempt) {
        const float x = rand_float(rng, -1.0f, 1.0f);
        const float y = rand_float(rng, -1.0f, 1.0f);
        const float z = rand_float(rng, -1.0f, 1.0f);
        const float len_sq = x * x + y * y + z * z;
        if (len_sq > 1e-12f) {
            const float inv_len = rsqrtf(len_sq);
            return Float3{x * inv_len, y * inv_len, z * inv_len};
        }
    }
    return Float3{1.0f, 0.0f, 0.0f};
}

__device__ __forceinline__ rocketsim_cuda::Quat euler_ypr_to_quat(
    float yaw,
    float pitch,
    float roll)
{
    // Matches RocketSim-Original Angle::ToRotMat() -> btMatrix3x3::setEulerYPR(yaw, -pitch, -roll)
    // which composes intrinsic ZYX rotations q_z(yaw) * q_y(-pitch) * q_x(-roll).
    const float hy = 0.5f * yaw;
    const float hp = -0.5f * pitch;
    const float hr = -0.5f * roll;

    const rocketsim_cuda::Quat q_yaw(cosf(hy), 0.0f, 0.0f, sinf(hy));
    const rocketsim_cuda::Quat q_pitch(cosf(hp), 0.0f, sinf(hp), 0.0f);
    const rocketsim_cuda::Quat q_roll(cosf(hr), sinf(hr), 0.0f, 0.0f);
    return (q_yaw * q_pitch * q_roll).normalized();
}

__global__ void k_init_rng(
    curandStatePhilox4_32_10_t* __restrict__ d_rng_states,
    uint32_t total_cars,
    uint64_t seed)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_cars) {
        return;
    }
    curand_init(
        static_cast<unsigned long long>(seed),
        static_cast<unsigned long long>(idx),
        0ULL,
        &d_rng_states[idx]);
}

__global__ void k_apply_fuzzed_kickoff(
    rocketsim_cuda::CarStateSoA cars,
    const uint8_t* __restrict__ d_reset_mask,
    curandStatePhilox4_32_10_t* __restrict__ d_rng_states,
    uint32_t total_cars,
    uint32_t cars_per_env)
{
    const uint32_t car_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (car_idx >= total_cars) {
        return;
    }

    const uint32_t env_idx = car_idx / cars_per_env;
    if (d_reset_mask != nullptr && d_reset_mask[env_idx] == 0) {
        return;
    }

    curandStatePhilox4_32_10_t local_rng = d_rng_states[car_idx];
    const float px = cars.pos_x[car_idx] + rand_float(local_rng, -kFuzzPosRange, kFuzzPosRange);
    const float py = cars.pos_y[car_idx] + rand_float(local_rng, -kFuzzPosRange, kFuzzPosRange);
    const float pz = cars.pos_z[car_idx] + rand_float(local_rng, -kFuzzPosRange, kFuzzPosRange);
    d_rng_states[car_idx] = local_rng;

    cars.pos_x[car_idx] = px;
    cars.pos_y[car_idx] = py;
    cars.pos_z[car_idx] = pz;

    if (cars.pos_bt_x) cars.pos_bt_x[car_idx] = px * kUuToBt;
    if (cars.pos_bt_y) cars.pos_bt_y[car_idx] = py * kUuToBt;
    if (cars.pos_bt_z) cars.pos_bt_z[car_idx] = pz * kUuToBt;
}

__global__ void k_apply_random_state(
    rocketsim_cuda::BallStateSoA ball,
    rocketsim_cuda::CarStateSoA cars,
    const uint8_t* __restrict__ d_reset_mask,
    curandStatePhilox4_32_10_t* __restrict__ d_rng_states,
    uint32_t num_envs,
    uint32_t cars_per_env,
    RandomStateConfig cfg)
{
    const uint32_t env_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_idx >= num_envs) {
        return;
    }
    if (d_reset_mask != nullptr && d_reset_mask[env_idx] == 0) {
        return;
    }

    curandStatePhilox4_32_10_t local_rng = d_rng_states[env_idx * cars_per_env];

    // 1. Randomize ball
    ball.pos_x[env_idx] = rand_float(local_rng, -kRandomXMax, kRandomXMax);
    ball.pos_y[env_idx] = rand_float(local_rng, -kRandomYMax, kRandomYMax);
    ball.pos_z[env_idx] = rand_float(local_rng, kRandomBallZMin, kRandomZMax);

    if (cfg.rand_ball_speed) {
        const Float3 vel_dir = rand_unit_vec(local_rng);
        const float speed = rand_float(local_rng, 0.0f, kRandomBallMaxSpeed);
        ball.vel_x[env_idx] = vel_dir.x * speed;
        ball.vel_y[env_idx] = vel_dir.y * speed;
        ball.vel_z[env_idx] = vel_dir.z * speed;

        ball.ang_vel_x[env_idx] = rand_float(local_rng, -kRandomBallMaxAngVel, kRandomBallMaxAngVel);
        ball.ang_vel_y[env_idx] = rand_float(local_rng, -kRandomBallMaxAngVel, kRandomBallMaxAngVel);
        ball.ang_vel_z[env_idx] = rand_float(local_rng, -kRandomBallMaxAngVel, kRandomBallMaxAngVel);
    } else {
        ball.vel_x[env_idx] = 0.0f;
        ball.vel_y[env_idx] = 0.0f;
        ball.vel_z[env_idx] = 0.0f;
        ball.ang_vel_x[env_idx] = 0.0f;
        ball.ang_vel_y[env_idx] = 0.0f;
        ball.ang_vel_z[env_idx] = 0.0f;
    }

    ball.q_w[env_idx] = 1.0f;
    ball.q_x[env_idx] = 0.0f;
    ball.q_y[env_idx] = 0.0f;
    ball.q_z[env_idx] = 0.0f;

    // 2. Randomize cars
    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;

        float px = rand_float(local_rng, -kRandomXMax, kRandomXMax);
        float py = rand_float(local_rng, -kRandomYMax, kRandomYMax);
        float pz = rand_float(local_rng, kRandomCarZMin, kRandomZMax);

        float vx = 0.0f;
        float vy = 0.0f;
        float vz = 0.0f;
        float wx = 0.0f;
        float wy = 0.0f;
        float wz = 0.0f;

        if (cfg.rand_car_speed) {
            const Float3 vel_dir = rand_unit_vec(local_rng);
            const float speed = rand_float(local_rng, 0.0f, constants::CAR_MAX_SPEED);
            vx = vel_dir.x * speed;
            vy = vel_dir.y * speed;
            vz = vel_dir.z * speed;

            const Float3 ang_dir = rand_unit_vec(local_rng);
            wx = ang_dir.x * constants::CAR_MAX_ANG_VEL;
            wy = ang_dir.y * constants::CAR_MAX_ANG_VEL;
            wz = ang_dir.z * constants::CAR_MAX_ANG_VEL;
        }

        float yaw = rand_float(local_rng, -kPi, kPi);
        float pitch = rand_float(local_rng, -0.5f * kPi, 0.5f * kPi);
        float roll = rand_float(local_rng, -kPi, kPi);

        const bool on_ground = cfg.cars_on_ground || (curand_uniform(&local_rng) > 0.5f);
        if (on_ground) {
            pz = kCarRestZ;
            pitch = 0.0f;
            roll = 0.0f;
            vz = 0.0f;
            wx = 0.0f;
            wy = 0.0f;
            wz = 0.0f;
        }

        const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, pitch, roll);
        const float boost_val = rand_float(local_rng, 0.0f, constants::BOOST_MAX);

        cars.pos_x[car_idx] = px;
        cars.pos_y[car_idx] = py;
        cars.pos_z[car_idx] = pz;
        cars.pos_bt_x[car_idx] = px * kUuToBt;
        cars.pos_bt_y[car_idx] = py * kUuToBt;
        cars.pos_bt_z[car_idx] = pz * kUuToBt;

        cars.vel_x[car_idx] = vx;
        cars.vel_y[car_idx] = vy;
        cars.vel_z[car_idx] = vz;
        cars.vel_bt_x[car_idx] = vx * kUuToBt;
        cars.vel_bt_y[car_idx] = vy * kUuToBt;
        cars.vel_bt_z[car_idx] = vz * kUuToBt;

        cars.q_w[car_idx] = q.w;
        cars.q_x[car_idx] = q.x;
        cars.q_y[car_idx] = q.y;
        cars.q_z[car_idx] = q.z;

        cars.ang_vel_x[car_idx] = wx;
        cars.ang_vel_y[car_idx] = wy;
        cars.ang_vel_z[car_idx] = wz;

        cars.boost[car_idx] = boost_val;

        const uint8_t ground_flag = on_ground ? 1 : 0;
        cars.is_on_ground[car_idx] = ground_flag;
        cars.wheel_contact_0[car_idx] = ground_flag;
        cars.wheel_contact_1[car_idx] = ground_flag;
        cars.wheel_contact_2[car_idx] = ground_flag;
        cars.wheel_contact_3[car_idx] = ground_flag;
        cars.suspension_length_0[car_idx] = 0.0f;
        cars.suspension_length_1[car_idx] = 0.0f;
        cars.suspension_length_2[car_idx] = 0.0f;
        cars.suspension_length_3[car_idx] = 0.0f;

        // Reset transient mechanics matching SetCarStateFromTensor / init_single_car
        cars.has_jumped[car_idx] = 0;
        cars.is_jumping[car_idx] = 0;
        cars.jump_time[car_idx] = 0.0f;
        cars.has_double_jumped[car_idx] = 0;
        cars.air_time[car_idx] = 0.0f;
        cars.air_time_since_jump[car_idx] = 0.0f;

        cars.has_flipped[car_idx] = 0;
        cars.is_flipping[car_idx] = 0;
        cars.flip_time[car_idx] = 0.0f;
        cars.flip_rel_torque_x[car_idx] = 0.0f;
        cars.flip_rel_torque_y[car_idx] = 0.0f;
        cars.flip_rel_torque_z[car_idx] = 0.0f;

        cars.is_boosting[car_idx] = 0;
        cars.boosting_time[car_idx] = 0.0f;
        cars.time_since_boosted[car_idx] = 0.0f;

        cars.is_auto_flipping[car_idx] = 0;
        cars.auto_flip_timer[car_idx] = 0.0f;
        cars.auto_flip_torque_scale[car_idx] = 0.0f;
        cars.handbrake_val[car_idx] = 0.0f;

        cars.is_supersonic[car_idx] = 0;
        cars.supersonic_time[car_idx] = 0.0f;
        cars.is_demoed[car_idx] = 0;
        cars.demo_respawn_timer[car_idx] = 0.0f;

        cars.world_contact_has_contact[car_idx] = 0;
        cars.world_contact_normal_x[car_idx] = 0.0f;
        cars.world_contact_normal_y[car_idx] = 0.0f;
        cars.world_contact_normal_z[car_idx] = 0.0f;
        cars.car_contact_other_car_id[car_idx] = -1;
        cars.car_contact_cooldown_timer[car_idx] = 0.0f;

        if (cars.ball_touched) cars.ball_touched[car_idx] = 0;
        if (cars.ball_hit_is_valid) cars.ball_hit_is_valid[car_idx] = 0;

        cars.wheel_engine_force[car_idx] = 0.0f;
        cars.wheel_brake[car_idx] = 0.0f;
        cars.wheel_steer_angle[car_idx] = 0.0f;
        cars.wheel_lat_friction_0[car_idx] = 0.0f;
        cars.wheel_lat_friction_1[car_idx] = 0.0f;
        cars.wheel_lat_friction_2[car_idx] = 0.0f;
        cars.wheel_lat_friction_3[car_idx] = 0.0f;
        cars.wheel_long_friction_0[car_idx] = 0.0f;
        cars.wheel_long_friction_1[car_idx] = 0.0f;
        cars.wheel_long_friction_2[car_idx] = 0.0f;
        cars.wheel_long_friction_3[car_idx] = 0.0f;
    }

    d_rng_states[env_idx * cars_per_env] = local_rng;
}

} // namespace

void launch_init_rng(
    curandStatePhilox4_32_10_t* d_rng_states,
    uint32_t total_cars,
    uint64_t seed,
    cudaStream_t stream)
{
    if (total_cars == 0) {
        return;
    }
    if (!d_rng_states) {
        throw std::invalid_argument("launch_init_rng received null d_rng_states");
    }

    constexpr uint32_t kBlockSize = 128;
    const uint32_t grid_size = (total_cars + kBlockSize - 1U) / kBlockSize;
    k_init_rng<<<grid_size, kBlockSize, 0, stream>>>(d_rng_states, total_cars, seed);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_apply_state_setter(
    rocketsim_cuda::SimContext& sim_ctx,
    StateSetterMode mode,
    const RandomStateConfig& rand_cfg,
    const uint8_t* d_reset_mask,
    curandStatePhilox4_32_10_t* d_rng_states,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream)
{
    if (num_envs == 0 || cars_per_env == 0) {
        return;
    }

    if (mode == StateSetterMode::KickoffState) {
        return;
    }

    if (!d_rng_states) {
        throw std::invalid_argument("launch_apply_state_setter received null d_rng_states");
    }

    if (mode == StateSetterMode::FuzzedKickoffState) {
        const uint32_t total_cars = num_envs * cars_per_env;
        constexpr uint32_t kBlockSize = 128;
        const uint32_t grid_size = (total_cars + kBlockSize - 1U) / kBlockSize;
        k_apply_fuzzed_kickoff<<<grid_size, kBlockSize, 0, stream>>>(
            sim_ctx.GetCarState(),
            d_reset_mask,
            d_rng_states,
            total_cars,
            cars_per_env);
        GIGALEARN_CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (mode == StateSetterMode::RandomState) {
        constexpr uint32_t kBlockSize = 128;
        const uint32_t grid_size = (num_envs + kBlockSize - 1U) / kBlockSize;
        k_apply_random_state<<<grid_size, kBlockSize, 0, stream>>>(
            sim_ctx.GetBallState(),
            sim_ctx.GetCarState(),
            d_reset_mask,
            d_rng_states,
            num_envs,
            cars_per_env,
            rand_cfg);
        GIGALEARN_CUDA_CHECK(cudaGetLastError());
        return;
    }

    throw std::invalid_argument("Unsupported StateSetterMode value");
}

} // namespace gigalearn_cuda
