#include "gigalearn_cuda/state_setter.cuh"

#include <rocketsim_cuda/math/quat.cuh>
#include <rocketsim_cuda/math/vec3.cuh>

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

inline constexpr float kSafeBallXMax = 3950.0f;
inline constexpr float kSafeBallWallXMax = 3980.0f;
inline constexpr float kSafeBallYMax = 4970.0f;
inline constexpr float kSafeBallZMin = 92.75f;
inline constexpr float kSafeBallZMax = 1900.0f;
inline constexpr float kSafeBallMaxSpeed = 4500.0f;
inline constexpr float kSafeBallMaxAngVel = 6.0f;

inline constexpr float kSafeCarXMax = 3950.0f;
inline constexpr float kSafeCarWallXMax = 4079.0f;
inline constexpr float kSafeCarYMax = 4970.0f;
inline constexpr float kCarRestZ = 17.0f;
inline constexpr float kSafeCarZMax = 1900.0f;

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kUuToBt = 0.02f;

__device__ __forceinline__ float clampf(float val, float lo, float hi) {
    return fminf(fmaxf(val, lo), hi);
}

__device__ __forceinline__ void clamp_vec_speed(
    float& vx,
    float& vy,
    float& vz,
    float max_speed)
{
    const float speed_sq = vx * vx + vy * vy + vz * vz;
    if (speed_sq > max_speed * max_speed && speed_sq > 1e-12f) {
        const float scale = max_speed * rsqrtf(speed_sq);
        vx *= scale;
        vy *= scale;
        vz *= scale;
    }
}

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

__device__ __forceinline__ rocketsim_cuda::Quat normalize_quat_safe(
    const rocketsim_cuda::Quat& q)
{
    if (!isfinite(q.w) || !isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z)) {
        return rocketsim_cuda::Quat::identity();
    }
    const float lsq = q.length_sq();
    if (lsq > 1e-12f) {
        const float inv = rsqrtf(lsq);
        return rocketsim_cuda::Quat(q.w * inv, q.x * inv, q.y * inv, q.z * inv);
    }
    return rocketsim_cuda::Quat::identity();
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
    return normalize_quat_safe(q_yaw * q_pitch * q_roll);
}

__device__ __forceinline__ rocketsim_cuda::Quat basis_to_quat(
    const rocketsim_cuda::Vec3& forward_in,
    const rocketsim_cuda::Vec3& up_in)
{
    rocketsim_cuda::Vec3 u = up_in.normalized(1e-8f);
    if (u.length_sq() <= 1e-8f) {
        u = rocketsim_cuda::Vec3(0.0f, 0.0f, 1.0f);
    }

    // Orthogonalize forward against up
    rocketsim_cuda::Vec3 f = forward_in - u * forward_in.dot(u);
    if (f.length_sq() <= 1e-8f) {
        const rocketsim_cuda::Vec3 fallback(0.0f, 1.0f, 0.0f);
        f = fallback - u * fallback.dot(u);
        if (f.length_sq() <= 1e-8f) {
            f = rocketsim_cuda::Vec3(1.0f, 0.0f, 0.0f);
        }
    }
    f = f.normalized(1e-8f);

    const rocketsim_cuda::Vec3 r = u.cross(f).normalized(1e-8f);
    u = f.cross(r).normalized(1e-8f);

    const float m00 = f.x, m01 = r.x, m02 = u.x;
    const float m10 = f.y, m11 = r.y, m12 = u.y;
    const float m20 = f.z, m21 = r.z, m22 = u.z;

    const float trace = m00 + m11 + m22;
    rocketsim_cuda::Quat q;
    if (trace > 0.0f) {
        const float s = sqrtf(trace + 1.0f) * 2.0f;
        q = rocketsim_cuda::Quat(
            0.25f * s,
            (m21 - m12) / s,
            (m02 - m20) / s,
            (m10 - m01) / s);
    } else if (m00 > m11 && m00 > m22) {
        const float s = sqrtf(fmaxf(1.0f + m00 - m11 - m22, 1e-12f)) * 2.0f;
        q = rocketsim_cuda::Quat(
            (m21 - m12) / s,
            0.25f * s,
            (m01 + m10) / s,
            (m02 + m20) / s);
    } else if (m11 > m22) {
        const float s = sqrtf(fmaxf(1.0f + m11 - m00 - m22, 1e-12f)) * 2.0f;
        q = rocketsim_cuda::Quat(
            (m02 - m20) / s,
            (m01 + m10) / s,
            0.25f * s,
            (m12 + m21) / s);
    } else {
        const float s = sqrtf(fmaxf(1.0f + m22 - m00 - m11, 1e-12f)) * 2.0f;
        q = rocketsim_cuda::Quat(
            (m10 - m01) / s,
            (m02 + m20) / s,
            (m12 + m21) / s,
            0.25f * s);
    }
    return normalize_quat_safe(q);
}

__device__ __forceinline__ void write_ball_state_clean(
    rocketsim_cuda::BallStateSoA& ball,
    uint32_t env_idx,
    float px,
    float py,
    float pz,
    float vx,
    float vy,
    float vz,
    float wx,
    float wy,
    float wz,
    float max_abs_x = kSafeBallXMax,
    float max_abs_y = kSafeBallYMax,
    float max_z = kSafeBallZMax,
    float max_speed = kSafeBallMaxSpeed,
    float max_ang_vel = kSafeBallMaxAngVel)
{
    px = clampf(px, -max_abs_x, max_abs_x);
    py = clampf(py, -max_abs_y, max_abs_y);
    pz = clampf(pz, kSafeBallZMin, max_z);

    clamp_vec_speed(vx, vy, vz, max_speed);
    wx = clampf(wx, -max_ang_vel, max_ang_vel);
    wy = clampf(wy, -max_ang_vel, max_ang_vel);
    wz = clampf(wz, -max_ang_vel, max_ang_vel);

    ball.pos_x[env_idx] = px;
    ball.pos_y[env_idx] = py;
    ball.pos_z[env_idx] = pz;

    ball.vel_x[env_idx] = vx;
    ball.vel_y[env_idx] = vy;
    ball.vel_z[env_idx] = vz;

    ball.q_w[env_idx] = 1.0f;
    ball.q_x[env_idx] = 0.0f;
    ball.q_y[env_idx] = 0.0f;
    ball.q_z[env_idx] = 0.0f;

    ball.ang_vel_x[env_idx] = wx;
    ball.ang_vel_y[env_idx] = wy;
    ball.ang_vel_z[env_idx] = wz;
}

__device__ __forceinline__ void write_car_state_clean(
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t car_idx,
    uint8_t team,
    float px,
    float py,
    float pz,
    float vx,
    float vy,
    float vz,
    const rocketsim_cuda::Quat& q_in,
    float wx,
    float wy,
    float wz,
    float boost_val,
    bool is_on_ground,
    bool world_has_contact = false,
    Float3 world_normal = Float3{0.0f, 0.0f, 0.0f},
    bool has_jumped = false,
    float air_time_since_jump = 0.0f,
    bool has_double_jumped = false,
    bool has_flipped = false,
    float max_abs_x = kSafeCarXMax)
{
    px = clampf(px, -max_abs_x, max_abs_x);
    py = clampf(py, -kSafeCarYMax, kSafeCarYMax);
    pz = clampf(pz, kCarRestZ, kSafeCarZMax);

    clamp_vec_speed(vx, vy, vz, constants::CAR_MAX_SPEED);
    wx = clampf(wx, -constants::CAR_MAX_ANG_VEL, constants::CAR_MAX_ANG_VEL);
    wy = clampf(wy, -constants::CAR_MAX_ANG_VEL, constants::CAR_MAX_ANG_VEL);
    wz = clampf(wz, -constants::CAR_MAX_ANG_VEL, constants::CAR_MAX_ANG_VEL);
    boost_val = clampf(boost_val, 0.0f, constants::BOOST_MAX);

    const rocketsim_cuda::Quat q = normalize_quat_safe(q_in);

    if (cars.team) {
        cars.team[car_idx] = team;
    }

    cars.pos_x[car_idx] = px;
    cars.pos_y[car_idx] = py;
    cars.pos_z[car_idx] = pz;
    if (cars.pos_bt_x) cars.pos_bt_x[car_idx] = px * kUuToBt;
    if (cars.pos_bt_y) cars.pos_bt_y[car_idx] = py * kUuToBt;
    if (cars.pos_bt_z) cars.pos_bt_z[car_idx] = pz * kUuToBt;

    cars.vel_x[car_idx] = vx;
    cars.vel_y[car_idx] = vy;
    cars.vel_z[car_idx] = vz;
    if (cars.vel_bt_x) cars.vel_bt_x[car_idx] = vx * kUuToBt;
    if (cars.vel_bt_y) cars.vel_bt_y[car_idx] = vy * kUuToBt;
    if (cars.vel_bt_z) cars.vel_bt_z[car_idx] = vz * kUuToBt;

    cars.q_w[car_idx] = q.w;
    cars.q_x[car_idx] = q.x;
    cars.q_y[car_idx] = q.y;
    cars.q_z[car_idx] = q.z;

    cars.ang_vel_x[car_idx] = wx;
    cars.ang_vel_y[car_idx] = wy;
    cars.ang_vel_z[car_idx] = wz;

    cars.boost[car_idx] = boost_val;

    const uint8_t ground_flag = is_on_ground ? 1U : 0U;
    cars.is_on_ground[car_idx] = ground_flag;
    cars.wheel_contact_0[car_idx] = ground_flag;
    cars.wheel_contact_1[car_idx] = ground_flag;
    cars.wheel_contact_2[car_idx] = ground_flag;
    cars.wheel_contact_3[car_idx] = ground_flag;
    cars.suspension_length_0[car_idx] = 0.0f;
    cars.suspension_length_1[car_idx] = 0.0f;
    cars.suspension_length_2[car_idx] = 0.0f;
    cars.suspension_length_3[car_idx] = 0.0f;

    cars.has_jumped[car_idx] = has_jumped ? 1U : 0U;
    cars.is_jumping[car_idx] = 0U;
    cars.jump_time[car_idx] = 0.0f;
    cars.has_double_jumped[car_idx] = has_double_jumped ? 1U : 0U;
    cars.air_time[car_idx] = is_on_ground ? 0.0f : air_time_since_jump;
    cars.air_time_since_jump[car_idx] = is_on_ground ? 0.0f : air_time_since_jump;

    cars.has_flipped[car_idx] = has_flipped ? 1U : 0U;
    cars.is_flipping[car_idx] = 0U;
    cars.flip_time[car_idx] = 0.0f;
    if (cars.flip_rel_torque_x) cars.flip_rel_torque_x[car_idx] = 0.0f;
    if (cars.flip_rel_torque_y) cars.flip_rel_torque_y[car_idx] = 0.0f;
    if (cars.flip_rel_torque_z) cars.flip_rel_torque_z[car_idx] = 0.0f;

    cars.is_boosting[car_idx] = 0U;
    cars.boosting_time[car_idx] = 0.0f;
    if (cars.time_since_boosted) cars.time_since_boosted[car_idx] = 0.0f;

    if (cars.is_auto_flipping) cars.is_auto_flipping[car_idx] = 0U;
    if (cars.auto_flip_timer) cars.auto_flip_timer[car_idx] = 0.0f;
    if (cars.auto_flip_torque_scale) cars.auto_flip_torque_scale[car_idx] = 0.0f;
    if (cars.handbrake_val) cars.handbrake_val[car_idx] = 0.0f;

    if (cars.is_supersonic) cars.is_supersonic[car_idx] = 0U;
    if (cars.supersonic_time) cars.supersonic_time[car_idx] = 0.0f;
    cars.is_demoed[car_idx] = 0U;
    if (cars.demo_respawn_timer) cars.demo_respawn_timer[car_idx] = 0.0f;

    if (cars.world_contact_has_contact) {
        cars.world_contact_has_contact[car_idx] = world_has_contact ? 1U : 0U;
    }
    if (cars.world_contact_normal_x) cars.world_contact_normal_x[car_idx] = world_normal.x;
    if (cars.world_contact_normal_y) cars.world_contact_normal_y[car_idx] = world_normal.y;
    if (cars.world_contact_normal_z) cars.world_contact_normal_z[car_idx] = world_normal.z;
    if (cars.car_contact_other_car_id) cars.car_contact_other_car_id[car_idx] = -1;
    if (cars.car_contact_cooldown_timer) cars.car_contact_cooldown_timer[car_idx] = 0.0f;

    if (cars.ball_touched) cars.ball_touched[car_idx] = 0U;
    if (cars.ball_hit_is_valid) cars.ball_hit_is_valid[car_idx] = 0U;
    if (cars.ball_hit_rel_pos_x) cars.ball_hit_rel_pos_x[car_idx] = 0.0f;
    if (cars.ball_hit_rel_pos_y) cars.ball_hit_rel_pos_y[car_idx] = 0.0f;
    if (cars.ball_hit_rel_pos_z) cars.ball_hit_rel_pos_z[car_idx] = 0.0f;
    if (cars.ball_hit_extra_hit_force_x) cars.ball_hit_extra_hit_force_x[car_idx] = 0.0f;
    if (cars.ball_hit_extra_hit_force_y) cars.ball_hit_extra_hit_force_y[car_idx] = 0.0f;
    if (cars.ball_hit_extra_hit_force_z) cars.ball_hit_extra_hit_force_z[car_idx] = 0.0f;
    if (cars.ball_hit_tick_count) cars.ball_hit_tick_count[car_idx] = 0ULL;

    if (cars.last_controls_throttle) cars.last_controls_throttle[car_idx] = 0.0f;
    if (cars.last_controls_steer) cars.last_controls_steer[car_idx] = 0.0f;
    if (cars.last_controls_pitch) cars.last_controls_pitch[car_idx] = 0.0f;
    if (cars.last_controls_yaw) cars.last_controls_yaw[car_idx] = 0.0f;
    if (cars.last_controls_roll) cars.last_controls_roll[car_idx] = 0.0f;
    if (cars.last_controls_boost) cars.last_controls_boost[car_idx] = 0U;
    if (cars.last_controls_jump) cars.last_controls_jump[car_idx] = 0U;
    if (cars.last_controls_handbrake) cars.last_controls_handbrake[car_idx] = 0U;

    if (cars.wheel_engine_force) cars.wheel_engine_force[car_idx] = 0.0f;
    if (cars.wheel_brake) cars.wheel_brake[car_idx] = 0.0f;
    if (cars.wheel_steer_angle) cars.wheel_steer_angle[car_idx] = 0.0f;
    if (cars.wheel_lat_friction_0) cars.wheel_lat_friction_0[car_idx] = 0.0f;
    if (cars.wheel_lat_friction_1) cars.wheel_lat_friction_1[car_idx] = 0.0f;
    if (cars.wheel_lat_friction_2) cars.wheel_lat_friction_2[car_idx] = 0.0f;
    if (cars.wheel_lat_friction_3) cars.wheel_lat_friction_3[car_idx] = 0.0f;
    if (cars.wheel_long_friction_0) cars.wheel_long_friction_0[car_idx] = 0.0f;
    if (cars.wheel_long_friction_1) cars.wheel_long_friction_1[car_idx] = 0.0f;
    if (cars.wheel_long_friction_2) cars.wheel_long_friction_2[car_idx] = 0.0f;
    if (cars.wheel_long_friction_3) cars.wheel_long_friction_3[car_idx] = 0.0f;
}

__device__ __forceinline__ void apply_fuzzed_kickoff_env(
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const float px = cars.pos_x[car_idx] + rand_float(rng, -kFuzzPosRange, kFuzzPosRange);
        const float py = cars.pos_y[car_idx] + rand_float(rng, -kFuzzPosRange, kFuzzPosRange);
        const float pz = cars.pos_z[car_idx] + rand_float(rng, -kFuzzPosRange, kFuzzPosRange);
        cars.pos_x[car_idx] = px;
        cars.pos_y[car_idx] = py;
        cars.pos_z[car_idx] = pz;
        if (cars.pos_bt_x) cars.pos_bt_x[car_idx] = px * kUuToBt;
        if (cars.pos_bt_y) cars.pos_bt_y[car_idx] = py * kUuToBt;
        if (cars.pos_bt_z) cars.pos_bt_z[car_idx] = pz * kUuToBt;
    }
}

__device__ __forceinline__ void apply_random_state_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    const RandomStateConfig& cfg,
    curandStatePhilox4_32_10_t& rng)
{
    const float bx = rand_float(rng, -kRandomXMax, kRandomXMax);
    const float by = rand_float(rng, -kRandomYMax, kRandomYMax);
    const float bz = rand_float(rng, kRandomBallZMin, kRandomZMax);

    float bvx = 0.0f;
    float bvy = 0.0f;
    float bvz = 0.0f;
    float bwx = 0.0f;
    float bwy = 0.0f;
    float bwz = 0.0f;

    if (cfg.rand_ball_speed) {
        const Float3 vel_dir = rand_unit_vec(rng);
        const float speed = rand_float(rng, 0.0f, kRandomBallMaxSpeed);
        bvx = vel_dir.x * speed;
        bvy = vel_dir.y * speed;
        bvz = vel_dir.z * speed;

        bwx = rand_float(rng, -kRandomBallMaxAngVel, kRandomBallMaxAngVel);
        bwy = rand_float(rng, -kRandomBallMaxAngVel, kRandomBallMaxAngVel);
        bwz = rand_float(rng, -kRandomBallMaxAngVel, kRandomBallMaxAngVel);
    }

    write_ball_state_clean(ball, env_idx, bx, by, bz, bvx, bvy, bvz, bwx, bwy, bwz);

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;

        float px = rand_float(rng, -kRandomXMax, kRandomXMax);
        float py = rand_float(rng, -kRandomYMax, kRandomYMax);
        float pz = rand_float(rng, kRandomCarZMin, kRandomZMax);

        float vx = 0.0f;
        float vy = 0.0f;
        float vz = 0.0f;
        float wx = 0.0f;
        float wy = 0.0f;
        float wz = 0.0f;

        if (cfg.rand_car_speed) {
            const Float3 vel_dir = rand_unit_vec(rng);
            const float speed = rand_float(rng, 0.0f, constants::CAR_MAX_SPEED);
            vx = vel_dir.x * speed;
            vy = vel_dir.y * speed;
            vz = vel_dir.z * speed;

            const Float3 ang_dir = rand_unit_vec(rng);
            wx = ang_dir.x * constants::CAR_MAX_ANG_VEL;
            wy = ang_dir.y * constants::CAR_MAX_ANG_VEL;
            wz = ang_dir.z * constants::CAR_MAX_ANG_VEL;
        }

        const float yaw = rand_float(rng, -kPi, kPi);
        float pitch = rand_float(rng, -0.5f * kPi, 0.5f * kPi);
        float roll = rand_float(rng, -kPi, kPi);

        const bool on_ground = cfg.cars_on_ground || (curand_uniform(&rng) > 0.5f);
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
        const float boost_val = rand_float(rng, 0.0f, constants::BOOST_MAX);

        write_car_state_clean(
            cars,
            car_idx,
            team,
            px, py, pz,
            vx, vy, vz,
            q,
            wx, wy, wz,
            boost_val,
            on_ground);
    }
}

__device__ __forceinline__ void apply_shot_striker_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const uint8_t atk_team = (cars_per_env == 1U) ? 0U : static_cast<uint8_t>(curand(&rng) & 1U);
    const float dir_y = (atk_team == 0U) ? 1.0f : -1.0f;

    const float bx = rand_float(rng, -1600.0f, 1600.0f);
    const float by = dir_y * rand_float(rng, 2200.0f, 4100.0f);
    const float bz = rand_float(rng, 93.15f, 450.0f);
    const float bvx = rand_float(rng, -350.0f, 350.0f);
    const float bvy = dir_y * rand_float(rng, -250.0f, 450.0f);
    const float bvz = rand_float(rng, -100.0f, 300.0f);
    const float bwx = rand_float(rng, -2.0f, 2.0f);
    const float bwy = rand_float(rng, -2.0f, 2.0f);
    const float bwz = rand_float(rng, -2.0f, 2.0f);

    write_ball_state_clean(ball, env_idx, bx, by, bz, bvx, bvy, bvz, bwx, bwy, bwz);

    // Line away from target goal (0, dir_y * 5120) through ball
    const float dx = bx;
    const float dy = by - dir_y * constants::BACK_WALL_Y;
    const float len_sq = dx * dx + dy * dy;
    float ux = 0.0f;
    float uy = -dir_y;
    if (len_sq > 1e-4f) {
        const float inv_len = rsqrtf(len_sq);
        ux = dx * inv_len;
        uy = dy * inv_len;
    }

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;
        const uint32_t team_car_idx = (cars_per_env > 1U) ? (c / 2U) : c;

        float cx = 0.0f;
        float cy = 0.0f;
        float yaw = 0.0f;
        float speed = 0.0f;
        float boost_val = 50.0f;

        if (team == atk_team) {
            if (team_car_idx == 0U) {
                const float dist = rand_float(rng, 550.0f, 1400.0f);
                cx = clampf(bx + ux * dist, -3600.0f, 3600.0f);
                cy = clampf(by + uy * dist, -4700.0f, 4700.0f);
                yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.25f, 0.25f);
                speed = rand_float(rng, 800.0f, 1800.0f);
                boost_val = rand_float(rng, 40.0f, 100.0f);
            } else {
                cx = rand_float(rng, -2600.0f, 2600.0f);
                cy = dir_y * rand_float(rng, -1500.0f, 1500.0f);
                yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
                speed = rand_float(rng, 400.0f, 1200.0f);
                boost_val = rand_float(rng, 30.0f, 80.0f);
            }
        } else {
            if (team_car_idx == 0U) {
                cx = rand_float(rng, -1200.0f, 1200.0f);
                cy = dir_y * rand_float(rng, 4300.0f, 4950.0f);
                const float outward_yaw = (dir_y > 0.0f) ? (-0.5f * kPi) : (0.5f * kPi);
                yaw = outward_yaw + rand_float(rng, -0.35f, 0.35f);
                speed = rand_float(rng, 0.0f, 600.0f);
                boost_val = rand_float(rng, 30.0f, 80.0f);
            } else {
                cx = rand_float(rng, -2400.0f, 2400.0f);
                cy = dir_y * rand_float(rng, 2200.0f, 4200.0f);
                yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
                speed = rand_float(rng, 300.0f, 1100.0f);
                boost_val = rand_float(rng, 30.0f, 80.0f);
            }
        }

        const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
        write_car_state_clean(
            cars,
            car_idx,
            team,
            cx, cy, kCarRestZ,
            cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
            q,
            0.0f, 0.0f, 0.0f,
            boost_val,
            true);
    }
}

__device__ __forceinline__ void apply_save_defense_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const uint8_t def_team = (cars_per_env == 1U) ? 0U : static_cast<uint8_t>(curand(&rng) & 1U);
    const float def_sign = (def_team == 0U) ? -1.0f : 1.0f;
    const float goal_y = def_sign * constants::BACK_WALL_Y;

    const float bx = rand_float(rng, -2200.0f, 2200.0f);
    const float by = (def_team == 0U)
        ? rand_float(rng, -2500.0f, 500.0f)
        : rand_float(rng, -500.0f, 2500.0f);
    const float bz = rand_float(rng, 150.0f, 900.0f);

    const float tx = rand_float(rng, -700.0f, 700.0f);
    const float ty = goal_y;
    const float tz = rand_float(rng, 120.0f, 520.0f);

    const float dx = tx - bx;
    const float dy = ty - by;
    const float dz = tz - bz;
    const float len_sq = dx * dx + dy * dy + dz * dz;
    float ux = 0.0f;
    float uy = def_sign;
    float uz = 0.0f;
    if (len_sq > 1e-4f) {
        const float inv_len = rsqrtf(len_sq);
        ux = dx * inv_len;
        uy = dy * inv_len;
        uz = dz * inv_len;
    }

    const float ball_speed = rand_float(rng, 1400.0f, 2900.0f);
    const float bvx = ux * ball_speed;
    const float bvy = uy * ball_speed;
    const float bvz = uz * ball_speed + rand_float(rng, 100.0f, 350.0f);

    write_ball_state_clean(
        ball,
        env_idx,
        bx, by, bz,
        bvx, bvy, bvz,
        rand_float(rng, -2.5f, 2.5f),
        rand_float(rng, -2.5f, 2.5f),
        rand_float(rng, -2.5f, 2.5f));

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;
        const uint32_t team_car_idx = (cars_per_env > 1U) ? (c / 2U) : c;

        float cx = 0.0f;
        float cy = 0.0f;
        float cz = kCarRestZ;
        float yaw = 0.0f;
        float pitch = 0.0f;
        float vx = 0.0f;
        float vy = 0.0f;
        float vz = 0.0f;
        float boost_val = 50.0f;
        bool on_ground = true;
        bool has_jumped = false;
        float air_time_since_jump = 0.0f;

        if (team == def_team) {
            if (team_car_idx == 0U) {
                cx = rand_float(rng, -1500.0f, 1500.0f);
                cy = (def_team == 0U)
                    ? rand_float(rng, -4700.0f, -3200.0f)
                    : rand_float(rng, 3200.0f, 4700.0f);
                const bool airborne = (curand_uniform(&rng) < 0.25f);
                on_ground = !airborne;
                cz = airborne ? rand_float(rng, 80.0f, 280.0f) : kCarRestZ;
                yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.35f, 0.35f);
                pitch = airborne ? rand_float(rng, 0.05f, 0.35f) : 0.0f;
                const float speed = rand_float(rng, 500.0f, 1500.0f);
                vx = cosf(yaw) * cosf(pitch) * speed;
                vy = sinf(yaw) * cosf(pitch) * speed;
                vz = airborne ? sinf(pitch) * speed : 0.0f;
                boost_val = rand_float(rng, 35.0f, 100.0f);
                has_jumped = airborne;
                air_time_since_jump = airborne ? 0.15f : 0.0f;
            } else {
                cx = rand_float(rng, -2600.0f, 2600.0f);
                cy = (def_team == 0U)
                    ? rand_float(rng, -4600.0f, -2000.0f)
                    : rand_float(rng, 2000.0f, 4600.0f);
                yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
                const float speed = rand_float(rng, 300.0f, 1200.0f);
                vx = cosf(yaw) * speed;
                vy = sinf(yaw) * speed;
                boost_val = rand_float(rng, 30.0f, 80.0f);
            }
        } else {
            const float opp_sign = -def_sign;
            cx = clampf(bx + rand_float(rng, -1200.0f, 1200.0f), -3500.0f, 3500.0f);
            cy = clampf(by + opp_sign * rand_float(rng, 600.0f, 1500.0f), -4700.0f, 4700.0f);
            yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.35f, 0.35f);
            const float speed = rand_float(rng, 400.0f, 1300.0f);
            vx = cosf(yaw) * speed;
            vy = sinf(yaw) * speed;
            boost_val = rand_float(rng, 25.0f, 80.0f);
        }

        const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, pitch, 0.0f);
        write_car_state_clean(
            cars,
            car_idx,
            team,
            cx, cy, cz,
            vx, vy, vz,
            q,
            0.0f, 0.0f, 0.0f,
            boost_val,
            on_ground,
            false,
            Float3{0.0f, 0.0f, 0.0f},
            has_jumped,
            air_time_since_jump);
    }
}

__device__ __forceinline__ void apply_aerial_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const float bx = rand_float(rng, -2600.0f, 2600.0f);
    const float by = rand_float(rng, -3200.0f, 3200.0f);
    const float bz = rand_float(rng, 650.0f, 1650.0f);
    const float bvx = rand_float(rng, -600.0f, 600.0f);
    const float bvy = rand_float(rng, -600.0f, 600.0f);
    const float bvz = rand_float(rng, -250.0f, 550.0f);

    write_ball_state_clean(
        ball,
        env_idx,
        bx, by, bz,
        bvx, bvy, bvz,
        rand_float(rng, -3.0f, 3.0f),
        rand_float(rng, -3.0f, 3.0f),
        rand_float(rng, -3.0f, 3.0f));

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;

        const float angle = rand_float(rng, -kPi, kPi);
        const float rad = rand_float(rng, 500.0f, 1600.0f);
        const float cx = clampf(bx + cosf(angle) * rad, -3700.0f, 3700.0f);
        const float cy = clampf(by + sinf(angle) * rad, -4700.0f, 4700.0f);
        const float cz = rand_float(rng, 250.0f, 1100.0f);

        const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.35f, 0.35f);
        const float pitch = rand_float(rng, 0.15f, 0.75f);
        const float roll = rand_float(rng, -0.3f, 0.3f);

        const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, pitch, roll);
        const rocketsim_cuda::Vec3 heading = q.forward();
        const float speed = rand_float(rng, 400.0f, 1400.0f);
        const float boost_val = rand_float(rng, 65.0f, 100.0f);

        write_car_state_clean(
            cars,
            car_idx,
            team,
            cx, cy, cz,
            heading.x * speed, heading.y * speed, heading.z * speed,
            q,
            0.0f, 0.0f, 0.0f,
            boost_val,
            false,
            false,
            Float3{0.0f, 0.0f, 0.0f},
            true,
            0.2f,
            false,
            false);
    }
}

__device__ __forceinline__ void apply_air_dribble_setup_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const uint8_t atk_team = (cars_per_env == 1U) ? 0U : static_cast<uint8_t>(curand(&rng) & 1U);
    const float dir_y = (atk_team == 0U) ? 1.0f : -1.0f;
    const bool wall_pop = (curand_uniform(&rng) >= 0.5f);

    float bx = 0.0f, by = 0.0f, bz = 800.0f;
    float bvx = 0.0f, bvy = 0.0f, bvz = 250.0f;

    float atk0_x = 0.0f, atk0_y = 0.0f, atk0_z = 650.0f;
    float atk0_vx = 0.0f, atk0_vy = 0.0f, atk0_vz = 250.0f;
    float atk0_yaw = (dir_y > 0.0f) ? (0.5f * kPi) : (-0.5f * kPi);
    float atk0_pitch = 0.6f;
    float atk0_roll = 0.0f;
    const float atk0_boost = rand_float(rng, 80.0f, 100.0f);

    if (!wall_pop) {
        // 50% mid-air carry
        bx = rand_float(rng, -1800.0f, 1800.0f);
        by = dir_y * rand_float(rng, -1000.0f, 3200.0f);
        bz = rand_float(rng, 550.0f, 1250.0f);
        bvx = rand_float(rng, -300.0f, 300.0f);
        bvy = dir_y * rand_float(rng, 400.0f, 1100.0f);
        bvz = rand_float(rng, 100.0f, 450.0f);

        const float sep = rand_float(rng, 130.0f, 240.0f);
        const float ox = rand_float(rng, -40.0f, 40.0f);
        const float oy = -dir_y * 0.6f * sep;
        const float oz = -0.75f * sep;
        const float o_inv = rsqrtf(ox * ox + oy * oy + oz * oz);
        atk0_x = clampf(bx + ox * o_inv * sep, -3850.0f, 3850.0f);
        atk0_y = clampf(by + oy * o_inv * sep, -4850.0f, 4850.0f);
        atk0_z = clampf(bz + oz * o_inv * sep, 250.0f, 1500.0f);

        atk0_vx = bvx + rand_float(rng, -100.0f, 100.0f);
        atk0_vy = bvy + rand_float(rng, -100.0f, 100.0f);
        atk0_vz = bvz + rand_float(rng, -100.0f, 100.0f);
        atk0_yaw = atan2f(by - atk0_y, bx - atk0_x) + rand_float(rng, -0.15f, 0.15f);
        atk0_pitch = rand_float(rng, 0.35f, 0.9f);
        atk0_roll = rand_float(rng, -0.2f, 0.2f);
    } else {
        // 50% wall-to-air pop
        const float side = (curand(&rng) & 1U) ? 1.0f : -1.0f;
        bx = side * rand_float(rng, 3400.0f, 3880.0f);
        by = dir_y * rand_float(rng, -1500.0f, 2800.0f);
        bz = rand_float(rng, 500.0f, 1100.0f);
        bvx = -side * rand_float(rng, 250.0f, 550.0f);
        bvy = dir_y * rand_float(rng, 350.0f, 850.0f);
        bvz = rand_float(rng, 250.0f, 550.0f);

        atk0_x = clampf(bx + side * rand_float(rng, 80.0f, 180.0f), -3950.0f, 3950.0f);
        atk0_y = clampf(by - dir_y * rand_float(rng, 100.0f, 220.0f), -4850.0f, 4850.0f);
        atk0_z = clampf(bz - rand_float(rng, 100.0f, 220.0f), 200.0f, 1300.0f);

        const float dx = bx - atk0_x;
        const float dy = by - atk0_y;
        const float dz = bz - atk0_z;
        const float len_sq = dx * dx + dy * dy + dz * dz;
        const float speed = rand_float(rng, 700.0f, 1300.0f);
        if (len_sq > 1e-4f) {
            const float inv = speed * rsqrtf(len_sq);
            atk0_vx = dx * inv;
            atk0_vy = dy * inv;
            atk0_vz = dz * inv;
        } else {
            atk0_vx = -side * speed * 0.5f;
            atk0_vy = dir_y * speed * 0.6f;
            atk0_vz = speed * 0.5f;
        }
        atk0_yaw = atan2f(by - atk0_y, bx - atk0_x) + rand_float(rng, -0.2f, 0.2f);
        atk0_pitch = rand_float(rng, 0.25f, 0.75f);
        atk0_roll = rand_float(rng, -0.3f, 0.3f);
    }

    write_ball_state_clean(
        ball,
        env_idx,
        bx, by, bz,
        bvx, bvy, bvz,
        rand_float(rng, -2.0f, 2.0f),
        rand_float(rng, -2.0f, 2.0f),
        rand_float(rng, -2.0f, 2.0f));

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;
        const uint32_t team_car_idx = (cars_per_env > 1U) ? (c / 2U) : c;

        if (team == atk_team && team_car_idx == 0U) {
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(atk0_yaw, atk0_pitch, atk0_roll);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                atk0_x, atk0_y, atk0_z,
                atk0_vx, atk0_vy, atk0_vz,
                q,
                0.0f, 0.0f, 0.0f,
                atk0_boost,
                false,
                false,
                Float3{0.0f, 0.0f, 0.0f},
                true,
                0.2f);
        } else if (team == atk_team) {
            const float cx = rand_float(rng, -2200.0f, 2200.0f);
            const float cy = dir_y * rand_float(rng, -1500.0f, 1000.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
            const float speed = rand_float(rng, 300.0f, 1100.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        } else {
            const float cx = rand_float(rng, -1400.0f, 1400.0f);
            const float cy = dir_y * rand_float(rng, 3500.0f, 4800.0f);
            const float outward_yaw = (dir_y > 0.0f) ? (-0.5f * kPi) : (0.5f * kPi);
            const float yaw = outward_yaw + rand_float(rng, -0.4f, 0.4f);
            const float speed = rand_float(rng, 0.0f, 600.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        }
    }
}

__device__ __forceinline__ void apply_double_tap_setup_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const uint8_t atk_team = (cars_per_env == 1U) ? 0U : static_cast<uint8_t>(curand(&rng) & 1U);
    const float dir_y = (atk_team == 0U) ? 1.0f : -1.0f;

    const float bx = rand_float(rng, -1600.0f, 1600.0f);
    const float by = dir_y * rand_float(rng, 2400.0f, 3900.0f);
    const float bz = rand_float(rng, 850.0f, 1500.0f);

    const float tx = rand_float(rng, -900.0f, 900.0f);
    const float ty = dir_y * 5050.0f;
    const float tz = rand_float(rng, 850.0f, 1450.0f);

    const float dx = tx - bx;
    const float dy = ty - by;
    const float dz = tz - bz;
    const float len_sq = dx * dx + dy * dy + dz * dz;
    const float ball_speed = rand_float(rng, 1300.0f, 2200.0f);
    float bvx = 0.0f;
    float bvy = dir_y * ball_speed;
    float bvz = 0.0f;
    if (len_sq > 1e-4f) {
        const float inv = ball_speed * rsqrtf(len_sq);
        bvx = dx * inv;
        bvy = dy * inv;
        bvz = dz * inv;
    }

    write_ball_state_clean(
        ball,
        env_idx,
        bx, by, bz,
        bvx, bvy, bvz,
        rand_float(rng, -3.0f, 3.0f),
        rand_float(rng, -3.0f, 3.0f),
        rand_float(rng, -3.0f, 3.0f));

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;
        const uint32_t team_car_idx = (cars_per_env > 1U) ? (c / 2U) : c;

        if (team == atk_team && team_car_idx == 0U) {
            const float cx = clampf(bx + rand_float(rng, -500.0f, 500.0f), -3500.0f, 3500.0f);
            const float cy = clampf(by - dir_y * rand_float(rng, 600.0f, 1300.0f), -4700.0f, 4700.0f);
            const float cz = rand_float(rng, 450.0f, 1100.0f);

            const float yaw = atan2f(ty - cy, tx - cx) + rand_float(rng, -0.25f, 0.25f);
            const float pitch = rand_float(rng, 0.15f, 0.55f);
            const float roll = rand_float(rng, -0.25f, 0.25f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, pitch, roll);
            const rocketsim_cuda::Vec3 heading = q.forward();
            const float speed = rand_float(rng, 800.0f, 1500.0f);

            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, cz,
                heading.x * speed, heading.y * speed, heading.z * speed,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 75.0f, 100.0f),
                false,
                false,
                Float3{0.0f, 0.0f, 0.0f},
                true,
                0.2f);
        } else if (team == atk_team) {
            const float cx = rand_float(rng, -2200.0f, 2200.0f);
            const float cy = dir_y * rand_float(rng, -1200.0f, 1500.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
            const float speed = rand_float(rng, 300.0f, 1100.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        } else {
            const float cx = rand_float(rng, -1200.0f, 1200.0f);
            const float cy = dir_y * rand_float(rng, 4400.0f, 5000.0f);
            const float outward_yaw = (dir_y > 0.0f) ? (-0.5f * kPi) : (0.5f * kPi);
            const float yaw = outward_yaw + rand_float(rng, -0.35f, 0.35f);
            const float speed = rand_float(rng, 0.0f, 500.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        }
    }
}

__device__ __forceinline__ void apply_wall_play_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const float side = (curand(&rng) & 1U) ? 1.0f : -1.0f;

    const float bx = side * rand_float(rng, 3600.0f, 3980.0f);
    const float by = rand_float(rng, -3200.0f, 3200.0f);
    const float bz = rand_float(rng, 250.0f, 1350.0f);
    const float bvx = -side * rand_float(rng, 0.0f, 200.0f);
    const float bvy = rand_float(rng, -900.0f, 900.0f);
    const float bvz = rand_float(rng, -150.0f, 450.0f);

    write_ball_state_clean(
        ball,
        env_idx,
        bx, by, bz,
        bvx, bvy, bvz,
        rand_float(rng, -2.5f, 2.5f),
        rand_float(rng, -2.5f, 2.5f),
        rand_float(rng, -2.5f, 2.5f),
        kSafeBallWallXMax);

    const rocketsim_cuda::Vec3 wall_up(-side, 0.0f, 0.0f);
    const uint32_t car_base = env_idx * cars_per_env;

    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;
        const uint32_t team_car_idx = (cars_per_env > 1U) ? (c / 2U) : c;

        if (team_car_idx == 0U) {
            const float cx = side * kSafeCarWallXMax;
            float y_off = 0.0f;
            if (cars_per_env > 1U) {
                y_off = (team == 0U) ? -rand_float(rng, 250.0f, 600.0f)
                                     : rand_float(rng, 250.0f, 600.0f);
            } else {
                y_off = rand_float(rng, -600.0f, 600.0f);
            }
            const float cy = clampf(by + y_off, -4600.0f, 4600.0f);
            const float cz = clampf(bz + rand_float(rng, -300.0f, 200.0f), 180.0f, 1500.0f);

            float fy = by - cy;
            float fz = bz - cz;
            if (fy * fy + fz * fz < 1e-4f) {
                fy = (team == 0U) ? 1.0f : -1.0f;
                fz = 0.0f;
            }
            const rocketsim_cuda::Vec3 fwd =
                rocketsim_cuda::Vec3(0.0f, fy, fz).normalized(1e-8f);
            const rocketsim_cuda::Quat q = basis_to_quat(fwd, wall_up);
            const float speed = rand_float(rng, 500.0f, 1500.0f);

            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, cz,
                fwd.x * speed, fwd.y * speed, fwd.z * speed,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 40.0f, 100.0f),
                true,
                true,
                Float3{-side, 0.0f, 0.0f},
                false,
                0.0f,
                false,
                false,
                kSafeCarWallXMax);
        } else {
            const float cx = rand_float(rng, -2400.0f, 2400.0f);
            const float cy = rand_float(rng, -2600.0f, 2600.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
            const float speed = rand_float(rng, 300.0f, 1100.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);

            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        }
    }
}

__device__ __forceinline__ void apply_wall_air_dribble_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const uint8_t atk_team = (cars_per_env == 1U) ? 0U : static_cast<uint8_t>(curand(&rng) & 1U);
    const float dir_y = (atk_team == 0U) ? 1.0f : -1.0f;
    const float side = (curand(&rng) & 1U) ? 1.0f : -1.0f;

    // Attacker on the vertical side-wall section (z in [240, 650], 17 uu off x=+-4096).
    const float atk_z = rand_float(rng, 240.0f, 650.0f);
    const float atk_y = rand_float(rng, -2500.0f, 2500.0f);
    const float atk_x = side * kSafeCarWallXMax;
    const rocketsim_cuda::Vec3 wall_up(-side, 0.0f, 0.0f);

    // Climbing tangent along the wall: toward the opponent side + upward.
    const float ty_weight = rand_float(rng, 0.55f, 0.85f);
    const float tz_weight = sqrtf(fmaxf(1.0f - ty_weight * ty_weight, 1e-4f));
    const rocketsim_cuda::Vec3 tangent =
        rocketsim_cuda::Vec3(0.0f, dir_y * ty_weight, tz_weight).normalized(1e-6f);

    // Ball 185-250 uu ahead/above the car, offset off the wall so |x| <= kSafeBallWallXMax.
    const float sep = rand_float(rng, 185.0f, 250.0f);
    const float away_frac = rand_float(rng, 0.55f, 0.78f);
    const float tan_frac = sqrtf(fmaxf(1.0f - away_frac * away_frac, 1e-4f));

    const float bx = atk_x + sep * (away_frac * wall_up.x + tan_frac * tangent.x);
    const float by = atk_y + sep * (away_frac * wall_up.y + tan_frac * tangent.y);
    const float bz = atk_z + sep * (away_frac * wall_up.z + tan_frac * tangent.z);

    const float ball_tan_speed = rand_float(rng, 450.0f, 900.0f);
    const float ball_away_speed = rand_float(rng, 150.0f, 450.0f);
    const float bvx = tangent.x * ball_tan_speed + wall_up.x * ball_away_speed;
    const float bvy = tangent.y * ball_tan_speed + wall_up.y * ball_away_speed;
    const float bvz = tangent.z * ball_tan_speed + wall_up.z * ball_away_speed;

    write_ball_state_clean(
        ball,
        env_idx,
        bx, by, bz,
        bvx, bvy, bvz,
        rand_float(rng, -2.5f, 2.5f),
        rand_float(rng, -2.5f, 2.5f),
        rand_float(rng, -2.5f, 2.5f),
        kSafeBallWallXMax);

    const float car_fwd_speed = rand_float(rng, 450.0f, 1100.0f);
    const float car_away_speed = rand_float(rng, 0.0f, 150.0f);
    const rocketsim_cuda::Quat atk_q = basis_to_quat(tangent, wall_up);
    const float atk_boost = rand_float(rng, 70.0f, 100.0f);

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;
        const uint32_t team_car_idx = (cars_per_env > 1U) ? (c / 2U) : c;

        if (team == atk_team && team_car_idx == 0U) {
            const float cvx = tangent.x * car_fwd_speed + wall_up.x * car_away_speed;
            const float cvy = tangent.y * car_fwd_speed + wall_up.y * car_away_speed;
            const float cvz = tangent.z * car_fwd_speed + wall_up.z * car_away_speed;
            write_car_state_clean(
                cars,
                car_idx,
                team,
                atk_x, atk_y, atk_z,
                cvx, cvy, cvz,
                atk_q,
                0.0f, 0.0f, 0.0f,
                atk_boost,
                true,
                true,
                Float3{-side, 0.0f, 0.0f},
                false,
                0.0f,
                false,
                false,
                kSafeCarWallXMax);
        } else if (team == atk_team) {
            const float cx = rand_float(rng, -1600.0f, 1600.0f);
            const float cy = clampf(
                atk_y - dir_y * rand_float(rng, 600.0f, 1800.0f),
                -4700.0f,
                4700.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
            const float speed = rand_float(rng, 300.0f, 1100.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        } else if (team_car_idx == 0U) {
            const float cx = rand_float(rng, -1200.0f, 1200.0f);
            const float cy = dir_y * rand_float(rng, 4400.0f, 4850.0f);
            const float outward_yaw = (dir_y > 0.0f) ? (-0.5f * kPi) : (0.5f * kPi);
            const float yaw = outward_yaw + rand_float(rng, -0.35f, 0.35f);
            const float speed = rand_float(rng, 0.0f, 600.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        } else {
            const float cx = rand_float(rng, -2200.0f, 2200.0f);
            const float cy = dir_y * rand_float(rng, 2000.0f, 3800.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
            const float speed = rand_float(rng, 300.0f, 1100.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        }
    }
}

__device__ __forceinline__ void apply_backboard_double_tap_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const uint8_t atk_team = (cars_per_env == 1U) ? 0U : static_cast<uint8_t>(curand(&rng) & 1U);
    const float dir_y = (atk_team == 0U) ? 1.0f : -1.0f;

    // Ball starts in flight near the backboard and is aimed to hit the backboard above the
    // crossbar at t_hit in [0.62, 1.15] s (contact plane |y| = 5028.75).
    const float bx = rand_float(rng, -650.0f, 650.0f);
    const float by_abs = rand_float(rng, 4200.0f, 4700.0f);
    const float bz0 = rand_float(rng, 760.0f, 1350.0f);
    const float t_hit = rand_float(rng, 0.62f, 1.15f);
    const float z_hit = rand_float(rng, 800.0f, 1300.0f);
    const float bvx = rand_float(rng, -250.0f, 250.0f);

    const float contact_y = constants::BACK_WALL_Y - constants::BALL_RADIUS;
    const float d_y = fmaxf(contact_y - by_abs, 100.0f);
    const float drag_comp = 1.0f + 0.015f * t_hit;
    const float bvy_abs = d_y * drag_comp / t_hit;
    const float bvz = (z_hit - bz0) / t_hit + 0.5f * 650.0f * t_hit;
    const float by = dir_y * by_abs;
    const float bvy = dir_y * bvy_abs;

    write_ball_state_clean(
        ball,
        env_idx,
        bx, by, bz0,
        bvx, bvy, bvz,
        rand_float(rng, -2.0f, 2.0f),
        rand_float(rng, -2.0f, 2.0f),
        rand_float(rng, -2.0f, 2.0f));

    // Attacker airborne between the ball and midfield, following toward ball/backboard.
    const float gap = rand_float(rng, 550.0f, 1000.0f);
    const float atk_x = clampf(bx + rand_float(rng, -320.0f, 320.0f), -3600.0f, 3600.0f);
    const float atk_y = by - dir_y * gap;
    const float atk_z = rand_float(rng, 320.0f, 740.0f);
    const float atk_yaw = atan2f(by - atk_y, bx - atk_x);
    const float atk_pitch = rand_float(rng, 0.15f, 0.55f);
    const float atk_roll = rand_float(rng, -0.25f, 0.25f);
    const rocketsim_cuda::Quat atk_q = euler_ypr_to_quat(atk_yaw, atk_pitch, atk_roll);
    const float atk_boost = rand_float(rng, 60.0f, 100.0f);

    const float dx = bx - atk_x;
    const float dy = by - atk_y;
    const float dz = bz0 - atk_z;
    const float dist_sq = dx * dx + dy * dy + dz * dz;
    float ux = 0.0f;
    float uy = dir_y;
    float uz = 0.2f;
    if (dist_sq > 1e-4f) {
        const float inv = rsqrtf(dist_sq);
        ux = dx * inv;
        uy = dy * inv;
        uz = dz * inv;
    }
    const float follow_speed = rand_float(rng, 700.0f, 1300.0f);
    const float cvx = clampf(ux * follow_speed, -400.0f, 400.0f);
    const float uy_abs = fmaxf(uy * dir_y, 0.0f);
    // Cap the chase y-speed below the ball's so the car does not catch the ball pre-wall.
    const float cvy_abs = fminf(
        fmaxf(uy_abs * follow_speed, 0.30f * bvy_abs),
        0.60f * bvy_abs);
    const float cvy = dir_y * cvy_abs;
    const float cvz = clampf(uz * follow_speed, -100.0f, 350.0f);

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;
        const uint32_t team_car_idx = (cars_per_env > 1U) ? (c / 2U) : c;

        if (team == atk_team && team_car_idx == 0U) {
            write_car_state_clean(
                cars,
                car_idx,
                team,
                atk_x, atk_y, atk_z,
                cvx, cvy, cvz,
                atk_q,
                0.0f, 0.0f, 0.0f,
                atk_boost,
                false,
                false,
                Float3{0.0f, 0.0f, 0.0f},
                true,
                0.2f);
        } else if (team == atk_team) {
            const float cx = rand_float(rng, -2200.0f, 2200.0f);
            const float cy = dir_y * rand_float(rng, -2500.0f, -200.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
            const float speed = rand_float(rng, 300.0f, 1000.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        } else if (team_car_idx == 0U) {
            const float cx = rand_float(rng, -900.0f, 900.0f);
            const float cy = dir_y * rand_float(rng, 4600.0f, 4880.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.3f, 0.3f);
            const float speed = rand_float(rng, 0.0f, 400.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        } else {
            const float slot = (team_car_idx % 2U == 1U) ? -1.0f : 1.0f;
            const float cx = slot * rand_float(rng, 1400.0f, 2500.0f);
            const float cy = dir_y * rand_float(rng, 4300.0f, 4850.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.35f, 0.35f);
            const float speed = rand_float(rng, 0.0f, 500.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * speed, sinf(yaw) * speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        }
    }
}

__device__ __forceinline__ void apply_hood_flick_musty_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    curandStatePhilox4_32_10_t& rng)
{
    const uint8_t atk_team = (cars_per_env == 1U) ? 0U : static_cast<uint8_t>(curand(&rng) & 1U);
    const float dir_y = (atk_team == 0U) ? 1.0f : -1.0f;
    const bool right_variant = (curand(&rng) & 1U) != 0U;
    const float side_bias = right_variant ? 1.0f : -1.0f;

    const float atk_x = rand_float(rng, -3000.0f, 3000.0f);
    const float atk_y = dir_y * rand_float(rng, 400.0f, 3300.0f);
    const float speed = rand_float(rng, 600.0f, 1300.0f);
    const float base_yaw = (dir_y > 0.0f) ? (0.5f * kPi) : (-0.5f * kPi);
    const float atk_yaw = base_yaw + side_bias * rand_float(rng, 0.05f, 0.25f);
    const bool suspended = (curand_uniform(&rng) < 0.25f);
    const float atk_z = suspended ? rand_float(rng, 22.0f, 55.0f) : kCarRestZ;
    const float atk_boost = rand_float(rng, 55.0f, 100.0f);

    // Ball hovers just above the hood/logo. local_up > 38.085 + 93.25 guarantees no initial
    // hitbox overlap, while center distance stays in ~[137, 156] uu.
    const float local_fwd = rand_float(rng, 35.0f, 60.0f);
    const float local_right =
        side_bias * rand_float(rng, 5.0f, 22.0f) + rand_float(rng, -2.0f, 2.0f);
    const float local_up = rand_float(rng, 133.5f, 142.0f);

    const rocketsim_cuda::Quat atk_q = euler_ypr_to_quat(atk_yaw, 0.0f, 0.0f);
    const rocketsim_cuda::Vec3 fwd = atk_q.forward();
    const rocketsim_cuda::Vec3 right = atk_q.right();

    const float bx = atk_x + fwd.x * local_fwd + right.x * local_right;
    const float by = atk_y + fwd.y * local_fwd + right.y * local_right;
    const float bz = atk_z + local_up;

    const float cvx = fwd.x * speed;
    const float cvy = fwd.y * speed;
    const float lat_jitter = rand_float(rng, -40.0f, 40.0f);
    const float bvx = cvx + right.x * lat_jitter;
    const float bvy = cvy + right.y * lat_jitter;
    const float bvz = rand_float(rng, 0.0f, 60.0f);

    write_ball_state_clean(
        ball,
        env_idx,
        bx, by, bz,
        bvx, bvy, bvz,
        rand_float(rng, -2.0f, 2.0f),
        rand_float(rng, -2.0f, 2.0f),
        rand_float(rng, -2.0f, 2.0f));

    const uint32_t car_base = env_idx * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;
        const uint32_t team_car_idx = (cars_per_env > 1U) ? (c / 2U) : c;

        if (team == atk_team && team_car_idx == 0U) {
            write_car_state_clean(
                cars,
                car_idx,
                team,
                atk_x, atk_y, atk_z,
                cvx, cvy, 0.0f,
                atk_q,
                0.0f, 0.0f, 0.0f,
                atk_boost,
                !suspended,
                false,
                Float3{0.0f, 0.0f, 0.0f},
                suspended,
                suspended ? 0.1f : 0.0f);
        } else if (team == atk_team) {
            const float cx = rand_float(rng, -2200.0f, 2200.0f);
            const float cy = dir_y * rand_float(rng, -2800.0f, -600.0f);
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.4f, 0.4f);
            const float t_speed = rand_float(rng, 300.0f, 1000.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * t_speed, sinf(yaw) * t_speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        } else {
            float cx = rand_float(rng, -900.0f, 900.0f);
            float cy = dir_y * rand_float(rng, 4600.0f, 4880.0f);
            if (team_car_idx == 1U) {
                cx = rand_float(rng, -2200.0f, -1000.0f);
                cy = dir_y * rand_float(rng, 4300.0f, 4800.0f);
            } else if (team_car_idx >= 2U) {
                cx = rand_float(rng, 1000.0f, 2200.0f);
                cy = dir_y * rand_float(rng, 4300.0f, 4800.0f);
            }
            const float yaw = atan2f(by - cy, bx - cx) + rand_float(rng, -0.35f, 0.35f);
            const float o_speed = rand_float(rng, 0.0f, 400.0f);
            const rocketsim_cuda::Quat q = euler_ypr_to_quat(yaw, 0.0f, 0.0f);
            write_car_state_clean(
                cars,
                car_idx,
                team,
                cx, cy, kCarRestZ,
                cosf(yaw) * o_speed, sinf(yaw) * o_speed, 0.0f,
                q,
                0.0f, 0.0f, 0.0f,
                rand_float(rng, 30.0f, 80.0f),
                true);
        }
    }
}

__device__ __forceinline__ void apply_replay_state_env(
    rocketsim_cuda::BallStateSoA& ball,
    rocketsim_cuda::CarStateSoA& cars,
    uint32_t env_idx,
    uint32_t cars_per_env,
    const ReplayDeviceView& replay_view,
    curandStatePhilox4_32_10_t& rng)
{
    if (replay_view.d_states == nullptr || replay_view.total_states == 0U) {
        return;
    }

    float bw[kNumReplayBuckets];
    float bsum = 0.0f;
    for (uint32_t b = 0; b < kNumReplayBuckets; ++b) {
        float w = (replay_view.d_bucket_weights != nullptr) ? replay_view.d_bucket_weights[b] : 1.0f;
        if (!isfinite(w) || w < 0.0f || replay_view.bucket_counts[b] == 0U) {
            w = 0.0f;
        }
        bw[b] = w;
        bsum += w;
    }

    uint32_t state_idx = 0U;
    if (bsum > 0.0f) {
        const float bu = curand_uniform(&rng) * bsum;
        float baccum = 0.0f;
        uint32_t chosen_bucket = 0U;
        for (uint32_t b = 0; b < kNumReplayBuckets; ++b) {
            if (bw[b] <= 0.0f) {
                continue;
            }
            baccum += bw[b];
            chosen_bucket = b;
            if (bu <= baccum) {
                break;
            }
        }
        const uint32_t offset = replay_view.bucket_offsets[chosen_bucket];
        const uint32_t count = replay_view.bucket_counts[chosen_bucket];
        state_idx = offset + (curand(&rng) % count);
    } else {
        state_idx = curand(&rng) % replay_view.total_states;
    }

    if (state_idx >= replay_view.total_states) {
        state_idx %= replay_view.total_states;
    }

    const float* const state_ptr =
        replay_view.d_states +
        static_cast<size_t>(state_idx) * static_cast<size_t>(replay_view.floats_per_state);

    // [0..8] Ball: pos(3), vel(3), ang_vel(3)
    write_ball_state_clean(
        ball,
        env_idx,
        state_ptr[0], state_ptr[1], state_ptr[2],
        state_ptr[3], state_ptr[4], state_ptr[5],
        state_ptr[6], state_ptr[7], state_ptr[8],
        4004.75f,
        5900.0f,
        1956.0f,
        constants::BALL_MAX_SPEED,
        kSafeBallMaxAngVel);

    // [9 + c*14 .. 9 + (c+1)*14 - 1] Car c: pos(3), vel(3), quat(4), ang_vel(3), boost(1)
    const uint32_t car_base = env_idx * cars_per_env;
    const uint32_t num_replay_cars =
        (replay_view.cars_per_env > 0U && replay_view.cars_per_env < cars_per_env)
            ? replay_view.cars_per_env
            : cars_per_env;

    for (uint32_t c = 0; c < num_replay_cars; ++c) {
        const float* const cp =
            state_ptr + kReplayFloatsPerBall + static_cast<size_t>(c) * kReplayFloatsPerCar;
        const uint32_t car_idx = car_base + c;
        const uint8_t team = (cars_per_env > 1U) ? static_cast<uint8_t>(c & 1U) : 0U;

        const float pz = cp[2];
        const bool on_ground = (pz <= 17.5f);
        const rocketsim_cuda::Quat q(cp[6], cp[7], cp[8], cp[9]);

        write_car_state_clean(
            cars,
            car_idx,
            team,
            cp[0], cp[1], pz,
            cp[3], cp[4], cp[5],
            q,
            cp[10], cp[11], cp[12],
            cp[13],
            on_ground,
            false,
            Float3{0.0f, 0.0f, 0.0f},
            false,
            0.0f,
            false,
            false,
            kSafeCarWallXMax);
    }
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
    apply_random_state_env(ball, cars, env_idx, cars_per_env, cfg, local_rng);
    d_rng_states[env_idx * cars_per_env] = local_rng;
}

__global__ void k_apply_curriculum_state_setter(
    rocketsim_cuda::BallStateSoA ball,
    rocketsim_cuda::CarStateSoA cars,
    StateSetterMode mode,
    RandomStateConfig rand_cfg,
    const uint8_t* __restrict__ d_reset_mask,
    curandStatePhilox4_32_10_t* __restrict__ d_rng_states,
    const float* __restrict__ d_mutator_weights,
    ReplayDeviceView replay_view,
    uint32_t num_envs,
    uint32_t cars_per_env)
{
    const uint32_t env_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (env_idx >= num_envs) {
        return;
    }
    if (d_reset_mask != nullptr && d_reset_mask[env_idx] == 0) {
        return;
    }

    curandStatePhilox4_32_10_t local_rng = d_rng_states[env_idx * cars_per_env];

    uint32_t selected_mode = static_cast<uint32_t>(mode);
    if (mode == StateSetterMode::WeightedCurriculum) {
        if (d_mutator_weights == nullptr) {
            d_rng_states[env_idx * cars_per_env] = local_rng;
            return;
        }

        float w[kNumMutators];
        float sum = 0.0f;
        for (uint32_t i = 0; i < kNumMutators; ++i) {
            float wi = d_mutator_weights[i];
            if (!isfinite(wi) || wi < 0.0f) {
                wi = 0.0f;
            }
            w[i] = wi;
        }

        // Null-safe replay masking
        if (replay_view.d_states == nullptr || replay_view.total_states == 0U) {
            w[static_cast<uint32_t>(StateSetterMode::ReplayState)] = 0.0f;
        }

        for (uint32_t i = 0; i < kNumMutators; ++i) {
            sum += w[i];
        }

        if (sum <= 0.0f) {
            // Fallback: leave KickoffState intact
            d_rng_states[env_idx * cars_per_env] = local_rng;
            return;
        }

        const float u = curand_uniform(&local_rng) * sum;
        float accum = 0.0f;
        selected_mode = 0U;
        for (uint32_t i = 0; i < kNumMutators; ++i) {
            if (w[i] <= 0.0f) {
                continue;
            }
            accum += w[i];
            selected_mode = i;
            if (u <= accum) {
                break;
            }
        }
        // Weight indices 0..9 map 1:1 to StateSetterMode 0..9. Weight indices 10..12
        // map to WallAirDribbleState/BackboardDoubleTapState/HoodFlickMustyState
        // (enum values 11..13; enum value 10 is WeightedCurriculum itself).
        if (selected_mode >= 10U) {
            selected_mode += 1U;
        }
    }

    switch (static_cast<StateSetterMode>(selected_mode)) {
        case StateSetterMode::KickoffState:
            break;
        case StateSetterMode::FuzzedKickoffState:
            apply_fuzzed_kickoff_env(cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::RandomState:
            apply_random_state_env(ball, cars, env_idx, cars_per_env, rand_cfg, local_rng);
            break;
        case StateSetterMode::ShotStrikerState:
            apply_shot_striker_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::SaveDefenseState:
            apply_save_defense_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::AerialState:
            apply_aerial_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::AirDribbleSetupState:
            apply_air_dribble_setup_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::DoubleTapSetupState:
            apply_double_tap_setup_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::WallPlayState:
            apply_wall_play_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::ReplayState:
            apply_replay_state_env(ball, cars, env_idx, cars_per_env, replay_view, local_rng);
            break;
        case StateSetterMode::WallAirDribbleState:
            apply_wall_air_dribble_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::BackboardDoubleTapState:
            apply_backboard_double_tap_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        case StateSetterMode::HoodFlickMustyState:
            apply_hood_flick_musty_env(ball, cars, env_idx, cars_per_env, local_rng);
            break;
        default:
            break;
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
    launch_apply_state_setter(
        sim_ctx,
        mode,
        rand_cfg,
        d_reset_mask,
        d_rng_states,
        nullptr,
        ReplayDeviceView{},
        num_envs,
        cars_per_env,
        stream);
}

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
    cudaStream_t stream)
{
    if (num_envs == 0 || cars_per_env == 0) {
        return;
    }

    const uint8_t mode_u8 = static_cast<uint8_t>(mode);
    if (mode_u8 > static_cast<uint8_t>(StateSetterMode::HoodFlickMustyState)) {
        throw std::invalid_argument("Unsupported StateSetterMode value");
    }

    if (mode == StateSetterMode::KickoffState) {
        return;
    }

    if (mode == StateSetterMode::ReplayState &&
        (replay_view.d_states == nullptr || replay_view.total_states == 0U)) {
        return;
    }

    if (!d_rng_states) {
        throw std::invalid_argument("launch_apply_state_setter received null d_rng_states");
    }

    if (mode == StateSetterMode::WeightedCurriculum && d_mutator_weights == nullptr) {
        throw std::invalid_argument(
            "launch_apply_state_setter WeightedCurriculum mode requires non-null d_mutator_weights");
    }

    if ((mode == StateSetterMode::ReplayState || mode == StateSetterMode::WeightedCurriculum) &&
        replay_view.d_states != nullptr && replay_view.total_states > 0U) {
        if (replay_view.cars_per_env != cars_per_env ||
            replay_view.floats_per_state != (kReplayFloatsPerBall + cars_per_env * kReplayFloatsPerCar)) {
            throw std::invalid_argument(
                "ReplayDeviceView cars_per_env/floats_per_state mismatch in launch_apply_state_setter");
        }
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

    constexpr uint32_t kBlockSize = 128;
    const uint32_t grid_size = (num_envs + kBlockSize - 1U) / kBlockSize;
    k_apply_curriculum_state_setter<<<grid_size, kBlockSize, 0, stream>>>(
        sim_ctx.GetBallState(),
        sim_ctx.GetCarState(),
        mode,
        rand_cfg,
        d_reset_mask,
        d_rng_states,
        d_mutator_weights,
        replay_view,
        num_envs,
        cars_per_env);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

} // namespace gigalearn_cuda
