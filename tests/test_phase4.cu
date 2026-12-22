// Phase 4A/4B tests: curriculum mutators, ReplayStateSetter (+CUDA Graph), new rewards,
// zero-sum/spirit, dynamic config parser/clamp/hot-reload. Requires RocketSim (CUDA).
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/replay_setter.cuh"
#include "gigalearn_cuda/state_setter.cuh"
#include "gigalearn_cuda/terminal_reward.cuh"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace gigalearn_cuda;

namespace {

int g_failures = 0;

#define T_CHECK(cond)                                                                   \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ << " : " #cond  \
                      << "\n";                                                          \
            ++g_failures;                                                               \
        }                                                                               \
    } while (false)

template <typename T>
std::vector<T> download(const T* d, std::size_t n, cudaStream_t s) {
    std::vector<T> h(n);
    if (n > 0) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    }
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return h;
}

bool finite3(const rocketsim_cuda::Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
float len3(const rocketsim_cuda::Vec3& v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }

void check_state_sane(GpuEnvSet& env, const char* label) {
    const uint32_t E = env.num_envs();
    std::vector<rocketsim_cuda::BallStatePOD> balls(E);
    std::vector<rocketsim_cuda::CarStatePOD> cars(env.total_cars());
    env.sim_context().CopyBallStateToHost(balls.data(), 0, E);
    env.sim_context().CopyCarStateToHost(cars.data(), 0, env.total_cars());
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
    for (uint32_t e = 0; e < E; ++e) {
        const auto& b = balls[e];
        if (!finite3(b.pos) || !finite3(b.vel) || !finite3(b.ang_vel)) {
            std::cerr << label << ": non-finite ball env " << e << "\n";
            ++g_failures;
            return;
        }
        T_CHECK(std::fabs(b.pos.x) <= 4200.0f);
        T_CHECK(std::fabs(b.pos.y) <= 5200.0f);
        T_CHECK(b.pos.z >= 0.0f && b.pos.z <= 2100.0f);
        T_CHECK(len3(b.vel) <= 6000.5f);
        T_CHECK(len3(b.ang_vel) <= 6.01f);
    }
    for (uint32_t c = 0; c < env.total_cars(); ++c) {
        const auto& car = cars[c];
        if (!finite3(car.pos) || !finite3(car.vel) || !finite3(car.ang_vel) ||
            !std::isfinite(car.boost) || !std::isfinite(car.quat.w) || !std::isfinite(car.quat.x) ||
            !std::isfinite(car.quat.y) || !std::isfinite(car.quat.z)) {
            std::cerr << label << ": non-finite car " << c << "\n";
            ++g_failures;
            return;
        }
        T_CHECK(std::fabs(car.pos.x) <= 4200.0f);
        T_CHECK(std::fabs(car.pos.y) <= 5200.0f);
        T_CHECK(car.pos.z >= 0.0f && car.pos.z <= 2100.0f);
        T_CHECK(len3(car.vel) <= 2300.5f);
        T_CHECK(len3(car.ang_vel) <= 5.51f);
        T_CHECK(car.boost >= -0.001f && car.boost <= 100.001f);
        const float q = std::sqrt(car.quat.w * car.quat.w + car.quat.x * car.quat.x +
                                  car.quat.y * car.quat.y + car.quat.z * car.quat.z);
        T_CHECK(std::fabs(q - 1.0f) < 1e-3f);
    }
}

int32_t* alloc_zero_actions(uint32_t total_cars, cudaStream_t s) {
    int32_t* d = nullptr;
    GIGALEARN_CUDA_CHECK(cudaMalloc(&d, total_cars * sizeof(int32_t)));
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d, 0, total_cars * sizeof(int32_t), s));
    return d;
}

// ----------------------------------------------------------------------------
void test_mutators() {
    const StateSetterMode modes[] = {
        StateSetterMode::ShotStrikerState,   StateSetterMode::SaveDefenseState,
        StateSetterMode::AerialState,        StateSetterMode::AirDribbleSetupState,
        StateSetterMode::DoubleTapSetupState, StateSetterMode::WallPlayState,
    };
    const char* names[] = {"shot_striker", "save_defense", "aerial",
                           "air_dribble",  "double_tap",   "wall_play"};
    for (uint32_t cars_per_env : {2U, 4U, 6U}) {
        for (int i = 0; i < 6; ++i) {
            GpuEnvSetConfig cfg{};
            cfg.num_envs = 128;
            cfg.cars_per_env = cars_per_env;
            cfg.seed = 1000 + i;
            cfg.state_setter_mode = modes[i];
            GpuEnvSet env(cfg);
            check_state_sane(env, names[i]);
            env.reset();  // second reset from different RNG counter
            check_state_sane(env, names[i]);
        }
    }
    // Aerial: ball should be high on average; SaveDefense: ball velocity towards own goal.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 256;
        cfg.cars_per_env = 2;
        cfg.state_setter_mode = StateSetterMode::AerialState;
        GpuEnvSet env(cfg);
        std::vector<rocketsim_cuda::BallStatePOD> b(cfg.num_envs);
        env.sim_context().CopyBallStateToHost(b.data(), 0, cfg.num_envs);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        double mz = 0;
        for (auto& x : b) mz += x.pos.z;
        T_CHECK(mz / cfg.num_envs > 400.0);
    }
    // Weighted curriculum: single non-kickoff weight => behaves as that mutator and is sane.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 256;
        cfg.cars_per_env = 4;
        cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
        cfg.mutator_weights = MutatorWeights{};
        for (float& w : cfg.mutator_weights.weights) w = 1.0f;  // all mutators (replay w/o file)
        cfg.mutator_weights.weights[9] = 0.0f;
        GpuEnvSet env(cfg);
        check_state_sane(env, "weighted_all");
        MutatorWeights w{};
        for (float& x : w.weights) x = 0.0f;
        w.weights[5] = 1.0f;
        env.set_mutator_weights(w);
        env.reset();
        check_state_sane(env, "weighted_aerial_only");
        std::vector<rocketsim_cuda::BallStatePOD> b(cfg.num_envs);
        env.sim_context().CopyBallStateToHost(b.data(), 0, cfg.num_envs);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        double mz = 0;
        for (auto& x : b) mz += x.pos.z;
        T_CHECK(mz / cfg.num_envs > 400.0);
    }
}

// ----------------------------------------------------------------------------
std::filesystem::path write_synthetic_glr1(uint32_t cars, uint32_t per_bucket) {
    const uint32_t fps = kReplayFloatsPerBall + kReplayFloatsPerCar * cars;
    ReplayFileHeader h{};
    std::memcpy(h.magic, "GLR1", 4);
    h.version = 1;
    h.cars_per_env = cars;
    h.floats_per_state = fps;
    h.total_states = per_bucket * kNumReplayBuckets;
    for (uint32_t b = 0; b < kNumReplayBuckets; ++b) {
        h.bucket_offsets[b] = b * per_bucket;
        h.bucket_counts[b] = per_bucket;
    }
    std::vector<float> data(static_cast<std::size_t>(h.total_states) * fps, 0.0f);
    for (uint32_t s = 0; s < h.total_states; ++s) {
        float* p = data.data() + static_cast<std::size_t>(s) * fps;
        const uint32_t bucket = s / per_bucket;
        p[0] = 100.0f * static_cast<float>(bucket + 1);  // ball x marks the bucket
        p[1] = 10.0f * static_cast<float>(s % per_bucket);
        p[2] = 500.0f;
        for (uint32_t c = 0; c < cars; ++c) {
            float* q = p + kReplayFloatsPerBall + c * kReplayFloatsPerCar;
            q[0] = -500.0f + 10.0f * c;
            q[1] = -1000.0f;
            q[2] = 17.0f;
            q[6] = 1.0f;  // quat (unit)
            q[13] = 50.0f;
        }
    }
    const auto path = std::filesystem::temp_directory_path() / "gigalearn_phase4_synth.bin";
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    return path;
}

void test_replay() {
    const uint32_t cars = 2;
    const auto path = write_synthetic_glr1(cars, 64);
    GpuEnvSetConfig cfg{};
    cfg.num_envs = 256;
    cfg.cars_per_env = cars;
    cfg.state_setter_mode = StateSetterMode::ReplayState;
    cfg.replay_path = path;
    cfg.replay_bucket_weights.weights[0] = 0.0f;
    cfg.replay_bucket_weights.weights[1] = 1.0f;  // aerial only
    cfg.replay_bucket_weights.weights[2] = 0.0f;
    cfg.replay_bucket_weights.weights[3] = 0.0f;
    cfg.replay_bucket_weights.weights[4] = 0.0f;
    GpuEnvSet env(cfg);
    T_CHECK(env.replay_loaded());

    auto check_bucket = [&](float expected_x) {
        std::vector<rocketsim_cuda::BallStatePOD> b(cfg.num_envs);
        env.sim_context().CopyBallStateToHost(b.data(), 0, cfg.num_envs);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        for (auto& x : b) {
            if (std::fabs(x.pos.x - expected_x) >= 1e-2f) { std::cerr << "replay x=" << x.pos.x << " expected " << expected_x << "\n"; }
            T_CHECK(std::fabs(x.pos.x - expected_x) < 1e-2f);
            T_CHECK(std::isfinite(x.pos.y) && std::isfinite(x.pos.z));
        }
    };
    check_bucket(200.0f);

    // Runtime bucket weight update (device-side, no recompile) => wall bucket.
    ReplayBucketWeights rw{};
    for (float& w : rw.weights) w = 0.0f;
    rw.weights[2] = 1.0f;
    env.set_replay_bucket_weights(rw);
    env.reset();
    check_bucket(300.0f);

    // CUDA Graph compatibility: capture/replay with replay mutator, weight change between replays.
    int32_t* d_actions = alloc_zero_actions(env.total_cars(), env.stream());
    env.step_and_reset_graphed(d_actions);
    env.step_and_reset_graphed(d_actions);
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
    rw.weights[2] = 0.0f;
    rw.weights[4] = 1.0f;
    env.set_replay_bucket_weights(rw);
    for (int i = 0; i < 4; ++i) env.step_and_reset_graphed(d_actions);
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
    check_state_sane(env, "replay_graph");
    GIGALEARN_CUDA_CHECK(cudaFree(d_actions));

    // Invalid files rejected
    bool threw = false;
    try {
        GpuEnvSetConfig bad = cfg;
        bad.replay_path = std::filesystem::temp_directory_path() / "gigalearn_does_not_exist.bin";
        GpuEnvSet e2(bad);
    } catch (const std::exception&) {
        threw = true;
    }
    T_CHECK(threw);
    std::filesystem::remove(path);
}

// ----------------------------------------------------------------------------
std::vector<float> run_rewards(const RewardConfig& rc, StateSetterMode mode, uint32_t cars,
                               int steps, std::vector<float>* sum_per_step = nullptr) {
    GpuEnvSetConfig cfg{};
    cfg.num_envs = 64;
    cfg.cars_per_env = cars;
    cfg.state_setter_mode = mode;
    cfg.reward_config = rc;
    GpuEnvSet env(cfg);
    int32_t* d_actions = alloc_zero_actions(env.total_cars(), env.stream());
    std::vector<float> all;
    for (int s = 0; s < steps; ++s) {
        env.step_and_reset(d_actions);
        auto r = download(env.rewards(), env.total_cars(), env.stream());
        all.insert(all.end(), r.begin(), r.end());
    }
    GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
    return all;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

void test_rewards() {
    struct Case { const char* name; RewardConfig rc; };
    std::vector<Case> cases;
    auto add = [&](const char* n, auto fn) { RewardConfig r{}; fn(r); cases.push_back({n, r}); };
    add("air_touch", [](RewardConfig& r) { r.air_touch.weight = 1.0f; });
    add("air_dribble", [](RewardConfig& r) { r.air_dribble.weight = 1.0f; });
    add("ball_speed", [](RewardConfig& r) { r.ball_speed.weight = 1.0f; });
    add("boost_pickup", [](RewardConfig& r) { r.boost_pickup.weight = 1.0f; });
    add("save_boost", [](RewardConfig& r) { r.save_boost.weight = 1.0f; });
    add("demo", [](RewardConfig& r) { r.demo.weight = 1.0f; r.demo.demoed_scale = -1.0f; });
    add("everything", [](RewardConfig& r) {
        r.goal.weight = 10.0f; r.touch.weight = 1.0f; r.air_touch.weight = 0.5f;
        r.air_dribble.weight = 0.5f; r.ball_speed.weight = 0.1f; r.boost_pickup.weight = 0.1f;
        r.save_boost.weight = 0.1f; r.demo.weight = 0.5f;
        r.velocity_ball_to_goal.weight = 0.5f; r.velocity_player_to_ball.weight = 0.1f;
        r.apply_global_zero_sum(true, 0.3f, 0.5f);
    });
    for (auto& c : cases) {
        for (StateSetterMode m : {StateSetterMode::AerialState, StateSetterMode::AirDribbleSetupState,
                                  StateSetterMode::ShotStrikerState, StateSetterMode::KickoffState}) {
            const auto r = run_rewards(c.rc, m, 4, 24);
            if (!all_finite(r)) {
                std::cerr << "non-finite reward for " << c.name << "\n";
                ++g_failures;
            }
        }
    }
    // Rewards are runtime weights: weight 0 => exactly zero reward from those terms.
    {
        RewardConfig z{};
        const auto r = run_rewards(z, StateSetterMode::AerialState, 2, 8);
        for (float x : r) T_CHECK(x == 0.0f);
    }
    // Rewards that are active must produce some signal in aerial/striker curricula.
    {
        RewardConfig r{};
        r.velocity_ball_to_goal.weight = 1.0f;
        const auto v = run_rewards(r, StateSetterMode::ShotStrikerState, 2, 8);
        double a = 0; for (float x : v) a += std::fabs(x);
        T_CHECK(a > 0.0);
    }
    // Zero-sum (1v1, spirit=0, opp=1): per-env reward sum == 0.
    {
        RewardConfig r{};
        r.velocity_ball_to_goal.weight = 1.0f;
        r.velocity_player_to_ball.weight = 1.0f;
        r.apply_global_zero_sum(true, 0.0f, 1.0f);
        const auto v = run_rewards(r, StateSetterMode::ShotStrikerState, 2, 6);
        for (std::size_t i = 0; i + 1 < v.size(); i += 2) T_CHECK(std::fabs(v[i] + v[i + 1]) < 1e-3f);
    }
    // Spirit=1, 2v2: both teammates get the same reward.
    {
        RewardConfig r{};
        r.velocity_player_to_ball.weight = 1.0f;
        r.apply_global_zero_sum(true, 1.0f, 0.0f);
        const auto v = run_rewards(r, StateSetterMode::RandomState, 4, 6);
        for (std::size_t i = 0; i + 3 < v.size(); i += 4) {
            // Team layout is interleaved: team = car_index & 1.
            T_CHECK(std::fabs(v[i] - v[i + 2]) < 1e-3f);
            T_CHECK(std::fabs(v[i + 1] - v[i + 3]) < 1e-3f);
        }
    }
}

// ----------------------------------------------------------------------------
void test_config() {
    using namespace gigalearn_cuda;
    // Valid parse with all sections.
    const std::string good = R"({
      "version": 7,
      "mutator_weights": {"kickoff": 0.5, "aerial": 2, "wall_play": 1},
      "replay_bucket_weights": {"ground": 1, "aerial": 1, "wall": 0, "save": 0, "pre_goal": 0},
      "reward_weights": {"goal": 10, "air_touch": 0.5, "zero_sum": true, "team_spirit": 0.3},
      "ppo": {"lr": 0.0003, "ent_coef": 0.02, "gamma": 0.995, "gae_lambda": 0.9,
              "clip_range": 0.15, "epochs": 4, "minibatch_size": 8192},
      "self_play": {"chance": 0.5, "snapshot_interval": 100000, "timeout_seconds": 120,
                    "no_touch_timeout": 15}
    })";
    DynamicConfig c = parse_dynamic_config_json(good);
    T_CHECK(c.version == 7);
    T_CHECK(c.mutator_weights.aerial == 2.0f);
    T_CHECK(c.reward_weights.zero_sum);
    T_CHECK(std::fabs(c.ppo.gamma - 0.995f) < 1e-6f);
    T_CHECK(c.ppo.epochs == 4);
    T_CHECK(c.self_play.no_touch_timeout == 15.0f);

    // Round-trip serialize/parse.
    DynamicConfig c2 = parse_dynamic_config_json(serialize_dynamic_config_json(c));
    T_CHECK(c2.version == 7 && c2.mutator_weights.wall_play == 1.0f);

    // Clamping of dangerous values.
    DynamicConfig bad{};
    bad.ppo.lr = 5.0;
    bad.ppo.ent_coef = 100.0f;
    bad.ppo.gamma = 2.0f;
    bad.ppo.gae_lambda = -3.0f;
    bad.ppo.clip_range = 50.0f;
    bad.ppo.epochs = 100000;
    bad.ppo.minibatch_size = -5;
    bad.mutator_weights.aerial = -2.0f;
    bad.reward_weights.goal = 1e30f;
    bad.self_play.chance = 7.0f;
    clamp_dynamic_config(bad);
    T_CHECK(std::isfinite(bad.ppo.lr) && bad.ppo.lr > 0.0 && bad.ppo.lr <= 1e-2);
    T_CHECK(bad.ppo.ent_coef >= 0.0f && bad.ppo.ent_coef <= 1.0f);
    T_CHECK(bad.ppo.gamma > 0.0f && bad.ppo.gamma < 1.0f);
    T_CHECK(bad.ppo.gae_lambda >= 0.0f && bad.ppo.gae_lambda <= 1.0f);
    T_CHECK(bad.ppo.clip_range > 0.0f && bad.ppo.clip_range <= 1.0f);
    T_CHECK(bad.ppo.epochs >= 1 && bad.ppo.epochs <= 64);
    T_CHECK(bad.ppo.minibatch_size >= 1);
    T_CHECK(bad.mutator_weights.aerial >= 0.0f);
    T_CHECK(std::isfinite(bad.reward_weights.goal) && std::fabs(bad.reward_weights.goal) < 1e6f);
    {
        // Non-finite values (NaN / Inf) are rejected outright, never silently applied.
        DynamicConfig nan_cfg{};
        nan_cfg.mutator_weights.kickoff = std::nanf("");
        bool threw_nan = false;
        try { clamp_dynamic_config(nan_cfg); } catch (const std::exception&) { threw_nan = true; }
        T_CHECK(threw_nan);
        DynamicConfig inf_cfg{};
        inf_cfg.reward_weights.air_touch = std::numeric_limits<float>::infinity();
        bool threw_inf = false;
        try { clamp_dynamic_config(inf_cfg); } catch (const std::exception&) { threw_inf = true; }
        T_CHECK(threw_inf);
    }
    T_CHECK(bad.self_play.chance >= 0.0f && bad.self_play.chance <= 1.0f);

    // Malformed JSON must throw (never crash or half-apply).
    for (const char* s : {"", "{", "[1,2", "{\"ppo\": {\"lr\": }}", "{\"ppo\": 5}", "not json"}) {
        bool threw = false;
        try { (void)parse_dynamic_config_json(s); } catch (const std::exception&) { threw = true; }
        T_CHECK(threw);
    }

    // Structural mismatch detection.
    DynamicConfig st{};
    st.structural.hidden_dim = 512;
    st.structural.num_layers = 3;
    DynamicStructuralMetadata active{};
    active.hidden_dim = 256;
    active.num_layers = 3;
    T_CHECK(!detect_structural_mismatches(st, active).empty());
    active.hidden_dim = 512;
    T_CHECK(detect_structural_mismatches(st, active).empty());

    // Pack/unpack round-trip (multi-GPU broadcast payload).
    DynamicConfig pc{};
    pc.version = 9;
    pc.ppo.lr = 1e-3;
    pc.mutator_weights.aerial = 0.7f;
    const PackedDynamicConfig pk = pack_dynamic_config(pc, true, false, 0);
    const DynamicConfig up = unpack_dynamic_config(pk);
    T_CHECK(up.version == 9 && std::fabs(up.ppo.lr - 1e-3) < 1e-12 && up.mutator_weights.aerial == 0.7f);

    // Mapping to device structs.
    T_CHECK(to_mutator_weights(c).weights[5] == 2.0f);

    // File load + hot-reload via mtime/version change.
    const auto path = std::filesystem::temp_directory_path() / "gigalearn_phase4_cfg.json";
    { std::ofstream(path) << good; }
    DynamicConfig f1 = load_dynamic_config_file(path);
    T_CHECK(f1.version == 7);
    const auto t0 = std::filesystem::last_write_time(path);
    std::string good2 = good;
    good2.replace(good2.find("\"version\": 7"), 12, "\"version\": 8");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    { std::ofstream(path) << good2; }
    std::filesystem::last_write_time(path, t0 + std::chrono::seconds(2));
    DynamicConfig f2 = load_dynamic_config_file(path);
    T_CHECK(f2.version == 8);
    std::filesystem::remove(path);
}

// Hot-reload applied to a live env between graph replays without invalidating the graph.
void test_hot_reload_graph() {
    GpuEnvSetConfig cfg{};
    cfg.num_envs = 64;
    cfg.cars_per_env = 2;
    cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
    GpuEnvSet env(cfg);
    int32_t* d_actions = alloc_zero_actions(env.total_cars(), env.stream());
    env.step_and_reset_graphed(d_actions);
    DynamicConfig dc{};
    dc.mutator_weights.aerial = 5.0f;
    dc.reward_weights.air_touch = 0.5f;
    clamp_dynamic_config(dc);
    env.set_mutator_weights(to_mutator_weights(dc));
    RewardConfig rc = to_reward_config(dc);
    env.set_reward_config(rc);
    for (int i = 0; i < 8; ++i) env.step_and_reset_graphed(d_actions);
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
    check_state_sane(env, "hot_reload_graph");
    const auto r = download(env.rewards(), env.total_cars(), env.stream());
    T_CHECK(all_finite(r));
    GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
}

}  // namespace

int main() {
    try {
        test_mutators();
        test_replay();
        test_rewards();
        test_config();
        test_hot_reload_graph();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 2;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "phase4 tests passed\n";
    return 0;
}
