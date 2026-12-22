#include "gigalearn_cuda/learner.hpp"
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/gae.hpp"
#include "gigalearn_cuda/welford_kernel.cuh"

#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace gigalearn_cuda {
namespace {

class CudaEventHandle {
public:
    explicit CudaEventHandle(unsigned int flags = cudaEventDefault) {
        GIGALEARN_CUDA_CHECK(cudaEventCreateWithFlags(&ev_, flags));
    }

    ~CudaEventHandle() noexcept {
        if (ev_ != nullptr) {
            cudaEventDestroy(ev_);
            ev_ = nullptr;
        }
    }

    CudaEventHandle(const CudaEventHandle&) = delete;
    CudaEventHandle& operator=(const CudaEventHandle&) = delete;

    [[nodiscard]] cudaEvent_t get() const noexcept { return ev_; }

private:
    cudaEvent_t ev_ = nullptr;
};

struct AutocastCacheDisableGuard {
    bool prev_enabled = true;

    AutocastCacheDisableGuard()
        : prev_enabled(at::autocast::is_autocast_cache_enabled())
    {
        at::autocast::set_autocast_cache_enabled(false);
        at::autocast::clear_cache();
    }

    ~AutocastCacheDisableGuard() noexcept {
        at::autocast::set_autocast_cache_enabled(prev_enabled);
        at::autocast::clear_cache();
    }

    AutocastCacheDisableGuard(const AutocastCacheDisableGuard&) = delete;
    AutocastCacheDisableGuard& operator=(const AutocastCacheDisableGuard&) = delete;
};

struct RolloutGraphGuard {
    cudaStream_t stream = nullptr;
    std::unique_ptr<at::cuda::CUDAGraph> full_batch_graph;
    std::unique_ptr<at::cuda::CUDAGraph> self_play_graph;

    explicit RolloutGraphGuard(cudaStream_t s) noexcept
        : stream(s) {}

    ~RolloutGraphGuard() noexcept {
        if (stream != nullptr) {
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
                status != cudaStreamCaptureStatusNone)
            {
                cudaGraph_t aborted_graph = nullptr;
                if (cudaStreamEndCapture(stream, &aborted_graph) == cudaSuccess &&
                    aborted_graph != nullptr)
                {
                    cudaGraphDestroy(aborted_graph);
                }
            }
        }
        self_play_graph.reset();
        full_batch_graph.reset();
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
    }

    RolloutGraphGuard(const RolloutGraphGuard&) = delete;
    RolloutGraphGuard& operator=(const RolloutGraphGuard&) = delete;
};

const char* activation_to_string(ModelActivationType type) {
    switch (type) {
    case ModelActivationType::ReLU:
        return "relu";
    case ModelActivationType::LeakyReLU:
        return "leaky_relu";
    case ModelActivationType::Sigmoid:
        return "sigmoid";
    case ModelActivationType::Tanh:
        return "tanh";
    case ModelActivationType::SiLU:
        return "silu";
    case ModelActivationType::GELU:
        return "gelu";
    }
    return "unknown";
}

const char* optim_to_string(ModelOptimType type) {
    switch (type) {
    case ModelOptimType::Adam:
        return "adam";
    case ModelOptimType::AdamW:
        return "adamw";
    }
    return "unknown";
}

std::string json_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 4);
    for (char ch : sv) {
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
        }
        out.push_back(ch);
    }
    return out;
}

class TrainStateJsonParser {
public:
    explicit TrainStateJsonParser(std::string_view sv) : sv_(sv) {}

    void skip_ws() {
        while (pos_ < sv_.size() &&
               std::isspace(static_cast<unsigned char>(sv_[pos_]))) {
            ++pos_;
        }
    }

    char peek() {
        skip_ws();
        if (pos_ >= sv_.size()) {
            throw std::runtime_error("Unexpected end of TRAIN_STATE.json");
        }
        return sv_[pos_];
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= sv_.size() || sv_[pos_] != c) {
            throw std::runtime_error(
                std::string("Expected '") + c + "' in TRAIN_STATE.json");
        }
        ++pos_;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < sv_.size()) {
            const char ch = sv_[pos_++];
            if (ch == '"') {
                return out;
            }
            if (ch == '\\') {
                if (pos_ >= sv_.size()) {
                    throw std::runtime_error("Invalid escape in TRAIN_STATE.json");
                }
                out.push_back(sv_[pos_++]);
            } else {
                out.push_back(ch);
            }
        }
        throw std::runtime_error("Unterminated string in TRAIN_STATE.json");
    }

    int64_t parse_int64() {
        skip_ws();
        const size_t start = pos_;
        while (pos_ < sv_.size()) {
            const char ch = sv_[pos_];
            if (std::isdigit(static_cast<unsigned char>(ch)) || ch == '-' || ch == '+') {
                ++pos_;
            } else {
                break;
            }
        }
        if (pos_ == start) {
            throw std::runtime_error("Expected integer in TRAIN_STATE.json");
        }
        return std::stoll(std::string(sv_.substr(start, pos_ - start)));
    }

    double parse_double() {
        skip_ws();
        const size_t start = pos_;
        if (pos_ < sv_.size() && (sv_[pos_] == '-' || sv_[pos_] == '+')) {
            ++pos_;
        }
        bool has_digit = false;
        while (pos_ < sv_.size() &&
               std::isdigit(static_cast<unsigned char>(sv_[pos_]))) {
            ++pos_;
            has_digit = true;
        }
        if (pos_ < sv_.size() && sv_[pos_] == '.') {
            ++pos_;
            while (pos_ < sv_.size() &&
                   std::isdigit(static_cast<unsigned char>(sv_[pos_]))) {
                ++pos_;
                has_digit = true;
            }
        }
        if (has_digit && pos_ < sv_.size() &&
            (sv_[pos_] == 'e' || sv_[pos_] == 'E')) {
            const size_t exp_start = pos_;
            ++pos_;
            if (pos_ < sv_.size() && (sv_[pos_] == '-' || sv_[pos_] == '+')) {
                ++pos_;
            }
            bool exp_digits = false;
            while (pos_ < sv_.size() &&
                   std::isdigit(static_cast<unsigned char>(sv_[pos_]))) {
                ++pos_;
                exp_digits = true;
            }
            if (!exp_digits) {
                pos_ = exp_start;
            }
        }
        if (!has_digit) {
            throw std::runtime_error("Expected number in TRAIN_STATE.json");
        }
        return std::stod(std::string(sv_.substr(start, pos_ - start)));
    }

    bool parse_bool() {
        skip_ws();
        if (sv_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return true;
        }
        if (sv_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return false;
        }
        throw std::runtime_error("Expected boolean in TRAIN_STATE.json");
    }

    std::vector<int64_t> parse_int64_array() {
        expect('[');
        std::vector<int64_t> result;
        if (peek() == ']') {
            expect(']');
            return result;
        }
        while (true) {
            result.push_back(parse_int64());
            if (peek() == ',') {
                expect(',');
            } else {
                break;
            }
        }
        expect(']');
        return result;
    }

    void skip_value() {
        const char ch = peek();
        if (ch == '"') {
            (void)parse_string();
        } else if (ch == '[') {
            expect('[');
            if (peek() != ']') {
                while (true) {
                    skip_value();
                    if (peek() == ',') {
                        expect(',');
                    } else {
                        break;
                    }
                }
            }
            expect(']');
        } else if (ch == '{') {
            expect('{');
            if (peek() != '}') {
                while (true) {
                    (void)parse_string();
                    expect(':');
                    skip_value();
                    if (peek() == ',') {
                        expect(',');
                    } else {
                        break;
                    }
                }
            }
            expect('}');
        } else {
            while (pos_ < sv_.size() && sv_[pos_] != ',' && sv_[pos_] != '}' &&
                   sv_[pos_] != ']' &&
                   !std::isspace(static_cast<unsigned char>(sv_[pos_]))) {
                ++pos_;
            }
        }
    }

private:
    std::string_view sv_;
    size_t pos_ = 0;
};

struct TrainStateData {
    int64_t update = -1;
    int64_t global_steps = -1;
    int64_t env_steps = -1;
    int64_t total_touches = 0;
    int64_t total_goals = 0;
    std::string mode;
    int64_t obs_dim = -1;
    int64_t num_actions = -1;
    int64_t hidden_dim = -1;
    int64_t layers = -1;
    std::vector<int64_t> policy_layer_sizes;
    std::vector<int64_t> critic_layer_sizes;
    std::string activation;
    std::string optim;
    bool add_layer_norm = false;
    bool has_add_layer_norm = false;
    bool has_shared_head = false;
    bool has_shared_head_flag = false;
    std::vector<int64_t> shared_head_layers;
    bool has_shared_head_layers = false;
    bool normalize_obs = false;
    bool normalize_rewards = false;

    bool residual = false;
    bool has_residual = false;
    std::string lr_schedule = "constant";
    bool has_lr_schedule = false;
    double lr_final = -1.0;
    bool has_lr_final = false;
    double policy_lr = -1.0;
    bool has_policy_lr = false;
    double critic_lr = -1.0;
    bool has_critic_lr = false;
    double shared_head_lr = -1.0;
    bool has_shared_head_lr = false;
    int64_t freeze_policy_updates = 0;
    bool has_freeze_policy_updates = false;
    int64_t policy_frozen_remaining = 0;
    bool has_policy_frozen_remaining = false;
    int64_t guard_updates_since_eval = 0;
    bool has_guard_updates_since_eval = false;
    int64_t guard_last_eval_update = 0;
    bool has_guard_last_eval_update = false;
};

TrainStateData parse_train_state_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.good()) {
        throw std::runtime_error(
            "Checkpoint TRAIN_STATE.json not found or unreadable: " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string content = oss.str();

    TrainStateJsonParser parser(content);
    TrainStateData state{};
    parser.expect('{');
    if (parser.peek() != '}') {
        while (true) {
            const std::string key = parser.parse_string();
            parser.expect(':');
            if (key == "update") {
                state.update = parser.parse_int64();
            } else if (key == "global_steps") {
                state.global_steps = parser.parse_int64();
            } else if (key == "env_steps") {
                state.env_steps = parser.parse_int64();
            } else if (key == "total_touches") {
                state.total_touches = parser.parse_int64();
            } else if (key == "total_goals") {
                state.total_goals = parser.parse_int64();
            } else if (key == "mode") {
                state.mode = parser.parse_string();
            } else if (key == "obs_dim") {
                state.obs_dim = parser.parse_int64();
            } else if (key == "num_actions") {
                state.num_actions = parser.parse_int64();
            } else if (key == "hidden_dim") {
                state.hidden_dim = parser.parse_int64();
            } else if (key == "layers") {
                state.layers = parser.parse_int64();
            } else if (key == "policy_layer_sizes") {
                state.policy_layer_sizes = parser.parse_int64_array();
            } else if (key == "critic_layer_sizes") {
                state.critic_layer_sizes = parser.parse_int64_array();
            } else if (key == "activation") {
                state.activation = parser.parse_string();
            } else if (key == "optim") {
                state.optim = parser.parse_string();
            } else if (key == "add_layer_norm") {
                state.add_layer_norm = parser.parse_bool();
                state.has_add_layer_norm = true;
            } else if (key == "has_shared_head") {
                state.has_shared_head = parser.parse_bool();
                state.has_shared_head_flag = true;
            } else if (key == "shared_head_layers") {
                state.shared_head_layers = parser.parse_int64_array();
                state.has_shared_head_layers = true;
            } else if (key == "normalize_obs") {
                state.normalize_obs = parser.parse_bool();
            } else if (key == "normalize_rewards") {
                state.normalize_rewards = parser.parse_bool();
            } else if (key == "residual") {
                state.residual = parser.parse_bool();
                state.has_residual = true;
            } else if (key == "lr_schedule") {
                state.lr_schedule = parser.parse_string();
                state.has_lr_schedule = true;
            } else if (key == "lr_final") {
                state.lr_final = parser.parse_double();
                state.has_lr_final = true;
            } else if (key == "policy_lr") {
                state.policy_lr = parser.parse_double();
                state.has_policy_lr = true;
            } else if (key == "critic_lr") {
                state.critic_lr = parser.parse_double();
                state.has_critic_lr = true;
            } else if (key == "shared_head_lr") {
                state.shared_head_lr = parser.parse_double();
                state.has_shared_head_lr = true;
            } else if (key == "freeze_policy_updates") {
                state.freeze_policy_updates = parser.parse_int64();
                state.has_freeze_policy_updates = true;
            } else if (key == "policy_frozen_remaining") {
                state.policy_frozen_remaining = parser.parse_int64();
                state.has_policy_frozen_remaining = true;
            } else if (key == "guard_updates_since_eval") {
                state.guard_updates_since_eval = parser.parse_int64();
                state.has_guard_updates_since_eval = true;
            } else if (key == "guard_last_eval_update") {
                state.guard_last_eval_update = parser.parse_int64();
                state.has_guard_last_eval_update = true;
            } else {
                parser.skip_value();
            }

            if (parser.peek() == ',') {
                parser.expect(',');
            } else {
                break;
            }
        }
    }
    parser.expect('}');

    if (state.update < 0 || state.global_steps < 0 || state.env_steps < 0 ||
        state.mode.empty() || state.obs_dim <= 0 || state.num_actions <= 0 ||
        state.hidden_dim <= 0 || state.layers <= 0 || state.activation.empty() ||
        !state.has_add_layer_norm || !state.has_shared_head_flag ||
        !state.has_shared_head_layers) {
        throw std::runtime_error(
            "Checkpoint TRAIN_STATE.json missing required metadata fields: " + path.string());
    }
    if ((state.has_freeze_policy_updates && state.freeze_policy_updates < 0) ||
        (state.has_policy_frozen_remaining && state.policy_frozen_remaining < 0) ||
        (state.has_guard_updates_since_eval && state.guard_updates_since_eval < 0) ||
        (state.has_guard_last_eval_update && state.guard_last_eval_update < 0)) {
        throw std::runtime_error(
            "Checkpoint TRAIN_STATE.json has invalid negative freeze/guard metadata: " +
            path.string());
    }
    return state;
}

void validate_checkpoint_topology(
    const TrainStateData& state,
    const LearnerConfig& cfg,
    const std::string& context)
{
    const int64_t req_hidden_dim = cfg.ppo.policy.layer_sizes.empty()
        ? 0
        : cfg.ppo.policy.layer_sizes.front();
    const int64_t req_layers = static_cast<int64_t>(cfg.ppo.policy.layer_sizes.size());
    if (state.hidden_dim != req_hidden_dim || state.layers != req_layers) {
        throw std::runtime_error(
            context + ": checkpoint policy topology mismatch: checkpoint has hidden_dim=" +
            std::to_string(state.hidden_dim) + ", layers=" + std::to_string(state.layers) +
            ", requested hidden_dim=" + std::to_string(req_hidden_dim) +
            ", layers=" + std::to_string(req_layers));
    }
    if (!state.policy_layer_sizes.empty() &&
        state.policy_layer_sizes != cfg.ppo.policy.layer_sizes) {
        throw std::runtime_error(context + ": checkpoint policy_layer_sizes mismatch");
    }
    if (!state.critic_layer_sizes.empty() &&
        state.critic_layer_sizes != cfg.ppo.critic.layer_sizes) {
        throw std::runtime_error(context + ": checkpoint critic_layer_sizes mismatch");
    }
    const std::string req_activation = activation_to_string(cfg.ppo.policy.activation_type);
    if (state.activation != req_activation) {
        throw std::runtime_error(
            context + ": checkpoint activation mismatch: checkpoint has '" +
            state.activation + "', requested '" + req_activation + "'");
    }
    if (state.residual != cfg.ppo.policy.residual) {
        throw std::runtime_error(
            context + ": checkpoint residual mismatch: checkpoint has " +
            std::string(state.residual ? "true" : "false") + ", requested " +
            std::string(cfg.ppo.policy.residual ? "true" : "false"));
    }
    if (state.add_layer_norm != cfg.ppo.policy.add_layer_norm) {
        throw std::runtime_error(context + ": checkpoint add_layer_norm mismatch");
    }
    const bool req_shared_head = cfg.ppo.shared_head.is_valid();
    if (state.has_shared_head != req_shared_head ||
        state.shared_head_layers != cfg.ppo.shared_head.layer_sizes) {
        throw std::runtime_error(context + ": checkpoint shared_head topology mismatch");
    }
    if (state.has_lr_schedule) {
        const std::string req_schedule = lr_schedule_name(cfg.ppo.lr_schedule);
        if (state.lr_schedule != req_schedule) {
            throw std::runtime_error(
                context + ": checkpoint lr_schedule mismatch: checkpoint has '" +
                state.lr_schedule + "', requested '" + req_schedule + "'");
        }
    }
}

std::string format_int_array(const std::vector<int64_t>& vals) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < vals.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << vals[i];
    }
    oss << "]";
    return oss.str();
}

LearnerConfig normalize_learner_config(LearnerConfig cfg) {
    if (cfg.device_id == 0 && cfg.env_config.device_id != 0) {
        cfg.device_id = cfg.env_config.device_id;
    }
    if (cfg.distributed_config.world_size > 1) {
        if (cfg.distributed_config.local_rank != 0 && cfg.device_id == 0) {
            cfg.device_id = cfg.distributed_config.local_rank;
        } else if (cfg.device_id != 0 && cfg.distributed_config.local_rank == 0) {
            cfg.distributed_config.local_rank = cfg.device_id;
        }
        if (cfg.distributed_config.nccl_id_file.empty() && !cfg.save_path.empty()) {
            cfg.distributed_config.nccl_id_file = cfg.save_path / "nccl_unique_id.bin";
        }
    }
    cfg.env_config.device_id = cfg.device_id;

    if (cfg.shared_seed == 42ULL && cfg.env_config.seed != 42ULL && cfg.distributed_config.rank == 0) {
        cfg.shared_seed = cfg.env_config.seed;
    }
    return cfg;
}

DynamicConfig dynamic_config_from_learner_config(const LearnerConfig& cfg) {
    DynamicConfig dyn{};
    dyn.version = cfg.initial_config_version;

    const auto& mw = cfg.env_config.mutator_weights;
    dyn.mutator_weights.kickoff = mw.weights[0];
    dyn.mutator_weights.fuzzed_kickoff = mw.weights[1];
    dyn.mutator_weights.random = mw.weights[2];
    dyn.mutator_weights.shot_striker = mw.weights[3];
    dyn.mutator_weights.save_defense = mw.weights[4];
    dyn.mutator_weights.aerial = mw.weights[5];
    dyn.mutator_weights.air_dribble = mw.weights[6];
    dyn.mutator_weights.double_tap = mw.weights[7];
    dyn.mutator_weights.wall_play = mw.weights[8];
    dyn.mutator_weights.replay = mw.weights[9];
    dyn.mutator_weights.wall_air_dribble = mw.weights[10];
    dyn.mutator_weights.backboard_double_tap = mw.weights[11];
    dyn.mutator_weights.hood_flick_musty = mw.weights[12];

    const auto& rbw = cfg.env_config.replay_bucket_weights;
    dyn.replay_bucket_weights.ground = rbw.weights[0];
    dyn.replay_bucket_weights.aerial = rbw.weights[1];
    dyn.replay_bucket_weights.wall = rbw.weights[2];
    dyn.replay_bucket_weights.save = rbw.weights[3];
    dyn.replay_bucket_weights.pre_goal = rbw.weights[4];

    const auto& rc = cfg.env_config.reward_config;
    dyn.reward_weights.goal = rc.goal.weight;
    dyn.reward_weights.concede_scale = rc.goal.concede_scale;
    dyn.reward_weights.touch = rc.touch.weight;
    dyn.reward_weights.shot = rc.event.shot_w;
    dyn.reward_weights.save = rc.event.save_w;
    dyn.reward_weights.assist = rc.event.assist_w;
    dyn.reward_weights.velocity_ball_to_goal = rc.velocity_ball_to_goal.weight;
    dyn.reward_weights.velocity_player_to_ball = rc.velocity_player_to_ball.weight;
    dyn.reward_weights.align_ball_goal = rc.align_ball_goal.weight;
    dyn.reward_weights.air_touch = rc.air_touch.weight;
    dyn.reward_weights.air_dribble = rc.air_dribble.weight;
    dyn.reward_weights.ball_speed = rc.ball_speed.weight;
    dyn.reward_weights.boost_pickup = rc.boost_pickup.weight;
    dyn.reward_weights.save_boost = rc.save_boost.weight;
    dyn.reward_weights.demo = rc.demo.weight;
    dyn.reward_weights.demoed_scale = rc.demo.demoed_scale;
    dyn.reward_weights.zero_sum = rc.touch.zero_sum.enabled;
    dyn.reward_weights.team_spirit = rc.touch.zero_sum.team_spirit;
    dyn.reward_weights.opponent_scale = rc.touch.zero_sum.opponent_scale;
    dyn.reward_weights.flip_reset = rc.flip_reset.weight;
    dyn.reward_weights.double_tap = rc.double_tap.weight;
    dyn.reward_weights.double_tap_goal = rc.double_tap_goal.weight;
    dyn.reward_weights.musty_flick = rc.musty_flick.weight;
    dyn.reward_weights.mechanical_goal = rc.mechanical_goal.weight;
    dyn.reward_weights.air_time = rc.air_time.weight;
    dyn.penalty_weights.spin_without_touch = rc.penalty_spin_without_touch.weight;

    dyn.ppo.lr = cfg.ppo.policy_lr;
    dyn.ppo.policy_lr = cfg.ppo.policy_lr;
    dyn.ppo.critic_lr = cfg.ppo.critic_lr;
    dyn.ppo.shared_head_lr = cfg.ppo.shared_head_lr >= 0.0
        ? cfg.ppo.shared_head_lr
        : std::min(cfg.ppo.policy_lr, cfg.ppo.critic_lr);
    dyn.ppo.ent_coef = cfg.ppo.ent_coef;
    dyn.ppo.gamma = cfg.ppo.gamma;
    dyn.ppo.gae_lambda = cfg.ppo.gae_lambda;
    dyn.ppo.clip_range = cfg.ppo.clip_coef;
    dyn.ppo.epochs = cfg.ppo.epochs;
    dyn.ppo.minibatch_size = cfg.ppo.minibatch_size;
    dyn.ppo.vf_coef = cfg.ppo.vf_coef;
    dyn.ppo.max_grad_norm = cfg.ppo.max_grad_norm;

    dyn.self_play.chance = cfg.policy_versions.train_against_old_chance;
    dyn.self_play.snapshot_interval = cfg.policy_versions.steps_per_version;
    dyn.self_play.timeout_seconds = cfg.env_config.terminal_config.use_timeout
        ? cfg.env_config.terminal_config.timeout_seconds
        : 300.0f;
    dyn.self_play.no_touch_timeout = cfg.env_config.terminal_config.use_no_touch
        ? cfg.env_config.terminal_config.no_touch_max_time
        : 0.0f;
    dyn.self_play.pool_fraction = cfg.policy_versions.pool_fraction;
    dyn.self_play.pool_sampling = cfg.policy_versions.pool_sampling;

    return dyn;
}

std::string utc_iso8601_now() {
    const std::time_t now = std::time(nullptr);
    std::tm utc_tm{};
#if defined(_WIN32)
    gmtime_s(&utc_tm, &now);
#else
    gmtime_r(&now, &utc_tm);
#endif
    std::array<char, 32> buf{};
    const size_t n = std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
    return std::string(buf.data(), n);
}

bool read_file_text_if_exists(const std::filesystem::path& path, std::string& out_text) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || !std::filesystem::is_regular_file(path, ec)) {
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        return false;
    }
    out_text = oss.str();
    return true;
}

bool is_safe_single_subdir(std::string_view name) {
    if (name.empty() || name == "." || name == "..") {
        return false;
    }
    for (char ch : name) {
        if (ch == '/' || ch == '\\') {
            return false;
        }
    }
    return true;
}

void write_json_number_or_null(std::ostream& os, double v) {
    if (std::isfinite(v)) {
        os << v;
    } else {
        os << "null";
    }
}

} // namespace

Learner::Learner(LearnerConfig config)
    : config_(normalize_learner_config(std::move(config)))
    , distributed_(config_.distributed_config)
{
    if (!torch::cuda::is_available()) {
        throw std::runtime_error("Learner: CUDA GPU is required for GigaLearn-CUDA training");
    }

    int device_count = 0;
    GIGALEARN_CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (config_.device_id < 0 || config_.device_id >= device_count) {
        throw std::invalid_argument(
            "Learner: device_id=" + std::to_string(config_.device_id) +
            " out of range for device_count=" + std::to_string(device_count));
    }
    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(config_.device_id));

    if (config_.total_steps <= 0) {
        throw std::invalid_argument("Learner: total_steps must be > 0");
    }
    if (config_.freeze_policy_updates < 0) {
        throw std::invalid_argument("Learner: freeze_policy_updates must be >= 0");
    }
    if (config_.eval_only && !config_.guard_eval.enabled) {
        throw std::invalid_argument("--eval-only requires --guard-eval");
    }
    if (!config_.init_policy_weights.empty() && !config_.resume_path.empty()) {
        throw std::invalid_argument(
            "--init-policy-weights and --resume are mutually exclusive; "
            "pass only one of them");
    }
    if (config_.log_interval_updates <= 0) {
        throw std::invalid_argument("Learner: log_interval_updates must be > 0");
    }
    if (config_.min_obs_std <= 0.0f || config_.max_obs_mean_range < 0.0f) {
        throw std::invalid_argument("Learner: invalid observation normalization bounds");
    }
    if (config_.render_env_idx < -1) {
        throw std::invalid_argument("Learner: render_env_idx must be >= -1");
    }
    if (config_.render_env_idx >= 0) {
        if (config_.render_env_idx >= static_cast<int32_t>(config_.env_config.num_envs)) {
            throw std::invalid_argument(
                "Learner: render_env_idx must be < num_envs");
        }
        if (!std::isfinite(config_.render_fps) || config_.render_fps < 0.0) {
            throw std::invalid_argument(
                "Learner: render_fps must be finite and >= 0");
        }
    }

    const int rank = distributed_.rank();
    const bool is_rank0 = (rank == 0);

    if (config_.guard_eval.enabled) {
        validate_guard_eval_config(config_.guard_eval, config_.env_config.cars_per_env);
    }

    policy_frozen_remaining_ = config_.freeze_policy_updates;

    config_.env_config.seed =
        config_.shared_seed + static_cast<uint64_t>(rank) * 1000ULL;
    config_.env_config.device_id = config_.device_id;

    if (!is_rank0) {
        config_.policy_versions.save_versions = false;
        config_.policy_versions.skill.enabled = false;
        config_.policy_versions.guard_eval.enabled = false;
        config_.guard_eval.enabled = false;
        config_.render_env_idx = -1;
    }
    config_.policy_versions.guard_eval = config_.guard_eval;

    active_structural_.mode = config_.mode;
    active_structural_.num_envs = config_.env_config.num_envs;
    active_structural_.rollout_steps = config_.ppo.rollout_steps;
    active_structural_.hidden_dim = config_.ppo.policy.layer_sizes.empty()
        ? 0
        : config_.ppo.policy.layer_sizes.front();
    active_structural_.num_layers =
        static_cast<int64_t>(config_.ppo.policy.layer_sizes.size());
    active_structural_.layer_norm = config_.ppo.policy.add_layer_norm;

    active_dynamic_cfg_ = dynamic_config_from_learner_config(config_);
    active_config_version_ = config_.initial_config_version;

    if (!config_.config_path.empty() && is_rank0) {
        std::string raw_cfg;
        if (read_file_text_if_exists(config_.config_path, raw_cfg)) {
            config_last_contents_ = raw_cfg;
            if (!config_.config_applied_on_init) {
                const DynamicConfig dyn = parse_dynamic_config_json(raw_cfg);
                for (const std::string& warn : detect_structural_mismatches(dyn, active_structural_)) {
                    std::cerr << "[Config Warning] " << warn << '\n';
                }
                apply_dynamic_config_runtime(dyn, /*update_env_set=*/false);
                if (!config_.force_state_setter_mode) {
                    config_.env_config.state_setter_mode = StateSetterMode::WeightedCurriculum;
                }
            }
        } else if (!config_.config_applied_on_init) {
            throw std::runtime_error(
                "Learner: config_path does not exist: " + config_.config_path.string());
        }
    }

    const bool use_policy_versions =
        config_.policy_versions.save_versions ||
        config_.policy_versions.train_against_old ||
        config_.policy_versions.skill.enabled ||
        config_.guard_eval.enabled ||
        !config_.policy_versions.opponent_pool.empty();

    if ((config_.policy_versions.train_against_old || config_.policy_versions.skill.enabled) &&
        (config_.env_config.cars_per_env < 2U || (config_.env_config.cars_per_env % 2U) != 0U))
    {
        throw std::invalid_argument(
            "Learner: self-play and ELO skill tracking require even cars_per_env >= 2 (1v1/2v2/3v3)");
    }

    if (config_.policy_versions.save_versions && config_.policy_versions.versions_dir.empty()) {
        config_.policy_versions.versions_dir = !config_.save_path.empty()
            ? (config_.save_path / "policy_versions")
            : (std::filesystem::path("checkpoints") / "policy_versions");
    }

    torch::manual_seed(config_.shared_seed);
    torch::cuda::manual_seed_all(config_.shared_seed);

    // ADR-003: Construct env_set_ FIRST (so it outlives all Torch objects on destruction).
    env_set_ = std::make_unique<GpuEnvSet>(config_.env_config);
    env_view_ = std::make_unique<TorchEnvView>(*env_set_);

    c10::cuda::CUDAStreamGuard stream_guard(env_view_->cuda_stream());

    const int64_t obs_dim = static_cast<int64_t>(env_set_->obs_dim());
    const int64_t num_actions = static_cast<int64_t>(env_set_->num_actions());

    buffer_ = std::make_unique<ExperienceBuffer>(
        config_.ppo.rollout_steps,
        static_cast<int64_t>(env_set_->num_envs()),
        static_cast<int64_t>(env_set_->cars_per_env()),
        obs_dim,
        num_actions,
        env_view_->device(),
        /*allocate_raw_returns=*/config_.normalize_rewards);

    if (config_.normalize_rewards) {
        return_stat_ = std::make_unique<WelfordStat>(env_view_->device());
    }
    if (config_.normalize_obs) {
        obs_stat_ = std::make_unique<BatchedWelfordStat>(obs_dim, env_view_->device());
    }

    ppo_ = std::make_unique<PPOLearner>(
        obs_dim,
        num_actions,
        config_.ppo,
        env_view_->device());

    // Phase 5B: load BC/IL policy (+ shared_head) weights before the guard
    // anchor clone, frozen-opponent clone and optional resume logic so the
    // initial anchor and all downstream snapshots see the imported weights.
    if (!config_.init_policy_weights.empty()) {
        (void)load_policy_weights_npz(
            config_.init_policy_weights,
            ppo_->models(),
            obs_dim,
            num_actions,
            config_.mode);
    }

    if (use_policy_versions) {
        policy_version_manager_ = std::make_unique<PolicyVersionManager>(
            config_.policy_versions,
            config_.env_config,
            obs_dim,
            num_actions,
            env_view_->device());

        if (!config_.policy_versions.opponent_pool.empty()) {
            (void)policy_version_manager_->load_opponent_pool(
                ppo_->models(), config_.mode);
        }

        if (config_.policy_versions.train_against_old) {
            frozen_opponent_models_ = PolicyVersionManager::clone_policy_models(
                ppo_->models(),
                env_view_->device());
        }
        if (config_.guard_eval.enabled && config_.resume_path.empty()) {
            // Fresh run: anchor all anchor modes to the initial policy snapshot.
            policy_version_manager_->init_or_update_guard_anchor(ppo_->models());
        }
    }

    if (is_rank0 && config_.render_env_idx >= 0) {
        vis_sender_ = std::make_unique<RocketSimVisSender>(config_.render_config);
    }

    if (!config_.resume_path.empty()) {
        load_checkpoint(config_.resume_path);
    }

    if (distributed_.is_distributed()) {
        if (!config_.config_path.empty() && !config_.config_applied_on_init) {
            PackedDynamicConfig packed = pack_dynamic_config(
                active_dynamic_cfg_,
                /*has_config_update=*/true,
                /*has_rollback_request=*/false,
                /*rollback_request_id=*/0);
            distributed_.broadcast_bytes(&packed, sizeof(packed), env_set_->stream());
            if (!is_rank0) {
                const DynamicConfig dyn = unpack_dynamic_config(packed);
                apply_dynamic_config_runtime(dyn, /*update_env_set=*/true);
                if (!config_.force_state_setter_mode) {
                    env_set_->set_state_setter_mode(StateSetterMode::WeightedCurriculum);
                }
            }
        }
        distributed_.broadcast_models(ppo_->models(), env_set_->stream());
        if (frozen_opponent_models_) {
            PolicyVersionManager::copy_policy_weights(
                ppo_->models(),
                *frozen_opponent_models_);
        }
    }
}

Learner::~Learner() noexcept {
    // ADR-003 strict teardown order (reverse of declaration):
    // 1. Destroy non-stream render/versioning objects and all LibTorch models, stats, buffers, and view.
    vis_sender_.reset();
    policy_version_manager_.reset();
    frozen_opponent_models_.reset();
    ppo_.reset();
    obs_stat_.reset();
    return_stat_.reset();
    buffer_.reset();
    env_view_.reset();

    // 2. Synchronize stream and destroy NCCL communicator BEFORE destroying env_set_/stream_.
    distributed_.shutdown(env_set_ ? env_set_->stream() : nullptr);

    // 3. Drain the GpuEnvSet stream and flush CUDACachingAllocator before destroying stream_.
    if (env_set_) {
        (void)cudaStreamSynchronize(env_set_->stream());
        c10::cuda::CUDACachingAllocator::emptyCache();
        env_set_.reset();
    }
}

void Learner::save_checkpoint(const std::filesystem::path& folder) const {
    if (folder.empty()) {
        throw std::invalid_argument("Learner::save_checkpoint: folder path cannot be empty");
    }

    c10::cuda::CUDAStreamGuard stream_guard(env_view_->cuda_stream());
    std::filesystem::create_directories(folder);

    ppo_->save_to(folder);

    if (obs_stat_) {
        obs_stat_->save(folder / "OBS_STAT.json", env_set_->stream());
    }
    if (return_stat_) {
        return_stat_->save(folder / "RETURN_STAT.json", env_set_->stream());
    }
    if (policy_version_manager_) {
        if (config_.policy_versions.save_versions) {
            policy_version_manager_->save_versions();
        }
        const std::filesystem::path ratings_path = folder / "SKILL_RATINGS.json";
        std::ofstream r_ofs(ratings_path, std::ios::binary | std::ios::trunc);
        if (!r_ofs.good()) {
            throw std::runtime_error(
                "Learner::save_checkpoint: failed to open " + ratings_path.string());
        }
        r_ofs << policy_version_manager_->ratings_to_json() << '\n';
        if (!r_ofs.good()) {
            throw std::runtime_error(
                "Learner::save_checkpoint: failed writing " + ratings_path.string());
        }
        if (policy_version_manager_->pool_size() > 0) {
            policy_version_manager_->save_pool_state(folder);
        }
    }

    if (config_.guard_eval.enabled && policy_version_manager_ &&
        policy_version_manager_->has_guard_anchor()) {
        policy_version_manager_->save_guard_anchor(folder);
    }

    const int64_t hidden_dim = config_.ppo.policy.layer_sizes.empty()
        ? 0
        : config_.ppo.policy.layer_sizes.front();
    const int64_t layers = static_cast<int64_t>(config_.ppo.policy.layer_sizes.size());

    const std::filesystem::path state_path = folder / "TRAIN_STATE.json";
    std::ofstream ofs(state_path, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) {
        throw std::runtime_error(
            "Learner::save_checkpoint: failed to open " + state_path.string());
    }

    const double saved_lr_final = config_.ppo.lr_final >= 0.0
        ? config_.ppo.lr_final
        : config_.ppo.policy_lr;
    const double saved_shared_head_lr = config_.ppo.shared_head_lr >= 0.0
        ? config_.ppo.shared_head_lr
        : std::min(config_.ppo.policy_lr, config_.ppo.critic_lr);

    ofs << std::setprecision(17);
    ofs << "{\n"
        << "  \"update\": " << current_update_ << ",\n"
        << "  \"global_steps\": " << global_steps_ << ",\n"
        << "  \"env_steps\": " << env_steps_ << ",\n"
        << "  \"total_touches\": " << total_touches_ << ",\n"
        << "  \"total_goals\": " << total_goals_ << ",\n"
        << "  \"mode\": \"" << json_escape(config_.mode) << "\",\n"
        << "  \"obs_dim\": " << env_set_->obs_dim() << ",\n"
        << "  \"num_actions\": " << env_set_->num_actions() << ",\n"
        << "  \"hidden_dim\": " << hidden_dim << ",\n"
        << "  \"layers\": " << layers << ",\n"
        << "  \"policy_layer_sizes\": " << format_int_array(config_.ppo.policy.layer_sizes) << ",\n"
        << "  \"critic_layer_sizes\": " << format_int_array(config_.ppo.critic.layer_sizes) << ",\n"
        << "  \"activation\": \"" << activation_to_string(config_.ppo.policy.activation_type) << "\",\n"
        << "  \"optim\": \"" << optim_to_string(config_.ppo.policy.optim_type) << "\",\n"
        << "  \"add_layer_norm\": " << (config_.ppo.policy.add_layer_norm ? "true" : "false") << ",\n"
        << "  \"residual\": " << (config_.ppo.policy.residual ? "true" : "false") << ",\n"
        << "  \"has_shared_head\": " << (config_.ppo.shared_head.is_valid() ? "true" : "false") << ",\n"
        << "  \"shared_head_layers\": " << format_int_array(config_.ppo.shared_head.layer_sizes) << ",\n"
        << "  \"lr_schedule\": \"" << lr_schedule_name(config_.ppo.lr_schedule) << "\",\n"
        << "  \"lr_final\": " << saved_lr_final << ",\n"
        << "  \"policy_lr\": " << config_.ppo.policy_lr << ",\n"
        << "  \"critic_lr\": " << config_.ppo.critic_lr << ",\n"
        << "  \"shared_head_lr\": " << saved_shared_head_lr << ",\n"
        << "  \"freeze_policy_updates\": " << config_.freeze_policy_updates << ",\n"
        << "  \"policy_frozen_remaining\": " << policy_frozen_remaining_ << ",\n"
        << "  \"normalize_obs\": " << (config_.normalize_obs ? "true" : "false") << ",\n"
        << "  \"normalize_rewards\": " << (config_.normalize_rewards ? "true" : "false") << ",\n"
        << "  \"guard_updates_since_eval\": " << guard_updates_since_eval_ << ",\n"
        << "  \"guard_last_eval_update\": " << guard_last_eval_update_ << "\n"
        << "}\n";

    if (!ofs.good()) {
        throw std::runtime_error(
            "Learner::save_checkpoint: failed writing " + state_path.string());
    }
}

void Learner::apply_dynamic_config_runtime(const DynamicConfig& dyn, bool update_env_set) {
    active_dynamic_cfg_ = dyn;
    active_config_version_ = dyn.version;

    config_.env_config.mutator_weights = to_mutator_weights(dyn);
    config_.env_config.replay_bucket_weights = to_replay_bucket_weights(dyn);
    apply_dynamic_config(dyn, config_.env_config.reward_config, config_.env_config.terminal_config);

    if (update_env_set && env_set_) {
        env_set_->set_mutator_weights(config_.env_config.mutator_weights);
        env_set_->set_replay_bucket_weights(config_.env_config.replay_bucket_weights);
        env_set_->set_reward_config(config_.env_config.reward_config);
        env_set_->set_terminal_config(config_.env_config.terminal_config);
    }

    config_.ppo.policy_lr =
        dyn.ppo.policy_lr >= 0.0 ? dyn.ppo.policy_lr : dyn.ppo.lr;
    config_.ppo.critic_lr =
        dyn.ppo.critic_lr >= 0.0 ? dyn.ppo.critic_lr : dyn.ppo.lr;
    config_.ppo.shared_head_lr =
        dyn.ppo.shared_head_lr >= 0.0 ? dyn.ppo.shared_head_lr : dyn.ppo.lr;
    config_.ppo.ent_coef = dyn.ppo.ent_coef;
    config_.ppo.gamma = dyn.ppo.gamma;
    config_.ppo.gae_lambda = dyn.ppo.gae_lambda;
    config_.ppo.clip_coef = dyn.ppo.clip_range;
    config_.ppo.epochs = dyn.ppo.epochs;
    config_.ppo.minibatch_size = dyn.ppo.minibatch_size;
    config_.ppo.vf_coef = dyn.ppo.vf_coef;
    config_.ppo.max_grad_norm = dyn.ppo.max_grad_norm;
    if (ppo_) {
        ppo_->apply_dynamic_config(dyn.ppo);
    }

    config_.policy_versions.train_against_old_chance = dyn.self_play.chance;
    config_.policy_versions.steps_per_version = dyn.self_play.snapshot_interval;
    const float pool_fraction = std::clamp(dyn.self_play.pool_fraction, 0.0f, 1.0f);
    config_.policy_versions.pool_fraction = pool_fraction;
    config_.policy_versions.pool_sampling = dyn.self_play.pool_sampling;
    if (policy_version_manager_) {
        policy_version_manager_->set_self_play_params(
            dyn.self_play.chance,
            dyn.self_play.snapshot_interval);
        policy_version_manager_->set_pool_params(
            pool_fraction,
            dyn.self_play.pool_sampling);
    }
}

void Learner::poll_and_apply_dynamic_updates(cudaStream_t stream) {
    const bool is_rank0 = (distributed_.rank() == 0);
    bool has_config_update = false;
    bool has_rollback_request = false;
    int64_t rollback_request_id = 0;
    std::string rollback_target = "best";
    DynamicConfig pending_dyn = active_dynamic_cfg_;

    if (is_rank0) {
        if (!config_.config_path.empty()) {
            std::string raw_cfg;
            if (read_file_text_if_exists(config_.config_path, raw_cfg) &&
                raw_cfg != config_last_contents_) {
                try {
                    const DynamicConfig parsed = parse_dynamic_config_json(raw_cfg);
                    for (const std::string& warn :
                         detect_structural_mismatches(parsed, active_structural_)) {
                        std::cerr << "[HotReload Warning] " << warn << '\n';
                    }
                    pending_dyn = parsed;
                    has_config_update = true;
                    config_last_contents_ = std::move(raw_cfg);
                } catch (const std::exception& e) {
                    config_last_contents_ = std::move(raw_cfg);
                    std::cerr << "[HotReload Warning] Ignoring invalid config '"
                              << config_.config_path.string() << "': " << e.what() << '\n';
                }
            }
        }

        if (!config_.save_path.empty()) {
            const std::filesystem::path rb_path = config_.save_path / "rollback_request.json";
            std::string raw_rb;
            if (read_file_text_if_exists(rb_path, raw_rb)) {
                try {
                    const json::JsonValue rb_json = json::JsonValue::parse(raw_rb);
                    if (rb_json.is_object()) {
                        int64_t req_id = 0;
                        if (const auto* id_val = rb_json.find("request_id")) {
                            req_id = id_val->as_int64();
                        }
                        std::string target = "best";
                        if (const auto* tgt_val = rb_json.find("target")) {
                            target = tgt_val->as_string();
                        }
                        if (req_id > last_rollback_request_id_ && is_safe_single_subdir(target)) {
                            const std::filesystem::path target_state =
                                config_.save_path / target / "TRAIN_STATE.json";
                            std::error_code ec;
                            if (std::filesystem::exists(target_state, ec)) {
                                has_rollback_request = true;
                                rollback_request_id = req_id;
                                rollback_target = std::move(target);
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    std::cerr << "[Rollback Warning] Ignoring malformed rollback_request.json: "
                              << e.what() << '\n';
                }
            }
        }
    }

    if (!has_config_update && !has_rollback_request && !distributed_.is_distributed()) {
        return;
    }

    PackedDynamicConfig packed = pack_dynamic_config(
        pending_dyn,
        has_config_update,
        has_rollback_request,
        rollback_request_id);

    if (distributed_.is_distributed()) {
        distributed_.broadcast_bytes(&packed, sizeof(packed), stream);
    }

    if (packed.has_config_update != 0U) {
        const DynamicConfig dyn = unpack_dynamic_config(packed);
        apply_dynamic_config_runtime(dyn, /*update_env_set=*/true);
        if (is_rank0) {
            std::cout << "[HotReload] Applied config version=" << dyn.version
                      << " (lr=" << dyn.ppo.lr
                      << ", ent_coef=" << dyn.ppo.ent_coef
                      << ", epochs=" << dyn.ppo.epochs
                      << ", mb=" << dyn.ppo.minibatch_size << ")\n";
        }
    }

    if (packed.has_rollback_request != 0U) {
        const std::filesystem::path rb_dir = config_.save_path / rollback_target;
        std::error_code ec;
        if (is_rank0 || std::filesystem::exists(rb_dir / "TRAIN_STATE.json", ec)) {
            rollback_to_checkpoint(rb_dir);
        }
        if (distributed_.is_distributed()) {
            distributed_.broadcast_models(ppo_->models(), stream);
        }
        if (is_rank0) {
            last_rollback_request_id_ = packed.rollback_request_id;
            std::filesystem::remove(config_.save_path / "rollback_request.json", ec);
            std::cout << "[Rollback] Restored weights, optimizers, and Welford stats from "
                      << rb_dir.string() << " (request_id=" << packed.rollback_request_id
                      << ", preserving update=" << current_update_
                      << ", global_steps=" << global_steps_ << ")\n";
        }
    }
}

void Learner::load_checkpoint(const std::filesystem::path& folder) {
    if (!std::filesystem::is_directory(folder)) {
        throw std::runtime_error(
            "Learner::load_checkpoint: directory does not exist: " + folder.string());
    }

    const TrainStateData state = parse_train_state_file(folder / "TRAIN_STATE.json");

    if (state.mode != config_.mode) {
        throw std::runtime_error(
            "Checkpoint mode mismatch: checkpoint has '" + state.mode +
            "', requested '" + config_.mode + "'");
    }
    if (state.obs_dim != static_cast<int64_t>(env_set_->obs_dim())) {
        throw std::runtime_error(
            "Checkpoint obs_dim mismatch: checkpoint has " + std::to_string(state.obs_dim) +
            ", environment has " + std::to_string(env_set_->obs_dim()));
    }
    if (state.num_actions != static_cast<int64_t>(env_set_->num_actions())) {
        throw std::runtime_error(
            "Checkpoint num_actions mismatch: checkpoint has " +
            std::to_string(state.num_actions) + ", environment has " +
            std::to_string(env_set_->num_actions()));
    }

    validate_checkpoint_topology(state, config_, "Learner::load_checkpoint");

    const int64_t full_batch_size = buffer_->max_total_samples();
    const int64_t min_batch_size = config_.policy_versions.train_against_old
        ? (full_batch_size / 2)
        : full_batch_size;
    if (!config_.eval_only) {
        if (state.global_steps >= config_.total_steps) {
            throw std::invalid_argument(
                "--total-steps (" + std::to_string(config_.total_steps) +
                ") must exceed resumed global_steps (" + std::to_string(state.global_steps) + ")");
        }
        const int64_t remaining_steps = config_.total_steps - state.global_steps;
        if (remaining_steps < min_batch_size) {
            throw std::invalid_argument(
                "Remaining steps (" + std::to_string(remaining_steps) +
                ") must be >= batch_size (" + std::to_string(min_batch_size) +
                ") to execute at least one resumed update");
        }
    }

    c10::cuda::CUDAStreamGuard stream_guard(env_view_->cuda_stream());
    ppo_->load_from(folder);

    if (policy_version_manager_ && config_.guard_eval.enabled) {
        const bool loaded_anchor = policy_version_manager_->load_guard_anchor(folder, ppo_->models());
        if (!loaded_anchor ||
            config_.guard_eval.anchor == GuardEvalConfig::Anchor::Checkpoint) {
            policy_version_manager_->init_or_update_guard_anchor(ppo_->models());
        }
    }

    if (obs_stat_) {
        const std::filesystem::path obs_stat_path = folder / "OBS_STAT.json";
        if (!std::filesystem::exists(obs_stat_path)) {
            throw std::runtime_error(
                "Checkpoint missing OBS_STAT.json required by --normalize-obs: " +
                obs_stat_path.string());
        }
        obs_stat_->load(obs_stat_path, env_set_->stream());
    }
    if (return_stat_) {
        const std::filesystem::path ret_stat_path = folder / "RETURN_STAT.json";
        if (!std::filesystem::exists(ret_stat_path)) {
            throw std::runtime_error(
                "Checkpoint missing RETURN_STAT.json required by --normalize-rew: " +
                ret_stat_path.string());
        }
        return_stat_->load(ret_stat_path, env_set_->stream());
    }
    if (policy_version_manager_) {
        const std::filesystem::path ratings_path = folder / "SKILL_RATINGS.json";
        if (std::filesystem::exists(ratings_path)) {
            std::ifstream r_ifs(ratings_path, std::ios::binary);
            if (!r_ifs.good()) {
                throw std::runtime_error(
                    "Learner::load_checkpoint: failed to open " + ratings_path.string());
            }
            std::ostringstream r_oss;
            r_oss << r_ifs.rdbuf();
            policy_version_manager_->ratings_from_json(r_oss.str());
        }
        if (policy_version_manager_->pool_size() > 0) {
            (void)policy_version_manager_->load_pool_state(folder);
        }
        if (!config_.policy_versions.versions_dir.empty() &&
            std::filesystem::exists(config_.policy_versions.versions_dir))
        {
            (void)policy_version_manager_->load_versions(ppo_->models(), state.global_steps);
        }
    }

    current_update_ = state.update;
    global_steps_ = state.global_steps;
    env_steps_ = state.env_steps;
    total_touches_ = state.total_touches;
    total_goals_ = state.total_goals;
    policy_frozen_remaining_ = state.has_policy_frozen_remaining
        ? state.policy_frozen_remaining
        : config_.freeze_policy_updates;
    guard_updates_since_eval_ = state.has_guard_updates_since_eval
        ? state.guard_updates_since_eval
        : 0;
    guard_last_eval_update_ = state.has_guard_last_eval_update
        ? state.guard_last_eval_update
        : 0;
}

void Learner::rollback_to_checkpoint(const std::filesystem::path& folder) {
    if (!std::filesystem::is_directory(folder)) {
        throw std::runtime_error(
            "Learner::rollback_to_checkpoint: directory does not exist: " + folder.string());
    }

    const TrainStateData state = parse_train_state_file(folder / "TRAIN_STATE.json");
    if (state.mode != config_.mode ||
        state.obs_dim != static_cast<int64_t>(env_set_->obs_dim()) ||
        state.num_actions != static_cast<int64_t>(env_set_->num_actions())) {
        throw std::runtime_error(
            "Learner::rollback_to_checkpoint: incompatible checkpoint topology at " +
            folder.string());
    }
    validate_checkpoint_topology(state, config_, "Learner::rollback_to_checkpoint");

    c10::cuda::CUDAStreamGuard stream_guard(env_view_->cuda_stream());
    ppo_->load_from(folder);

    if (policy_version_manager_ && config_.guard_eval.enabled) {
        // Prefer the persisted anchor from the rollback checkpoint; fall back to the
        // just-loaded policy if the anchor is missing (Checkpoint mode always refreshes).
        const bool loaded_anchor = policy_version_manager_->load_guard_anchor(folder, ppo_->models());
        if (!loaded_anchor ||
            config_.guard_eval.anchor == GuardEvalConfig::Anchor::Checkpoint) {
            policy_version_manager_->init_or_update_guard_anchor(ppo_->models());
        }
    }

    if (policy_version_manager_ && policy_version_manager_->pool_size() > 0) {
        (void)policy_version_manager_->load_pool_state(folder);
    }

    if (obs_stat_) {
        const std::filesystem::path obs_stat_path = folder / "OBS_STAT.json";
        if (std::filesystem::exists(obs_stat_path)) {
            obs_stat_->load(obs_stat_path, env_set_->stream());
        }
    }
    if (return_stat_) {
        const std::filesystem::path ret_stat_path = folder / "RETURN_STAT.json";
        if (std::filesystem::exists(ret_stat_path)) {
            return_stat_->load(ret_stat_path, env_set_->stream());
        }
    }
    if (config_.guard_eval.enabled) {
        guard_updates_since_eval_ = state.has_guard_updates_since_eval
            ? state.guard_updates_since_eval
            : 0;
        guard_last_eval_update_ = state.has_guard_last_eval_update
            ? state.guard_last_eval_update
            : 0;
    }
}

TrainSummary Learner::run_eval_only() {
    const bool is_rank0 = (distributed_.rank() == 0);
    if (!is_rank0) {
        // Non-rank0 processes already constructed their env/models and completed
        // constructor-time collectives; guard evaluation is rank-0 local only.
        TrainSummary summary{};
        summary.updates = 0;
        summary.active_config_version = active_config_version_;
        return summary;
    }

    if (!config_.guard_eval.enabled) {
        throw std::invalid_argument("--eval-only requires --guard-eval");
    }
    if (!policy_version_manager_) {
        throw std::runtime_error(
            "Learner::run_eval_only: PolicyVersionManager is not initialized");
    }

    c10::cuda::CUDAStreamGuard stream_guard(env_view_->cuda_stream());
    const GuardEvalResult guard_result = policy_version_manager_->run_guard_eval(
        ppo_->models(),
        obs_stat_.get(),
        config_.ppo.policy_temperature,
        config_.min_obs_std,
        config_.max_obs_mean_range);
    if (!guard_result.ran) {
        throw std::runtime_error("Learner::run_eval_only: guard evaluation did not run");
    }

    const MechanicEventCounters& c = guard_result.counters;
    const double air_time_pct = c.total_agent_steps > 0U
        ? 100.0 * static_cast<double>(c.air_steps) /
              static_cast<double>(c.total_agent_steps)
        : 0.0;
    const double spin_without_touch_pct = c.total_agent_steps > 0U
        ? 100.0 * static_cast<double>(c.spin_without_touch_steps) /
              static_cast<double>(c.total_agent_steps)
        : 0.0;

    int64_t nan_count = 0;
    auto check_finite = [&nan_count](double v) {
        if (!std::isfinite(v)) {
            ++nan_count;
        }
    };
    check_finite(static_cast<double>(guard_result.win_rate));
    check_finite(guard_result.air_dribble_per_min);
    check_finite(guard_result.flip_reset_per_min);
    check_finite(guard_result.double_tap_per_min);
    check_finite(guard_result.musty_per_min);
    check_finite(guard_result.mechanical_goal_pct);
    check_finite(guard_result.freestyle_score);
    check_finite(guard_result.touches_per_min);
    check_finite(guard_result.aerial_touch_pct);
    check_finite(air_time_pct);
    check_finite(spin_without_touch_pct);

    const auto alloc_stats = c10::cuda::CUDACachingAllocator::getDeviceStats(
        static_cast<c10::DeviceIndex>(env_set_->device_index()));
    const double vram_allocated_mb =
        static_cast<double>(alloc_stats.allocated_bytes[static_cast<size_t>(
            c10::CachingAllocator::StatType::AGGREGATE)].current) /
        (1024.0 * 1024.0);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    GIGALEARN_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const double vram_driver_used_mb =
        static_cast<double>(total_bytes - free_bytes) / (1024.0 * 1024.0);
    check_finite(vram_allocated_mb);
    check_finite(vram_driver_used_mb);

    TrainSummary summary{};
    summary.updates = 0;
    summary.global_steps = global_steps_;
    summary.env_steps = env_steps_;
    summary.total_touches = total_touches_;
    summary.total_goals = total_goals_;
    summary.vram_allocated_mb = vram_allocated_mb;
    summary.vram_driver_used_mb = vram_driver_used_mb;
    summary.nan_count = nan_count;
    summary.active_config_version = active_config_version_;
    summary.elo_rating = policy_version_manager_->current_elo();
    summary.has_guard = true;
    summary.guard_winrate = guard_result.win_rate;
    summary.guard_freestyle_score = guard_result.freestyle_score;
    summary.guard_episodes = guard_result.episodes;
    summary.guard_eval_ran = true;

    // Concise key=value summary line.
    std::printf(
        "eval-only | guard_winrate=%.4f | guard_freestyle=%.4f | guard_episodes=%u | "
        "guard_air_dribble_per_min=%.4f | guard_flip_reset_per_min=%.4f | "
        "guard_double_tap_per_min=%.4f | guard_musty_per_min=%.4f | "
        "guard_mechanical_goal_pct=%.2f | touches_per_min=%.2f | aerial_touch_pct=%.2f | "
        "air_time_pct=%.2f | "
        "spin_without_touch_pct=%.2f | mechanical_goals=%llu | total_goals=%llu | "
        "total_agent_steps=%llu | nan_count=%lld | vram_mb=%.1f (gpu_used=%.1f)",
        static_cast<double>(guard_result.win_rate),
        guard_result.freestyle_score,
        guard_result.episodes,
        guard_result.air_dribble_per_min,
        guard_result.flip_reset_per_min,
        guard_result.double_tap_per_min,
        guard_result.musty_per_min,
        guard_result.mechanical_goal_pct,
        guard_result.touches_per_min,
        guard_result.aerial_touch_pct,
        air_time_pct,
        spin_without_touch_pct,
        static_cast<unsigned long long>(c.mechanical_goals),
        static_cast<unsigned long long>(c.total_goals),
        static_cast<unsigned long long>(c.total_agent_steps),
        static_cast<long long>(nan_count),
        vram_allocated_mb,
        vram_driver_used_mb);
    if (!config_.eval_report_path.empty()) {
        std::printf(" | eval_report=%s", config_.eval_report_path.string().c_str());
    }
    std::printf("\n");
    std::fflush(stdout);

    if (!config_.eval_report_path.empty()) {
        auto jnum = [](double v) {
            if (!std::isfinite(v)) {
                return json::JsonValue(nullptr);
            }
            return json::JsonValue(v);
        };
        auto ji64 = [](int64_t v) { return json::JsonValue(v); };
        auto int_array = [](const std::vector<int64_t>& vals) {
            json::JsonValue::Array arr;
            arr.reserve(vals.size());
            for (int64_t v : vals) {
                arr.emplace_back(v);
            }
            return json::JsonValue(std::move(arr));
        };
        const bool shared_head_present =
            ppo_->models().get("shared_head") != nullptr;
        json::JsonValue::Object root;
        root.emplace("mode", json::JsonValue(config_.mode));
        root.emplace("obs_dim", ji64(env_set_->obs_dim()));
        root.emplace("num_actions", ji64(env_set_->num_actions()));
        root.emplace("eval_episodes", ji64(static_cast<int64_t>(guard_result.episodes)));
        root.emplace("guard_episodes", ji64(static_cast<int64_t>(guard_result.episodes)));
        root.emplace("guard_evaluated", json::JsonValue(true));
        root.emplace("guard_winrate", jnum(static_cast<double>(guard_result.win_rate)));
        root.emplace("guard_freestyle_score", jnum(guard_result.freestyle_score));
        root.emplace("guard_air_dribble_per_min", jnum(guard_result.air_dribble_per_min));
        root.emplace("guard_flip_reset_per_min", jnum(guard_result.flip_reset_per_min));
        root.emplace("guard_double_tap_per_min", jnum(guard_result.double_tap_per_min));
        root.emplace("guard_musty_per_min", jnum(guard_result.musty_per_min));
        root.emplace("guard_mechanical_goal_pct", jnum(guard_result.mechanical_goal_pct));
        root.emplace("guard_wins", ji64(static_cast<int64_t>(guard_result.wins)));
        root.emplace("guard_losses", ji64(static_cast<int64_t>(guard_result.losses)));
        root.emplace("guard_draws", ji64(static_cast<int64_t>(guard_result.draws)));
        root.emplace("air_time_pct", jnum(air_time_pct));
        root.emplace("spin_without_touch_pct", jnum(spin_without_touch_pct));
        root.emplace("touches", ji64(static_cast<int64_t>(guard_result.touches)));
        root.emplace(
            "aerial_touches",
            ji64(static_cast<int64_t>(guard_result.aerial_touches)));
        root.emplace("touches_per_min", jnum(guard_result.touches_per_min));
        root.emplace("aerial_touch_pct", jnum(guard_result.aerial_touch_pct));
        root.emplace("air_dribble_events", ji64(static_cast<int64_t>(c.air_dribble_events)));
        root.emplace("flip_reset_events", ji64(static_cast<int64_t>(c.flip_reset_events)));
        root.emplace("double_tap_events", ji64(static_cast<int64_t>(c.double_tap_events)));
        root.emplace("double_tap_goals", ji64(static_cast<int64_t>(c.double_tap_goals)));
        root.emplace("musty_flick_events", ji64(static_cast<int64_t>(c.musty_flick_events)));
        root.emplace("mechanical_goals", ji64(static_cast<int64_t>(c.mechanical_goals)));
        root.emplace("air_steps", ji64(static_cast<int64_t>(c.air_steps)));
        root.emplace(
            "spin_without_touch_steps",
            ji64(static_cast<int64_t>(c.spin_without_touch_steps)));
        root.emplace(
            "total_agent_steps",
            ji64(static_cast<int64_t>(c.total_agent_steps)));
        root.emplace("total_goals", ji64(static_cast<int64_t>(c.total_goals)));
        root.emplace(
            "steps_executed",
            ji64(static_cast<int64_t>(guard_result.steps_executed)));
        root.emplace("nan_count", ji64(nan_count));
        root.emplace("nan_free", json::JsonValue(nan_count == 0));
        root.emplace("vram_allocated_mb", jnum(vram_allocated_mb));
        root.emplace("vram_driver_used_mb", jnum(vram_driver_used_mb));
        root.emplace("policy_layers", int_array(config_.ppo.policy.layer_sizes));
        root.emplace("critic_layers", int_array(config_.ppo.critic.layer_sizes));
        root.emplace(
            "shared_head_layers",
            int_array(shared_head_present
                          ? config_.ppo.shared_head.layer_sizes
                          : std::vector<int64_t>{}));
        root.emplace(
            "activation",
            json::JsonValue(
                std::string(activation_to_string(config_.ppo.policy.activation_type))));
        root.emplace("layer_norm", json::JsonValue(config_.ppo.policy.add_layer_norm));
        root.emplace("residual", json::JsonValue(config_.ppo.policy.residual));
        root.emplace("shared_head", json::JsonValue(shared_head_present));
        root.emplace("normalize_obs", json::JsonValue(config_.normalize_obs));

        const std::string report_text =
            json::JsonValue(std::move(root)).dump(/*pretty=*/true, 2) + "\n";
        const std::filesystem::path report_path = config_.eval_report_path;
        const std::filesystem::path parent = report_path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        std::filesystem::path tmp_path = report_path;
        tmp_path += ".tmp";
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) {
                throw std::runtime_error(
                    "Learner::run_eval_only: failed to open eval report temp file: " +
                    tmp_path.string());
            }
            ofs << report_text;
            ofs.flush();
            if (!ofs.good()) {
                throw std::runtime_error(
                    "Learner::run_eval_only: failed writing eval report temp file: " +
                    tmp_path.string());
            }
        }
        std::error_code ec;
        std::filesystem::remove(report_path, ec);
        std::filesystem::rename(tmp_path, report_path, ec);
        if (ec) {
            std::error_code cleanup_ec;
            std::filesystem::remove(tmp_path, cleanup_ec);
            throw std::runtime_error(
                "Learner::run_eval_only: failed to finalize eval report: " +
                report_path.string());
        }
    }

    if (nan_count > 0) {
        throw std::runtime_error(
            "Learner::run_eval_only: non-finite guard evaluation metric detected (nan_count=" +
            std::to_string(nan_count) + ")");
    }
    return summary;
}

TrainSummary Learner::run() {
    c10::cuda::CUDAStreamGuard stream_guard(env_view_->cuda_stream());

    if (config_.eval_only) {
        return run_eval_only();
    }

    const cudaStream_t stream = env_set_->stream();
    const torch::Device device = env_view_->device();
    const int64_t T = buffer_->rollout_steps();
    const int64_t N = buffer_->num_envs();
    const int64_t C = buffer_->cars_per_env();
    const int64_t B = buffer_->max_batch_agents();
    const int64_t half_B = B / 2;
    const int64_t obs_dim = buffer_->obs_dim();
    const int64_t num_actions = buffer_->num_actions();
    const int64_t full_batch_size = buffer_->max_total_samples();

    const int64_t start_update = current_update_;
    const int64_t nominal_target_updates = (!config_.resume_path.empty())
        ? (start_update + (config_.total_steps - global_steps_) / full_batch_size)
        : std::max<int64_t>(1, config_.total_steps / full_batch_size);

    // Pre-create non-owning env_view_ tensors once (fixed device addresses).
    const torch::Tensor env_obs_view = env_view_->obs();
    const torch::Tensor env_masks_view = env_view_->action_masks();
    const torch::Tensor env_rewards_view = env_view_->rewards();
    const torch::Tensor env_terminated_view = env_view_->terminated();
    const torch::Tensor env_truncated_view = env_view_->truncated();
    const torch::Tensor env_touches_view = env_view_->delta_touches_i32();
    const torch::Tensor env_is_goal_view = env_view_->is_goal();

    // Pre-allocated static VRAM scratch & accumulators (zero per-step allocations).
    const auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(device);
    const auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    const auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(device);

    torch::Tensor actions_i32_buf = torch::empty({B}, i32_opts);
    torch::Tensor norm_obs_buf;
    if (config_.normalize_obs) {
        norm_obs_buf = torch::empty({B, obs_dim}, f32_opts);
    }

    torch::Tensor new_team_obs_buf;
    torch::Tensor old_team_obs_buf;
    torch::Tensor new_team_masks_buf;
    torch::Tensor old_team_masks_buf;
    if (config_.policy_versions.train_against_old) {
        new_team_obs_buf = torch::empty({half_B, obs_dim}, f32_opts);
        old_team_obs_buf = torch::empty({half_B, obs_dim}, f32_opts);
        new_team_masks_buf = torch::empty({half_B, num_actions}, u8_opts);
        old_team_masks_buf = torch::empty({half_B, num_actions}, u8_opts);
    }

    torch::Tensor step_idx_buf;
    int64_t* d_step_idx = nullptr;
    if (config_.use_cuda_graph) {
        step_idx_buf = torch::zeros({1}, i64_opts);
        d_step_idx = step_idx_buf.data_ptr<int64_t>();
    }

    torch::Tensor touches_acc = torch::zeros({}, i64_opts);
    torch::Tensor goals_acc = torch::zeros({}, i64_opts);
    torch::Tensor reward_sum_acc = torch::zeros({}, f32_opts);

    // Pre-allocated GPU telemetry accumulators (zeroed once per update, downloaded once per update).
    torch::Tensor blue_goals_acc = torch::zeros({}, i64_opts);
    torch::Tensor orange_goals_acc = torch::zeros({}, i64_opts);
    torch::Tensor aerial_touches_acc = torch::zeros({}, i64_opts);
    torch::Tensor shots_acc = torch::zeros({}, i64_opts);
    torch::Tensor shot_speed_sum_acc = torch::zeros({}, f32_opts);
    torch::Tensor demos_acc = torch::zeros({}, i64_opts);
    torch::Tensor supersonic_acc = torch::zeros({}, i64_opts);
    torch::Tensor boost_sum_acc = torch::zeros({}, f32_opts);

    StepTelemetryAccumulators telemetry_acc{};
    telemetry_acc.d_blue_goals = blue_goals_acc.data_ptr<int64_t>();
    telemetry_acc.d_orange_goals = orange_goals_acc.data_ptr<int64_t>();
    telemetry_acc.d_aerial_touches = aerial_touches_acc.data_ptr<int64_t>();
    telemetry_acc.d_shots = shots_acc.data_ptr<int64_t>();
    telemetry_acc.d_shot_speed_sum = shot_speed_sum_acc.data_ptr<float>();
    telemetry_acc.d_demos = demos_acc.data_ptr<int64_t>();
    telemetry_acc.d_supersonic_count = supersonic_acc.data_ptr<int64_t>();
    telemetry_acc.d_boost_sum = boost_sum_acc.data_ptr<float>();

    const auto& ball_soa = env_set_->sim_context().GetBallState();
    const auto& car_soa = env_set_->sim_context().GetCarState();
    const float telemetry_aerial_min_z =
        (config_.env_config.reward_config.air_touch.min_height > 0.0f)
            ? config_.env_config.reward_config.air_touch.min_height
            : 250.0f;

    const bool is_rank0 = (distributed_.rank() == 0);
    std::ofstream metrics_ofs;
    if (is_rank0 && !config_.metrics_path.empty()) {
        const auto parent = config_.metrics_path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        const std::ios::openmode mode = (start_update == 0 && config_.resume_path.empty())
            ? (std::ios::binary | std::ios::trunc)
            : (std::ios::binary | std::ios::app);
        metrics_ofs.open(config_.metrics_path, mode);
        if (!metrics_ofs.is_open()) {
            throw std::runtime_error(
                "Learner::run: failed to open metrics file: " + config_.metrics_path.string());
        }
    }

    RolloutGraphGuard graph_guard(stream);
    CudaEventHandle rollout_start_ev;
    CudaEventHandle rollout_end_ev;
    CudaEventHandle update_end_ev;

    cudaDeviceProp dev_prop{};
    GIGALEARN_CUDA_CHECK(cudaGetDeviceProperties(&dev_prop, env_set_->device_index()));

    const int64_t eff_mb = std::min(config_.ppo.minibatch_size, full_batch_size);
    if (is_rank0) {
        std::cout << "GigaLearn-CUDA Pure-GPU PPO | device=" << dev_prop.name
                  << " (cuda:" << env_set_->device_index() << ") | mode=" << config_.mode
                  << " (N=" << N << ", C=" << C << ", T=" << T
                  << ", batch=" << full_batch_size << ", mb=" << eff_mb
                  << ", epochs=" << config_.ppo.epochs
                  << ", graph=" << (config_.use_cuda_graph ? "on" : "off")
                  << ", amp=" << amp_mode_name(config_.ppo.amp_mode)
                  << ", self_play=" << (config_.policy_versions.train_against_old ? "on" : "off")
                  << ", world_size=" << distributed_.world_size()
                  << ", updates=" << start_update << "->" << nominal_target_updates
                  << ", obs_dim=" << obs_dim
                  << ", actions=" << num_actions << ")\n";
    }

    TrainSummary summary{};
    int64_t total_amp_overflow_skips = 0;
    bool any_guard_eval = false;
    GuardEvalResult last_guard_result{};
    auto update_guard_anchor_for_best = [this]() {
        if (config_.guard_eval.enabled &&
            config_.guard_eval.anchor == GuardEvalConfig::Anchor::Best &&
            policy_version_manager_) {
            policy_version_manager_->init_or_update_guard_anchor(ppo_->models());
        }
    };

    const float effective_reward_clip =
        config_.normalize_rewards
            ? ((config_.ppo.reward_clip_range > 0.0f) ? config_.ppo.reward_clip_range : 10.0f)
            : config_.ppo.reward_clip_range;
    const bool apply_reward_clip =
        config_.normalize_rewards && (effective_reward_clip > 0.0f);

    const bool build_post_obs_for_step =
        config_.trunc_bootstrap ||
        (config_.env_config.obs_config.mode == ObsMode::DefaultObsPadded &&
         config_.env_config.obs_config.shuffle_padded);

    std::mt19937_64 self_play_rng(config_.shared_seed ^ 0x517CC1B727220A95ULL);

    using Clock = std::chrono::steady_clock;
    const auto render_interval = (config_.render_fps > 0.0)
        ? std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double>(1.0 / config_.render_fps))
        : Clock::duration::zero();
    auto next_render_time = Clock::now();
    auto maybe_render = [&](bool is_update_end) {
        if (!vis_sender_) {
            return;
        }
        if (config_.render_fps <= 0.0) {
            if (is_update_end) {
                vis_sender_->send_env(*env_set_, static_cast<uint32_t>(config_.render_env_idx));
            }
            return;
        }
        const auto now = Clock::now();
        if (now >= next_render_time) {
            vis_sender_->send_env(*env_set_, static_cast<uint32_t>(config_.render_env_idx));
            next_render_time = now + render_interval;
        }
    };

    for (int64_t update = start_update + 1; ; ++update) {
        if (!config_.policy_versions.train_against_old) {
            if (update > nominal_target_updates) {
                break;
            }
        } else {
            if (update > start_update + 1 && global_steps_ >= config_.total_steps) {
                break;
            }
        }

        poll_and_apply_dynamic_updates(stream);

        if (policy_version_manager_) {
            policy_version_manager_->clear_last_selection();
        }

        bool use_self_play = false;
        if (config_.policy_versions.train_against_old &&
            policy_version_manager_ &&
            frozen_opponent_models_ &&
            policy_version_manager_->has_opponents())
        {
            std::uniform_real_distribution<float> coin(0.0f, 1.0f);
            if (coin(self_play_rng) < config_.policy_versions.train_against_old_chance) {
                use_self_play = policy_version_manager_->select_opponent_and_copy(
                    *frozen_opponent_models_, self_play_rng);
            }
        }

        const int64_t active_B = use_self_play ? half_B : B;
        const int64_t active_batch_size = T * active_B;
        buffer_->set_active_batch_agents(active_B);

        const int32_t new_team = (use_self_play && !config_.use_cuda_graph)
            ? std::uniform_int_distribution<int32_t>(0, 1)(self_play_rng)
            : 0;
        const int32_t old_team = 1 - new_team;

        touches_acc.zero_();
        goals_acc.zero_();
        reward_sum_acc.zero_();
        blue_goals_acc.zero_();
        orange_goals_acc.zero_();
        aerial_touches_acc.zero_();
        shots_acc.zero_();
        shot_speed_sum_acc.zero_();
        demos_acc.zero_();
        supersonic_acc.zero_();
        boost_sum_acc.zero_();

        // Reset per-update mechanic detector aggregates outside CUDA Graph capture.
        env_set_->reset_mechanic_counters();

        GIGALEARN_CUDA_CHECK(cudaEventRecord(rollout_start_ev.get(), stream));

        if (config_.use_cuda_graph) {
            step_idx_buf.zero_();

            if (!use_self_play) {
                if (!graph_guard.full_batch_graph) {
                    // Warmup cuBLAS/ATen/RNG on existing views without mutating obs_stat_ or env_set_.
                    for (int w = 0; w < 2; ++w) {
                        torch::Tensor w_act, w_lp, w_val;
                        ppo_->infer_actions_and_values(
                            env_obs_view, env_masks_view, w_act, w_lp, w_val);
                        if (config_.trunc_bootstrap) {
                            (void)ppo_->infer_critic(env_obs_view);
                        }
                    }
                    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));

                    AutocastCacheDisableGuard cache_guard;
                    graph_guard.full_batch_graph = std::make_unique<at::cuda::CUDAGraph>();
                    graph_guard.full_batch_graph->capture_begin(
                        at::cuda::graph_pool_handle(),
                        cudaStreamCaptureModeThreadLocal);

                    torch::Tensor step_obs = env_obs_view;
                    if (config_.normalize_obs) {
                        obs_stat_->update_devcount_async(env_obs_view, stream);
                        obs_stat_->normalize_devcount_async(
                            env_obs_view,
                            norm_obs_buf,
                            config_.min_obs_std,
                            config_.max_obs_mean_range,
                            stream);
                        step_obs = norm_obs_buf;
                    }

                    torch::Tensor actions_i64, log_probs, values;
                    ppo_->infer_actions_and_values(
                        step_obs, env_masks_view, actions_i64, log_probs, values);
                    actions_i64 = actions_i64.contiguous();
                    log_probs = log_probs.contiguous();
                    values = values.contiguous();

                    launch_store_rollout_step_pre(
                        d_step_idx,
                        B,
                        obs_dim,
                        num_actions,
                        step_obs.data_ptr<float>(),
                        env_masks_view.data_ptr<uint8_t>(),
                        actions_i64.data_ptr<int64_t>(),
                        log_probs.data_ptr<float>(),
                        values.data_ptr<float>(),
                        buffer_->obs().data_ptr<float>(),
                        buffer_->action_masks().data_ptr<uint8_t>(),
                        buffer_->actions().data_ptr<int64_t>(),
                        buffer_->log_probs().data_ptr<float>(),
                        buffer_->values().data_ptr<float>(),
                        stream);

                    actions_i32_buf.copy_(actions_i64, /*non_blocking=*/true);
                    env_set_->step_core(
                        actions_i32_buf.data_ptr<int32_t>(),
                        config_.env_config.default_tick_skip,
                        build_post_obs_for_step);

                    torch::Tensor trunc_vals;
                    if (config_.trunc_bootstrap) {
                        if (config_.normalize_obs) {
                            obs_stat_->normalize_devcount_async(
                                env_obs_view,
                                norm_obs_buf,
                                config_.min_obs_std,
                                config_.max_obs_mean_range,
                                stream);
                            trunc_vals = ppo_->infer_critic(norm_obs_buf).contiguous();
                        } else {
                            trunc_vals = ppo_->infer_critic(env_obs_view).contiguous();
                        }
                    }

                    launch_store_rollout_step_post(
                        d_step_idx,
                        N,
                        C,
                        B,
                        /*agent_offset=*/0,
                        /*agent_stride=*/1,
                        env_set_->rewards(),
                        env_set_->terminated(),
                        env_set_->truncated(),
                        config_.trunc_bootstrap ? trunc_vals.data_ptr<float>() : nullptr,
                        reinterpret_cast<const int32_t*>(env_set_->delta_touches()),
                        env_set_->is_goal(),
                        buffer_->rewards().data_ptr<float>(),
                        buffer_->terminated().data_ptr<uint8_t>(),
                        buffer_->truncated().data_ptr<uint8_t>(),
                        config_.trunc_bootstrap ? buffer_->trunc_values().data_ptr<float>() : nullptr,
                        touches_acc.data_ptr<int64_t>(),
                        goals_acc.data_ptr<int64_t>(),
                        reward_sum_acc.data_ptr<float>(),
                        stream);

                    launch_accumulate_step_telemetry(
                        static_cast<uint32_t>(N),
                        static_cast<uint32_t>(C),
                        telemetry_aerial_min_z,
                        env_set_->is_goal(),
                        env_set_->scoring_team(),
                        env_set_->delta_touches(),
                        env_set_->delta_shots(),
                        env_set_->delta_demos(),
                        ball_soa.vel_x,
                        ball_soa.vel_y,
                        ball_soa.vel_z,
                        car_soa.pos_z,
                        car_soa.is_on_ground,
                        car_soa.is_supersonic,
                        car_soa.boost,
                        telemetry_acc,
                        stream);

                    env_set_->reset_masked(nullptr);
                    launch_add_i64(d_step_idx, 1, stream);

                    graph_guard.full_batch_graph->capture_end();
                }

                for (int64_t t = 0; t < T; ++t) {
                    graph_guard.full_batch_graph->replay();
                    maybe_render(false);
                }
            } else {
                if (!graph_guard.self_play_graph) {
                    launch_extract_team_obs_and_masks(
                        N, C, obs_dim, num_actions, new_team,
                        env_obs_view.data_ptr<float>(),
                        env_masks_view.data_ptr<uint8_t>(),
                        new_team_obs_buf.data_ptr<float>(),
                        new_team_masks_buf.data_ptr<uint8_t>(),
                        stream);
                    launch_extract_team_obs_and_masks(
                        N, C, obs_dim, num_actions, old_team,
                        env_obs_view.data_ptr<float>(),
                        env_masks_view.data_ptr<uint8_t>(),
                        old_team_obs_buf.data_ptr<float>(),
                        old_team_masks_buf.data_ptr<uint8_t>(),
                        stream);

                    for (int w = 0; w < 2; ++w) {
                        torch::Tensor w_act, w_lp, w_val;
                        ppo_->infer_actions_and_values(
                            new_team_obs_buf, new_team_masks_buf, w_act, w_lp, w_val);
                        {
                            CudaAutocastGuard opp_amp(config_.ppo.amp_mode);
                            (void)PolicyVersionManager::infer_policy_actions(
                                *frozen_opponent_models_,
                                old_team_obs_buf,
                                old_team_masks_buf,
                                config_.ppo.deterministic,
                                config_.ppo.policy_temperature);
                        }
                        if (config_.trunc_bootstrap) {
                            (void)ppo_->infer_critic(new_team_obs_buf);
                        }
                    }
                    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));

                    AutocastCacheDisableGuard cache_guard;
                    graph_guard.self_play_graph = std::make_unique<at::cuda::CUDAGraph>();
                    graph_guard.self_play_graph->capture_begin(
                        at::cuda::graph_pool_handle(),
                        cudaStreamCaptureModeThreadLocal);

                    torch::Tensor step_all_obs = env_obs_view;
                    if (config_.normalize_obs) {
                        obs_stat_->update_devcount_async(env_obs_view, stream);
                        obs_stat_->normalize_devcount_async(
                            env_obs_view,
                            norm_obs_buf,
                            config_.min_obs_std,
                            config_.max_obs_mean_range,
                            stream);
                        step_all_obs = norm_obs_buf;
                    }

                    launch_extract_team_obs_and_masks(
                        N, C, obs_dim, num_actions, new_team,
                        step_all_obs.data_ptr<float>(),
                        env_masks_view.data_ptr<uint8_t>(),
                        new_team_obs_buf.data_ptr<float>(),
                        new_team_masks_buf.data_ptr<uint8_t>(),
                        stream);
                    launch_extract_team_obs_and_masks(
                        N, C, obs_dim, num_actions, old_team,
                        step_all_obs.data_ptr<float>(),
                        env_masks_view.data_ptr<uint8_t>(),
                        old_team_obs_buf.data_ptr<float>(),
                        old_team_masks_buf.data_ptr<uint8_t>(),
                        stream);

                    torch::Tensor new_actions_i64, new_log_probs, new_values;
                    ppo_->infer_actions_and_values(
                        new_team_obs_buf, new_team_masks_buf,
                        new_actions_i64, new_log_probs, new_values);
                    new_actions_i64 = new_actions_i64.contiguous();
                    new_log_probs = new_log_probs.contiguous();
                    new_values = new_values.contiguous();

                    torch::Tensor old_actions_i64;
                    {
                        CudaAutocastGuard opp_amp(config_.ppo.amp_mode);
                        auto [oa, olp] = PolicyVersionManager::infer_policy_actions(
                            *frozen_opponent_models_,
                            old_team_obs_buf,
                            old_team_masks_buf,
                            config_.ppo.deterministic,
                            config_.ppo.policy_temperature);
                        (void)olp;
                        old_actions_i64 = oa.contiguous();
                    }

                    launch_store_rollout_step_pre(
                        d_step_idx,
                        half_B,
                        obs_dim,
                        num_actions,
                        new_team_obs_buf.data_ptr<float>(),
                        new_team_masks_buf.data_ptr<uint8_t>(),
                        new_actions_i64.data_ptr<int64_t>(),
                        new_log_probs.data_ptr<float>(),
                        new_values.data_ptr<float>(),
                        buffer_->obs().data_ptr<float>(),
                        buffer_->action_masks().data_ptr<uint8_t>(),
                        buffer_->actions().data_ptr<int64_t>(),
                        buffer_->log_probs().data_ptr<float>(),
                        buffer_->values().data_ptr<float>(),
                        stream);

                    launch_interleave_team_actions(
                        N,
                        C,
                        new_team,
                        new_actions_i64.data_ptr<int64_t>(),
                        old_actions_i64.data_ptr<int64_t>(),
                        actions_i32_buf.data_ptr<int32_t>(),
                        stream);

                    env_set_->step_core(
                        actions_i32_buf.data_ptr<int32_t>(),
                        config_.env_config.default_tick_skip,
                        build_post_obs_for_step);

                    torch::Tensor trunc_vals;
                    if (config_.trunc_bootstrap) {
                        torch::Tensor post_all_obs = env_obs_view;
                        if (config_.normalize_obs) {
                            obs_stat_->normalize_devcount_async(
                                env_obs_view,
                                norm_obs_buf,
                                config_.min_obs_std,
                                config_.max_obs_mean_range,
                                stream);
                            post_all_obs = norm_obs_buf;
                        }
                        launch_extract_team_obs_and_masks(
                            N, C, obs_dim, num_actions, new_team,
                            post_all_obs.data_ptr<float>(),
                            env_masks_view.data_ptr<uint8_t>(),
                            new_team_obs_buf.data_ptr<float>(),
                            new_team_masks_buf.data_ptr<uint8_t>(),
                            stream);
                        trunc_vals = ppo_->infer_critic(new_team_obs_buf).contiguous();
                    }

                    launch_store_rollout_step_post(
                        d_step_idx,
                        N,
                        C,
                        half_B,
                        /*agent_offset=*/new_team,
                        /*agent_stride=*/2,
                        env_set_->rewards(),
                        env_set_->terminated(),
                        env_set_->truncated(),
                        config_.trunc_bootstrap ? trunc_vals.data_ptr<float>() : nullptr,
                        reinterpret_cast<const int32_t*>(env_set_->delta_touches()),
                        env_set_->is_goal(),
                        buffer_->rewards().data_ptr<float>(),
                        buffer_->terminated().data_ptr<uint8_t>(),
                        buffer_->truncated().data_ptr<uint8_t>(),
                        config_.trunc_bootstrap ? buffer_->trunc_values().data_ptr<float>() : nullptr,
                        touches_acc.data_ptr<int64_t>(),
                        goals_acc.data_ptr<int64_t>(),
                        reward_sum_acc.data_ptr<float>(),
                        stream);

                    launch_accumulate_step_telemetry(
                        static_cast<uint32_t>(N),
                        static_cast<uint32_t>(C),
                        telemetry_aerial_min_z,
                        env_set_->is_goal(),
                        env_set_->scoring_team(),
                        env_set_->delta_touches(),
                        env_set_->delta_shots(),
                        env_set_->delta_demos(),
                        ball_soa.vel_x,
                        ball_soa.vel_y,
                        ball_soa.vel_z,
                        car_soa.pos_z,
                        car_soa.is_on_ground,
                        car_soa.is_supersonic,
                        car_soa.boost,
                        telemetry_acc,
                        stream);

                    env_set_->reset_masked(nullptr);
                    launch_add_i64(d_step_idx, 1, stream);

                    graph_guard.self_play_graph->capture_end();
                }

                for (int64_t t = 0; t < T; ++t) {
                    graph_guard.self_play_graph->replay();
                    maybe_render(false);
                }
            }
            if (obs_stat_) {
                obs_stat_->mark_devcount_dirty();
            }
        } else {
            // Eager rollout loop: zero host-sync inside (except optional steady_clock-paced render).
            for (int64_t t = 0; t < T; ++t) {
                if (!use_self_play) {
                    torch::Tensor step_obs = env_obs_view;
                    if (config_.normalize_obs) {
                        obs_stat_->update_async(env_obs_view, stream);
                        obs_stat_->normalize_async(
                            env_obs_view,
                            norm_obs_buf,
                            config_.min_obs_std,
                            config_.max_obs_mean_range,
                            stream);
                        step_obs = norm_obs_buf;
                    }

                    torch::Tensor actions_i64, log_probs, values;
                    ppo_->infer_actions_and_values(
                        step_obs, env_masks_view, actions_i64, log_probs, values);

                    buffer_->obs()[t].copy_(step_obs, /*non_blocking=*/true);
                    buffer_->action_masks()[t].copy_(env_masks_view, /*non_blocking=*/true);
                    buffer_->actions()[t].copy_(actions_i64, /*non_blocking=*/true);
                    buffer_->log_probs()[t].copy_(log_probs, /*non_blocking=*/true);
                    buffer_->values()[t].copy_(values, /*non_blocking=*/true);

                    actions_i32_buf.copy_(actions_i64, /*non_blocking=*/true);
                    env_set_->step_core(
                        actions_i32_buf.data_ptr<int32_t>(),
                        config_.env_config.default_tick_skip,
                        build_post_obs_for_step);

                    const torch::Tensor term_agents = (C == 1)
                        ? env_terminated_view
                        : env_terminated_view.reshape({N, 1}).expand({N, C}).reshape({B});
                    const torch::Tensor trunc_agents = (C == 1)
                        ? env_truncated_view
                        : env_truncated_view.reshape({N, 1}).expand({N, C}).reshape({B});

                    buffer_->rewards()[t].copy_(env_rewards_view, /*non_blocking=*/true);
                    buffer_->terminated()[t].copy_(term_agents, /*non_blocking=*/true);
                    buffer_->truncated()[t].copy_(trunc_agents, /*non_blocking=*/true);

                    touches_acc.add_(env_touches_view.sum(torch::kInt64));
                    goals_acc.add_(env_is_goal_view.to(torch::kInt64).sum());
                    reward_sum_acc.add_(env_rewards_view.sum());

                    launch_accumulate_step_telemetry(
                        static_cast<uint32_t>(N),
                        static_cast<uint32_t>(C),
                        telemetry_aerial_min_z,
                        env_set_->is_goal(),
                        env_set_->scoring_team(),
                        env_set_->delta_touches(),
                        env_set_->delta_shots(),
                        env_set_->delta_demos(),
                        ball_soa.vel_x,
                        ball_soa.vel_y,
                        ball_soa.vel_z,
                        car_soa.pos_z,
                        car_soa.is_on_ground,
                        car_soa.is_supersonic,
                        car_soa.boost,
                        telemetry_acc,
                        stream);

                    if (config_.trunc_bootstrap) {
                        if (config_.normalize_obs) {
                            obs_stat_->normalize_async(
                                env_obs_view,
                                norm_obs_buf,
                                config_.min_obs_std,
                                config_.max_obs_mean_range,
                                stream);
                            buffer_->set_trunc_values(t, ppo_->infer_critic(norm_obs_buf));
                        } else {
                            buffer_->set_trunc_values(t, ppo_->infer_critic(env_obs_view));
                        }
                    }

                    env_set_->reset_masked(nullptr);
                } else {
                    torch::Tensor step_all_obs = env_obs_view;
                    if (config_.normalize_obs) {
                        obs_stat_->update_async(env_obs_view, stream);
                        obs_stat_->normalize_async(
                            env_obs_view,
                            norm_obs_buf,
                            config_.min_obs_std,
                            config_.max_obs_mean_range,
                            stream);
                        step_all_obs = norm_obs_buf;
                    }

                    launch_extract_team_obs_and_masks(
                        N, C, obs_dim, num_actions, new_team,
                        step_all_obs.data_ptr<float>(),
                        env_masks_view.data_ptr<uint8_t>(),
                        new_team_obs_buf.data_ptr<float>(),
                        new_team_masks_buf.data_ptr<uint8_t>(),
                        stream);
                    launch_extract_team_obs_and_masks(
                        N, C, obs_dim, num_actions, old_team,
                        step_all_obs.data_ptr<float>(),
                        env_masks_view.data_ptr<uint8_t>(),
                        old_team_obs_buf.data_ptr<float>(),
                        old_team_masks_buf.data_ptr<uint8_t>(),
                        stream);

                    torch::Tensor new_actions_i64, new_log_probs, new_values;
                    ppo_->infer_actions_and_values(
                        new_team_obs_buf, new_team_masks_buf,
                        new_actions_i64, new_log_probs, new_values);

                    torch::Tensor old_actions_i64;
                    {
                        CudaAutocastGuard opp_amp(config_.ppo.amp_mode);
                        auto [oa, olp] = PolicyVersionManager::infer_policy_actions(
                            *frozen_opponent_models_,
                            old_team_obs_buf,
                            old_team_masks_buf,
                            config_.ppo.deterministic,
                            config_.ppo.policy_temperature);
                        (void)olp;
                        old_actions_i64 = std::move(oa);
                    }

                    buffer_->obs()[t].copy_(new_team_obs_buf, /*non_blocking=*/true);
                    buffer_->action_masks()[t].copy_(new_team_masks_buf, /*non_blocking=*/true);
                    buffer_->actions()[t].copy_(new_actions_i64, /*non_blocking=*/true);
                    buffer_->log_probs()[t].copy_(new_log_probs, /*non_blocking=*/true);
                    buffer_->values()[t].copy_(new_values, /*non_blocking=*/true);

                    const torch::Tensor new_act_c = new_actions_i64.contiguous();
                    const torch::Tensor old_act_c = old_actions_i64.contiguous();
                    launch_interleave_team_actions(
                        N,
                        C,
                        new_team,
                        new_act_c.data_ptr<int64_t>(),
                        old_act_c.data_ptr<int64_t>(),
                        actions_i32_buf.data_ptr<int32_t>(),
                        stream);

                    env_set_->step_core(
                        actions_i32_buf.data_ptr<int32_t>(),
                        config_.env_config.default_tick_skip,
                        build_post_obs_for_step);

                    const int64_t cars_per_team = C / 2;
                    const torch::Tensor new_rewards = env_rewards_view
                        .view({N, C})
                        .slice(1, new_team, C, 2)
                        .reshape({half_B});
                    const torch::Tensor term_agents = (cars_per_team == 1)
                        ? env_terminated_view
                        : env_terminated_view.reshape({N, 1}).expand({N, cars_per_team}).reshape({half_B});
                    const torch::Tensor trunc_agents = (cars_per_team == 1)
                        ? env_truncated_view
                        : env_truncated_view.reshape({N, 1}).expand({N, cars_per_team}).reshape({half_B});

                    buffer_->rewards()[t].copy_(new_rewards, /*non_blocking=*/true);
                    buffer_->terminated()[t].copy_(term_agents, /*non_blocking=*/true);
                    buffer_->truncated()[t].copy_(trunc_agents, /*non_blocking=*/true);

                    touches_acc.add_(env_touches_view.sum(torch::kInt64));
                    goals_acc.add_(env_is_goal_view.to(torch::kInt64).sum());
                    reward_sum_acc.add_(new_rewards.sum());

                    launch_accumulate_step_telemetry(
                        static_cast<uint32_t>(N),
                        static_cast<uint32_t>(C),
                        telemetry_aerial_min_z,
                        env_set_->is_goal(),
                        env_set_->scoring_team(),
                        env_set_->delta_touches(),
                        env_set_->delta_shots(),
                        env_set_->delta_demos(),
                        ball_soa.vel_x,
                        ball_soa.vel_y,
                        ball_soa.vel_z,
                        car_soa.pos_z,
                        car_soa.is_on_ground,
                        car_soa.is_supersonic,
                        car_soa.boost,
                        telemetry_acc,
                        stream);

                    if (config_.trunc_bootstrap) {
                        torch::Tensor post_all_obs = env_obs_view;
                        if (config_.normalize_obs) {
                            obs_stat_->normalize_async(
                                env_obs_view,
                                norm_obs_buf,
                                config_.min_obs_std,
                                config_.max_obs_mean_range,
                                stream);
                            post_all_obs = norm_obs_buf;
                        }
                        launch_extract_team_obs_and_masks(
                            N, C, obs_dim, num_actions, new_team,
                            post_all_obs.data_ptr<float>(),
                            env_masks_view.data_ptr<uint8_t>(),
                            new_team_obs_buf.data_ptr<float>(),
                            new_team_masks_buf.data_ptr<uint8_t>(),
                            stream);
                        buffer_->set_trunc_values(t, ppo_->infer_critic(new_team_obs_buf));
                    }

                    env_set_->reset_masked(nullptr);
                }

                maybe_render(false);
            }
        }

        GIGALEARN_CUDA_CHECK(cudaEventRecord(rollout_end_ev.get(), stream));

        // Final bootstrap value V(obs_T)
        torch::Tensor bootstrap_values;
        {
            torch::Tensor final_all_obs = env_obs_view;
            if (config_.normalize_obs) {
                if (config_.use_cuda_graph) {
                    obs_stat_->normalize_devcount_async(
                        env_obs_view,
                        norm_obs_buf,
                        config_.min_obs_std,
                        config_.max_obs_mean_range,
                        stream);
                } else {
                    obs_stat_->normalize_async(
                        env_obs_view,
                        norm_obs_buf,
                        config_.min_obs_std,
                        config_.max_obs_mean_range,
                        stream);
                }
                final_all_obs = norm_obs_buf;
            }

            if (!use_self_play) {
                bootstrap_values = ppo_->infer_critic(final_all_obs);
            } else {
                launch_extract_team_obs_and_masks(
                    N, C, obs_dim, num_actions, new_team,
                    final_all_obs.data_ptr<float>(),
                    env_masks_view.data_ptr<uint8_t>(),
                    new_team_obs_buf.data_ptr<float>(),
                    new_team_masks_buf.data_ptr<uint8_t>(),
                    stream);
                bootstrap_values = ppo_->infer_critic(new_team_obs_buf);
            }
        }

        const float return_std =
            config_.normalize_rewards ? return_stat_->std_value_sync(stream) : 1.0f;
        const torch::Tensor trunc_vals_arg =
            config_.trunc_bootstrap ? buffer_->trunc_values() : torch::Tensor();
        torch::Tensor* const raw_returns_ptr =
            config_.normalize_rewards ? &buffer_->raw_returns() : nullptr;

        GAE::compute_cuda(
            buffer_->rewards(),
            buffer_->values(),
            buffer_->terminated(),
            buffer_->truncated(),
            bootstrap_values,
            trunc_vals_arg,
            buffer_->advantages(),
            buffer_->returns(),
            raw_returns_ptr,
            config_.ppo.gamma,
            config_.ppo.gae_lambda,
            return_std,
            effective_reward_clip,
            apply_reward_clip,
            stream);

        if (config_.normalize_rewards) {
            return_stat_->update_async(buffer_->raw_returns(), stream);
        }

        // Per-update LR schedule (progress uses global_steps before this update).
        const double lr_progress = std::clamp(
            static_cast<double>(global_steps_) / static_cast<double>(config_.total_steps),
            0.0,
            1.0);
        const double base_policy_lr = config_.ppo.policy_lr;
        const double base_critic_lr = config_.ppo.critic_lr;
        const double base_shared_head_lr = config_.ppo.shared_head_lr >= 0.0
            ? config_.ppo.shared_head_lr
            : std::min(base_policy_lr, base_critic_lr);
        const double effective_policy_lr = base_policy_lr * lr_schedule_factor(
            config_.ppo.lr_schedule, base_policy_lr, config_.ppo.lr_final, lr_progress);
        const double effective_critic_lr = base_critic_lr * lr_schedule_factor(
            config_.ppo.lr_schedule, base_critic_lr, config_.ppo.lr_final, lr_progress);
        const double effective_shared_head_lr = base_shared_head_lr * lr_schedule_factor(
            config_.ppo.lr_schedule, base_shared_head_lr, config_.ppo.lr_final, lr_progress);
        ppo_->set_learning_rates(
            effective_policy_lr,
            effective_critic_lr,
            effective_shared_head_lr);
        ppo_->set_policy_frozen(policy_frozen_remaining_ > 0);

        const PPOMetrics ppo_metrics = ppo_->learn(*buffer_, &distributed_, stream);
        if (policy_frozen_remaining_ > 0) {
            --policy_frozen_remaining_;
        }

        GIGALEARN_CUDA_CHECK(cudaEventRecord(update_end_ev.get(), stream));
        GIGALEARN_CUDA_CHECK(cudaEventSynchronize(update_end_ev.get()));

        if (config_.use_cuda_graph && obs_stat_) {
            obs_stat_->sync_count(stream, /*force=*/true);
        }

        // Boundary-only D2H read of mechanic detector counters accumulated during rollout.
        MechanicEventCounters mechanic_counters{};
        env_set_->read_mechanic_counters(mechanic_counters);
        RewardTermTelemetry reward_term_telemetry{};
        env_set_->read_reward_term_telemetry(reward_term_telemetry);

        if (config_.guard_eval.enabled) {
            ++guard_updates_since_eval_;
        }

        GuardEvalResult guard_result{};
        if (config_.guard_eval.enabled && is_rank0 && policy_version_manager_ &&
            guard_updates_since_eval_ >= config_.guard_eval.interval_updates) {
            guard_result = policy_version_manager_->run_guard_eval(
                ppo_->models(),
                obs_stat_.get(),
                config_.ppo.policy_temperature,
                config_.min_obs_std,
                config_.max_obs_mean_range);
            guard_updates_since_eval_ = 0;
            guard_last_eval_update_ = update;
            if (guard_result.ran) {
                any_guard_eval = true;
                last_guard_result = guard_result;
            }
        }
        const bool guard_metrics_finite = !guard_result.ran ||
            (std::isfinite(guard_result.win_rate) &&
             std::isfinite(guard_result.air_dribble_per_min) &&
             std::isfinite(guard_result.flip_reset_per_min) &&
             std::isfinite(guard_result.double_tap_per_min) &&
             std::isfinite(guard_result.musty_per_min) &&
             std::isfinite(guard_result.mechanical_goal_pct) &&
             std::isfinite(guard_result.freestyle_score));

        float rollout_ms = 0.0f;
        float update_total_ms = 0.0f;
        GIGALEARN_CUDA_CHECK(cudaEventElapsedTime(
            &rollout_ms, rollout_start_ev.get(), rollout_end_ev.get()));
        GIGALEARN_CUDA_CHECK(cudaEventElapsedTime(
            &update_total_ms, rollout_start_ev.get(), update_end_ev.get()));

        const double rollout_sec = std::max(static_cast<double>(rollout_ms) / 1000.0, 1e-9);
        const double total_sec = std::max(static_cast<double>(update_total_ms) / 1000.0, 1e-9);

        const int64_t touches = touches_acc.item<int64_t>();
        const int64_t goals = goals_acc.item<int64_t>();
        const float mean_reward =
            reward_sum_acc.item<float>() / static_cast<float>(active_batch_size);

        const int64_t blue_goals = blue_goals_acc.item<int64_t>();
        const int64_t orange_goals = orange_goals_acc.item<int64_t>();
        const int64_t aerial_touches = aerial_touches_acc.item<int64_t>();
        const int64_t shots = shots_acc.item<int64_t>();
        const float shot_speed_sum = shot_speed_sum_acc.item<float>();
        const int64_t demos = demos_acc.item<int64_t>();
        const int64_t supersonic_count = supersonic_acc.item<int64_t>();
        const float boost_sum = boost_sum_acc.item<float>();

        const double telemetry_step_denom = std::max(
            static_cast<double>(mechanic_counters.total_agent_steps), 1.0);
        const double reward_flip_reset =
            static_cast<double>(reward_term_telemetry.sum_reward_flip_reset) /
            telemetry_step_denom;
        const double reward_double_tap =
            static_cast<double>(reward_term_telemetry.sum_reward_double_tap) /
            telemetry_step_denom;
        const double reward_double_tap_goal =
            static_cast<double>(reward_term_telemetry.sum_reward_double_tap_goal) /
            telemetry_step_denom;
        const double reward_musty_flick =
            static_cast<double>(reward_term_telemetry.sum_reward_musty_flick) /
            telemetry_step_denom;
        const double reward_mechanical_goal =
            static_cast<double>(reward_term_telemetry.sum_reward_mechanical_goal) /
            telemetry_step_denom;
        const double reward_air_time =
            static_cast<double>(reward_term_telemetry.sum_reward_air_time) /
            telemetry_step_denom;
        const double penalty_spin_without_touch =
            static_cast<double>(reward_term_telemetry.sum_penalty_spin_without_touch) /
            telemetry_step_denom;
        int64_t reward_telemetry_nan_count = 0;
        auto check_reward_telemetry_finite = [&reward_telemetry_nan_count](double v) {
            if (!std::isfinite(v)) {
                ++reward_telemetry_nan_count;
            }
        };
        check_reward_telemetry_finite(reward_flip_reset);
        check_reward_telemetry_finite(reward_double_tap);
        check_reward_telemetry_finite(reward_double_tap_goal);
        check_reward_telemetry_finite(reward_musty_flick);
        check_reward_telemetry_finite(reward_mechanical_goal);
        check_reward_telemetry_finite(reward_air_time);
        check_reward_telemetry_finite(penalty_spin_without_touch);

        const int64_t total_nan_count =
            ppo_metrics.nan_count + (!std::isfinite(mean_reward) ? 1 : 0) +
            (!guard_metrics_finite ? 1 : 0) + reward_telemetry_nan_count;

        const double sps_env = static_cast<double>(active_batch_size) / rollout_sec;
        const double sps_train = static_cast<double>(active_batch_size) / total_sec;

        const auto alloc_stats = c10::cuda::CUDACachingAllocator::getDeviceStats(
            static_cast<c10::DeviceIndex>(env_set_->device_index()));
        const double vram_allocated_mb =
            static_cast<double>(alloc_stats.allocated_bytes[static_cast<size_t>(
                c10::CachingAllocator::StatType::AGGREGATE)]
                                    .current) /
            (1024.0 * 1024.0);

        size_t free_bytes = 0;
        size_t total_bytes = 0;
        GIGALEARN_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const double vram_driver_used_mb =
            static_cast<double>(total_bytes - free_bytes) / (1024.0 * 1024.0);

        const int64_t prev_global_steps = global_steps_;
        current_update_ = update;
        global_steps_ += active_batch_size;
        env_steps_ += N * T;
        total_touches_ += touches;
        total_goals_ += goals;
        total_amp_overflow_skips += ppo_metrics.amp_overflow_skips;

        SkillMatchResult skill_result{};
        if (policy_version_manager_) {
            skill_result = policy_version_manager_->on_update(
                ppo_->models(),
                global_steps_,
                prev_global_steps,
                update,
                obs_stat_.get(),
                config_.ppo.policy_temperature,
                config_.min_obs_std,
                config_.max_obs_mean_range);
        }

        maybe_render(true);

        summary.updates = current_update_;
        summary.global_steps = global_steps_;
        summary.env_steps = env_steps_;
        summary.total_touches = total_touches_;
        summary.total_goals = total_goals_;
        summary.sps_env = sps_env;
        summary.sps_train = sps_train;
        summary.mean_reward = mean_reward;
        summary.policy_loss = ppo_metrics.policy_loss;
        summary.value_loss = ppo_metrics.value_loss;
        summary.entropy = ppo_metrics.entropy;
        summary.approx_kl = ppo_metrics.approx_kl;
        summary.clip_fraction = ppo_metrics.clip_fraction;
        summary.explained_variance = ppo_metrics.explained_variance;
        summary.vram_allocated_mb = vram_allocated_mb;
        summary.vram_driver_used_mb = vram_driver_used_mb;
        summary.amp_scale = ppo_metrics.amp_scale;
        summary.amp_overflow_skips = total_amp_overflow_skips;
        summary.nan_count = total_nan_count;
        summary.active_config_version = active_config_version_;
        summary.has_guard = guard_result.ran;
        summary.guard_winrate = guard_result.ran ? guard_result.win_rate : 0.0f;
        summary.guard_freestyle_score =
            guard_result.ran ? guard_result.freestyle_score : 0.0;
        summary.guard_episodes = guard_result.ran ? guard_result.episodes : 0U;
        summary.guard_eval_ran = guard_result.ran;
        summary.has_elo = config_.policy_versions.skill.enabled;
        if (policy_version_manager_) {
            summary.elo_rating = summary.has_elo
                ? skill_result.elo_rating
                : policy_version_manager_->current_elo();
            summary.win_rate = summary.has_elo
                ? skill_result.win_rate
                : policy_version_manager_->last_win_rate();
            summary.has_pool = policy_version_manager_->pool_size() > 0;
            if (summary.has_pool) {
                summary.pool_entries =
                    static_cast<int64_t>(policy_version_manager_->pool_size());
                summary.pool_elo = policy_version_manager_->pool_elo();
                summary.pool_win_rate = skill_result.pool_ran
                    ? skill_result.pool_win_rate
                    : policy_version_manager_->last_pool_win_rate();
            }
        }

        const bool is_final_update = config_.policy_versions.train_against_old
            ? (global_steps_ >= config_.total_steps)
            : (update == nominal_target_updates);
        const int64_t display_total_updates = config_.policy_versions.train_against_old
            ? std::max(
                  update,
                  update + std::max<int64_t>(
                               0,
                               (config_.total_steps - global_steps_ + active_batch_size - 1) /
                                   active_batch_size))
            : nominal_target_updates;

        // Compute reward-invariant telemetry rates per SPEC.md §7.2.
        const double sim_minutes = std::max(
            (static_cast<double>(N) * static_cast<double>(T) *
             static_cast<double>(config_.env_config.default_tick_skip) *
             static_cast<double>(constants::DELTA_TIME)) /
                60.0,
            1e-9);
        double goals_per_min = 0.0;
        double conceded_per_min = 0.0;
        if (C == 1) {
            goals_per_min = static_cast<double>(goals) / sim_minutes;
            conceded_per_min = 0.0;
        } else if (use_self_play) {
            const int64_t goals_for = (new_team == 0) ? blue_goals : orange_goals;
            const int64_t conceded = (new_team == 0) ? orange_goals : blue_goals;
            goals_per_min = static_cast<double>(goals_for) / sim_minutes;
            conceded_per_min = static_cast<double>(conceded) / sim_minutes;
        } else {
            goals_per_min = static_cast<double>(blue_goals + orange_goals) / (2.0 * sim_minutes);
            conceded_per_min = goals_per_min;
        }
        const double touches_per_min = static_cast<double>(touches) / sim_minutes;
        const double aerial_touch_pct =
            (touches > 0) ? (100.0 * static_cast<double>(aerial_touches) / static_cast<double>(touches)) : 0.0;
        const double avg_shot_speed =
            (shots > 0) ? (static_cast<double>(shot_speed_sum) / static_cast<double>(shots)) : 0.0;
        const double car_steps = static_cast<double>(std::max<int64_t>(T * B, 1));
        const double supersonic_pct =
            100.0 * static_cast<double>(supersonic_count) / car_steps;
        const double avg_boost =
            static_cast<double>(boost_sum) / car_steps;

        const uint64_t air_dribble_events = mechanic_counters.air_dribble_events;
        const uint64_t flip_reset_events = mechanic_counters.flip_reset_events;
        const uint64_t double_tap_events = mechanic_counters.double_tap_events;
        const uint64_t double_tap_goals = mechanic_counters.double_tap_goals;
        const uint64_t musty_flick_events = mechanic_counters.musty_flick_events;
        const uint64_t mechanical_goals = mechanic_counters.mechanical_goals;
        const double mechanical_goal_pct = mechanic_counters.total_goals > 0U
            ? 100.0 * static_cast<double>(mechanic_counters.mechanical_goals) /
                  static_cast<double>(mechanic_counters.total_goals)
            : 0.0;
        const double air_time_pct = mechanic_counters.total_agent_steps > 0U
            ? 100.0 * static_cast<double>(mechanic_counters.air_steps) /
                  static_cast<double>(mechanic_counters.total_agent_steps)
            : 0.0;
        const double spin_without_touch_pct = mechanic_counters.total_agent_steps > 0U
            ? 100.0 * static_cast<double>(mechanic_counters.spin_without_touch_steps) /
                  static_cast<double>(mechanic_counters.total_agent_steps)
            : 0.0;

        // Always emit and flush metrics.jsonl BEFORE throwing on total_nan_count > 0.
        if (is_rank0 && metrics_ofs.is_open() &&
            ((update % config_.log_interval_updates == 0) || is_final_update ||
             total_nan_count > 0 || guard_result.ran)) {
            metrics_ofs << std::setprecision(9)
                        << "{\"update\": " << current_update_
                        << ", \"total_steps\": " << global_steps_
                        << ", \"env_steps\": " << env_steps_
                        << ", \"timestamp\": \"" << utc_iso8601_now() << "\""
                        << ", \"goals_per_min\": ";
            write_json_number_or_null(metrics_ofs, goals_per_min);
            metrics_ofs << ", \"conceded_per_min\": ";
            write_json_number_or_null(metrics_ofs, conceded_per_min);
            metrics_ofs << ", \"touches_per_min\": ";
            write_json_number_or_null(metrics_ofs, touches_per_min);
            metrics_ofs << ", \"aerial_touch_pct\": ";
            write_json_number_or_null(metrics_ofs, aerial_touch_pct);
            metrics_ofs << ", \"avg_shot_speed\": ";
            write_json_number_or_null(metrics_ofs, avg_shot_speed);
            metrics_ofs << ", \"demos\": " << demos
                        << ", \"supersonic_pct\": ";
            write_json_number_or_null(metrics_ofs, supersonic_pct);
            metrics_ofs << ", \"avg_boost\": ";
            write_json_number_or_null(metrics_ofs, avg_boost);
            metrics_ofs << ", \"elo\": ";
            write_json_number_or_null(metrics_ofs, summary.elo_rating);
            metrics_ofs << ", \"win_rate_vs_snapshots\": ";
            write_json_number_or_null(metrics_ofs, summary.win_rate);
            metrics_ofs << ", \"approx_kl\": ";
            write_json_number_or_null(metrics_ofs, ppo_metrics.approx_kl);
            metrics_ofs << ", \"clip_fraction\": ";
            write_json_number_or_null(metrics_ofs, ppo_metrics.clip_fraction);
            metrics_ofs << ", \"entropy\": ";
            write_json_number_or_null(metrics_ofs, ppo_metrics.entropy);
            metrics_ofs << ", \"value_loss\": ";
            write_json_number_or_null(metrics_ofs, ppo_metrics.value_loss);
            metrics_ofs << ", \"explained_variance\": ";
            write_json_number_or_null(metrics_ofs, ppo_metrics.explained_variance);
            metrics_ofs << ", \"sps_env\": ";
            write_json_number_or_null(metrics_ofs, sps_env);
            metrics_ofs << ", \"sps_train\": ";
            write_json_number_or_null(metrics_ofs, sps_train);
            metrics_ofs << ", \"vram_mb\": ";
            write_json_number_or_null(metrics_ofs, vram_driver_used_mb);
            metrics_ofs << ", \"amp_scale\": ";
            write_json_number_or_null(metrics_ofs, ppo_metrics.amp_scale);
            metrics_ofs << ", \"nan_count\": " << total_nan_count
                        << ", \"active_config_version\": " << active_config_version_
                        << ", \"lr_policy\": ";
            write_json_number_or_null(metrics_ofs, effective_policy_lr);
            metrics_ofs << ", \"lr_critic\": ";
            write_json_number_or_null(metrics_ofs, effective_critic_lr);
            metrics_ofs << ", \"air_dribble_events\": " << air_dribble_events
                        << ", \"flip_reset_events\": " << flip_reset_events
                        << ", \"double_tap_events\": " << double_tap_events
                        << ", \"double_tap_goals\": " << double_tap_goals
                        << ", \"musty_flick_events\": " << musty_flick_events
                        << ", \"mechanical_goals\": " << mechanical_goals
                        << ", \"mechanical_goal_pct\": ";
            write_json_number_or_null(metrics_ofs, mechanical_goal_pct);
            metrics_ofs << ", \"air_time_pct\": ";
            write_json_number_or_null(metrics_ofs, air_time_pct);
            metrics_ofs << ", \"spin_without_touch_pct\": ";
            write_json_number_or_null(metrics_ofs, spin_without_touch_pct);
            metrics_ofs << ", \"reward_flip_reset\": ";
            write_json_number_or_null(metrics_ofs, reward_flip_reset);
            metrics_ofs << ", \"reward_double_tap\": ";
            write_json_number_or_null(metrics_ofs, reward_double_tap);
            metrics_ofs << ", \"reward_double_tap_goal\": ";
            write_json_number_or_null(metrics_ofs, reward_double_tap_goal);
            metrics_ofs << ", \"reward_musty_flick\": ";
            write_json_number_or_null(metrics_ofs, reward_musty_flick);
            metrics_ofs << ", \"reward_mechanical_goal\": ";
            write_json_number_or_null(metrics_ofs, reward_mechanical_goal);
            metrics_ofs << ", \"reward_air_time\": ";
            write_json_number_or_null(metrics_ofs, reward_air_time);
            metrics_ofs << ", \"penalty_spin_without_touch\": ";
            write_json_number_or_null(metrics_ofs, penalty_spin_without_touch);
            if (summary.has_pool && policy_version_manager_) {
                metrics_ofs << ", \"pool_entries\": " << summary.pool_entries
                            << ", \"pool_elo\": ";
                write_json_number_or_null(
                    metrics_ofs, static_cast<double>(summary.pool_elo));
                metrics_ofs << ", \"pool_win_rate\": ";
                write_json_number_or_null(
                    metrics_ofs, static_cast<double>(summary.pool_win_rate));
                metrics_ofs << ", \"pool_selected_id\": \""
                            << json_escape(
                                   policy_version_manager_->last_selected_opponent_id())
                            << "\"";
            }
            if (guard_result.ran) {
                metrics_ofs << ", \"guard_winrate\": ";
                write_json_number_or_null(metrics_ofs, static_cast<double>(guard_result.win_rate));
                metrics_ofs << ", \"guard_air_dribble_per_min\": ";
                write_json_number_or_null(metrics_ofs, guard_result.air_dribble_per_min);
                metrics_ofs << ", \"guard_flip_reset_per_min\": ";
                write_json_number_or_null(metrics_ofs, guard_result.flip_reset_per_min);
                metrics_ofs << ", \"guard_double_tap_per_min\": ";
                write_json_number_or_null(metrics_ofs, guard_result.double_tap_per_min);
                metrics_ofs << ", \"guard_musty_per_min\": ";
                write_json_number_or_null(metrics_ofs, guard_result.musty_per_min);
                metrics_ofs << ", \"guard_mechanical_goal_pct\": ";
                write_json_number_or_null(metrics_ofs, guard_result.mechanical_goal_pct);
                metrics_ofs << ", \"guard_freestyle_score\": ";
                write_json_number_or_null(metrics_ofs, guard_result.freestyle_score);
                metrics_ofs << ", \"guard_episodes\": " << guard_result.episodes;
            }
            metrics_ofs << "}\n";
            metrics_ofs.flush();
        }

        if (is_rank0 && ((update % config_.log_interval_updates == 0) || is_final_update ||
                         total_nan_count > 0 || guard_result.ran)) {
            std::printf(
                "update=%4lld/%lld | global_steps=%10lld | sps_env=%10.0f | sps_train=%10.0f | "
                "mean_reward=%+.5f | touches=%5lld | goals=%4lld | "
                "policy_loss=%+.5f | value_loss=%.5f | entropy=%.4f | ev=%.3f | "
                "kl=%.5f | clip=%.3f | vram_mb=%.1f (gpu_used=%.1f)",
                static_cast<long long>(update),
                static_cast<long long>(display_total_updates),
                static_cast<long long>(global_steps_),
                sps_env,
                sps_train,
                mean_reward,
                static_cast<long long>(touches),
                static_cast<long long>(goals),
                ppo_metrics.policy_loss,
                ppo_metrics.value_loss,
                ppo_metrics.entropy,
                ppo_metrics.explained_variance,
                ppo_metrics.approx_kl,
                ppo_metrics.clip_fraction,
                vram_allocated_mb,
                vram_driver_used_mb);
            if (config_.ppo.amp_mode == AmpMode::Fp16) {
                std::printf(
                    " | amp_scale=%.0f (skips=%lld)",
                    ppo_metrics.amp_scale,
                    static_cast<long long>(ppo_metrics.amp_overflow_skips));
            }
            if (summary.has_elo) {
                if (skill_result.win_rate >= 0.0f) {
                    std::printf(
                        " | elo=%.1f | win_rate=%.1f%%",
                        skill_result.elo_rating,
                        skill_result.win_rate * 100.0f);
                } else {
                    std::printf(
                        " | elo=%.1f | win_rate=n/a",
                        skill_result.elo_rating);
                }
            }
            std::printf(
                " | air_dribble=%llu flip_reset=%llu double_tap=%llu dt_goals=%llu "
                "musty=%llu mech_goals=%llu mech_goal_pct=%.1f%% air_time_pct=%.1f%% "
                "spin_no_touch_pct=%.1f%% reward_flip_reset=%.6g "
                "reward_double_tap=%.6g reward_double_tap_goal=%.6g "
                "reward_musty_flick=%.6g reward_mechanical_goal=%.6g "
                "reward_air_time=%.6g penalty_spin_without_touch=%.6g",
                static_cast<unsigned long long>(air_dribble_events),
                static_cast<unsigned long long>(flip_reset_events),
                static_cast<unsigned long long>(double_tap_events),
                static_cast<unsigned long long>(double_tap_goals),
                static_cast<unsigned long long>(musty_flick_events),
                static_cast<unsigned long long>(mechanical_goals),
                mechanical_goal_pct,
                air_time_pct,
                spin_without_touch_pct,
                reward_flip_reset,
                reward_double_tap,
                reward_double_tap_goal,
                reward_musty_flick,
                reward_mechanical_goal,
                reward_air_time,
                penalty_spin_without_touch);
            if (summary.has_pool) {
                if (summary.pool_win_rate >= 0.0f) {
                    std::printf(
                        " | pool_entries=%lld | pool_elo=%.1f | pool_win_rate=%.1f%%",
                        static_cast<long long>(summary.pool_entries),
                        static_cast<double>(summary.pool_elo),
                        static_cast<double>(summary.pool_win_rate) * 100.0);
                } else {
                    std::printf(
                        " | pool_entries=%lld | pool_elo=%.1f | pool_win_rate=n/a",
                        static_cast<long long>(summary.pool_entries),
                        static_cast<double>(summary.pool_elo));
                }
                const std::string selected_id = policy_version_manager_
                    ? policy_version_manager_->last_selected_opponent_id()
                    : std::string{};
                if (!selected_id.empty()) {
                    std::printf(" | pool_selected=%s", selected_id.c_str());
                }
            }
            if (guard_result.ran) {
                std::printf(
                    " | guard_winrate=%.1f%% guard_freestyle=%.4f guard_eps=%u",
                    static_cast<double>(guard_result.win_rate) * 100.0,
                    guard_result.freestyle_score,
                    guard_result.episodes);
            }
            std::printf("\n");
            std::fflush(stdout);
        }

        if (total_nan_count > 0) {
            throw std::runtime_error(
                "Learner::run: non-finite training loss/metric/reward detected at update " +
                std::to_string(update) + " (nan_count=" + std::to_string(total_nan_count) + ")");
        }

        if (is_rank0 && !config_.save_path.empty()) {
            const bool periodic_due =
                config_.save_interval_updates > 0 &&
                (static_cast<uint64_t>(update) % config_.save_interval_updates == 0);
            if (periodic_due) {
                save_checkpoint(config_.save_path);
                if (!has_saved_best_ && !config_.policy_versions.skill.enabled) {
                    update_guard_anchor_for_best();
                    save_checkpoint(config_.save_path / "best");
                    has_saved_best_ = true;
                }
            }
            if (skill_result.ran) {
                if (!has_saved_best_ || static_cast<double>(skill_result.elo_rating) > best_elo_) {
                    best_elo_ = static_cast<double>(skill_result.elo_rating);
                    update_guard_anchor_for_best();
                    save_checkpoint(config_.save_path / "best");
                    has_saved_best_ = true;
                }
            }
        }
    }

    if (is_rank0 && !config_.save_path.empty()) {
        save_checkpoint(config_.save_path);
        if (!has_saved_best_) {
            update_guard_anchor_for_best();
            save_checkpoint(config_.save_path / "best");
            has_saved_best_ = true;
        }
    }

    if (any_guard_eval) {
        summary.has_guard = true;
        summary.guard_eval_ran = true;
        summary.guard_winrate = last_guard_result.win_rate;
        summary.guard_freestyle_score = last_guard_result.freestyle_score;
        summary.guard_episodes = last_guard_result.episodes;
    }

    return summary;
}

} // namespace gigalearn_cuda
