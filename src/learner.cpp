#include "gigalearn_cuda/learner.hpp"
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/gae.hpp"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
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
    return state;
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

} // namespace

Learner::Learner(LearnerConfig config)
    : config_(std::move(config))
{
    if (!torch::cuda::is_available()) {
        throw std::runtime_error("Learner: CUDA GPU is required for GigaLearn-CUDA training");
    }
    if (config_.total_steps <= 0) {
        throw std::invalid_argument("Learner: total_steps must be > 0");
    }
    if (config_.log_interval_updates <= 0) {
        throw std::invalid_argument("Learner: log_interval_updates must be > 0");
    }
    if (config_.min_obs_std <= 0.0f || config_.max_obs_mean_range < 0.0f) {
        throw std::invalid_argument("Learner: invalid observation normalization bounds");
    }

    torch::manual_seed(config_.env_config.seed);
    torch::cuda::manual_seed_all(config_.env_config.seed);

    // Construct env_set_ FIRST (so it outlives all Torch objects on destruction).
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

    if (!config_.resume_path.empty()) {
        load_checkpoint(config_.resume_path);
    }
}

Learner::~Learner() noexcept {
    // ADR-003 strict teardown order:
    // 1. Destroy all LibTorch tensors, models, buffers, and stream view first.
    ppo_.reset();
    obs_stat_.reset();
    return_stat_.reset();
    buffer_.reset();
    env_view_.reset();

    // 2. Drain the GpuEnvSet stream and flush CUDACachingAllocator before destroying stream_.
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
        << "  \"has_shared_head\": " << (config_.ppo.shared_head.is_valid() ? "true" : "false") << ",\n"
        << "  \"shared_head_layers\": " << format_int_array(config_.ppo.shared_head.layer_sizes) << ",\n"
        << "  \"normalize_obs\": " << (config_.normalize_obs ? "true" : "false") << ",\n"
        << "  \"normalize_rewards\": " << (config_.normalize_rewards ? "true" : "false") << "\n"
        << "}\n";

    if (!ofs.good()) {
        throw std::runtime_error(
            "Learner::save_checkpoint: failed writing " + state_path.string());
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

    const int64_t req_hidden_dim = config_.ppo.policy.layer_sizes.empty()
        ? 0
        : config_.ppo.policy.layer_sizes.front();
    const int64_t req_layers = static_cast<int64_t>(config_.ppo.policy.layer_sizes.size());
    if (state.hidden_dim != req_hidden_dim || state.layers != req_layers) {
        throw std::runtime_error(
            "Checkpoint policy topology mismatch: checkpoint has hidden_dim=" +
            std::to_string(state.hidden_dim) + ", layers=" + std::to_string(state.layers) +
            ", requested hidden_dim=" + std::to_string(req_hidden_dim) +
            ", layers=" + std::to_string(req_layers));
    }
    if (!state.policy_layer_sizes.empty() &&
        state.policy_layer_sizes != config_.ppo.policy.layer_sizes) {
        throw std::runtime_error("Checkpoint policy_layer_sizes mismatch");
    }
    if (!state.critic_layer_sizes.empty() &&
        state.critic_layer_sizes != config_.ppo.critic.layer_sizes) {
        throw std::runtime_error("Checkpoint critic_layer_sizes mismatch");
    }
    const std::string req_activation = activation_to_string(config_.ppo.policy.activation_type);
    if (state.activation != req_activation) {
        throw std::runtime_error(
            "Checkpoint activation mismatch: checkpoint has '" + state.activation +
            "', requested '" + req_activation + "'");
    }
    if (state.add_layer_norm != config_.ppo.policy.add_layer_norm) {
        throw std::runtime_error("Checkpoint add_layer_norm mismatch");
    }
    const bool req_shared_head = config_.ppo.shared_head.is_valid();
    if (state.has_shared_head != req_shared_head ||
        state.shared_head_layers != config_.ppo.shared_head.layer_sizes) {
        throw std::runtime_error("Checkpoint shared_head topology mismatch");
    }

    const int64_t batch_size = buffer_->total_samples();
    if (state.global_steps >= config_.total_steps) {
        throw std::invalid_argument(
            "--total-steps (" + std::to_string(config_.total_steps) +
            ") must exceed resumed global_steps (" + std::to_string(state.global_steps) + ")");
    }
    const int64_t remaining_steps = config_.total_steps - state.global_steps;
    if (remaining_steps < batch_size) {
        throw std::invalid_argument(
            "Remaining steps (" + std::to_string(remaining_steps) +
            ") must be >= batch_size (" + std::to_string(batch_size) +
            ") to execute at least one resumed update");
    }

    c10::cuda::CUDAStreamGuard stream_guard(env_view_->cuda_stream());
    ppo_->load_from(folder);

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

    current_update_ = state.update;
    global_steps_ = state.global_steps;
    env_steps_ = state.env_steps;
    total_touches_ = state.total_touches;
    total_goals_ = state.total_goals;
}

TrainSummary Learner::run() {
    c10::cuda::CUDAStreamGuard stream_guard(env_view_->cuda_stream());

    const cudaStream_t stream = env_set_->stream();
    const torch::Device device = env_view_->device();
    const int64_t T = buffer_->rollout_steps();
    const int64_t N = buffer_->num_envs();
    const int64_t C = buffer_->cars_per_env();
    const int64_t B = buffer_->batch_agents();
    const int64_t obs_dim = buffer_->obs_dim();
    const int64_t batch_size = buffer_->total_samples();

    const int64_t start_update = current_update_;
    const int64_t target_updates = (!config_.resume_path.empty())
        ? (start_update + (config_.total_steps - global_steps_) / batch_size)
        : std::max<int64_t>(1, config_.total_steps / batch_size);

    // Pre-allocated static VRAM scratch & accumulators (zero per-step allocations).
    torch::Tensor actions_i32_buf = torch::empty(
        {B}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    torch::Tensor norm_obs_buf;
    if (config_.normalize_obs) {
        norm_obs_buf = torch::empty(
            {B, obs_dim}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
    }

    torch::Tensor touches_acc = torch::zeros(
        {}, torch::TensorOptions().dtype(torch::kInt64).device(device));
    torch::Tensor goals_acc = torch::zeros(
        {}, torch::TensorOptions().dtype(torch::kInt64).device(device));
    torch::Tensor reward_sum_acc = torch::zeros(
        {}, torch::TensorOptions().dtype(torch::kFloat32).device(device));

    CudaEventHandle rollout_start_ev;
    CudaEventHandle rollout_end_ev;
    CudaEventHandle update_end_ev;

    cudaDeviceProp dev_prop{};
    GIGALEARN_CUDA_CHECK(cudaGetDeviceProperties(&dev_prop, env_set_->device_index()));

    const int64_t eff_mb = std::min(config_.ppo.minibatch_size, batch_size);
    std::cout << "GigaLearn-CUDA Pure-GPU PPO | device=" << dev_prop.name
              << " (cuda:" << env_set_->device_index() << ") | mode=" << config_.mode
              << " (N=" << N << ", C=" << env_set_->cars_per_env() << ", T=" << T
              << ", batch=" << batch_size << ", mb=" << eff_mb
              << ", epochs=" << config_.ppo.epochs
              << ", updates=" << start_update << "->" << target_updates
              << ", obs_dim=" << obs_dim
              << ", actions=" << env_set_->num_actions() << ")\n";

    TrainSummary summary{};
    const float effective_reward_clip =
        config_.normalize_rewards
            ? ((config_.ppo.reward_clip_range > 0.0f) ? config_.ppo.reward_clip_range : 10.0f)
            : config_.ppo.reward_clip_range;
    const bool apply_reward_clip =
        config_.normalize_rewards && (effective_reward_clip > 0.0f);

    for (int64_t update = start_update + 1; update <= target_updates; ++update) {
        touches_acc.zero_();
        goals_acc.zero_();
        reward_sum_acc.zero_();

        GIGALEARN_CUDA_CHECK(cudaEventRecord(rollout_start_ev.get(), stream));

        // Zero host-sync rollout loop: no .item(), .cpu(), or cudaStreamSynchronize inside.
        for (int64_t t = 0; t < T; ++t) {
            const torch::Tensor raw_obs = env_view_->obs();
            const torch::Tensor masks = env_view_->action_masks();

            torch::Tensor step_obs = raw_obs;
            if (config_.normalize_obs) {
                obs_stat_->update_async(raw_obs, stream);
                obs_stat_->normalize_async(
                    raw_obs,
                    norm_obs_buf,
                    config_.min_obs_std,
                    config_.max_obs_mean_range,
                    stream);
                step_obs = norm_obs_buf;
            }

            torch::Tensor actions_i64;
            torch::Tensor log_probs;
            torch::Tensor values;
            ppo_->infer_actions_and_values(
                step_obs, masks, actions_i64, log_probs, values);

            // Capture pre-step obs and action_masks into ExperienceBuffer BEFORE
            // env_set_->step() overwrites the live GpuEnvSet buffers in-place.
            buffer_->obs()[t].copy_(step_obs, /*non_blocking=*/true);
            buffer_->action_masks()[t].copy_(masks, /*non_blocking=*/true);
            buffer_->actions()[t].copy_(actions_i64, /*non_blocking=*/true);
            buffer_->log_probs()[t].copy_(log_probs, /*non_blocking=*/true);
            buffer_->values()[t].copy_(values, /*non_blocking=*/true);

            actions_i32_buf.copy_(actions_i64, /*non_blocking=*/true);
            env_set_->step(
                actions_i32_buf.data_ptr<int32_t>(),
                config_.env_config.default_tick_skip);

            const torch::Tensor rewards = env_view_->rewards();
            const torch::Tensor terminated = env_view_->terminated();
            const torch::Tensor truncated = env_view_->truncated();

            const torch::Tensor term_agents = (C == 1)
                ? terminated
                : terminated.reshape({N, 1}).expand({N, C}).reshape({B});
            const torch::Tensor trunc_agents = (C == 1)
                ? truncated
                : truncated.reshape({N, 1}).expand({N, C}).reshape({B});

            buffer_->rewards()[t].copy_(rewards, /*non_blocking=*/true);
            buffer_->terminated()[t].copy_(term_agents, /*non_blocking=*/true);
            buffer_->truncated()[t].copy_(trunc_agents, /*non_blocking=*/true);

            touches_acc.add_(env_view_->delta_touches_i32().sum(torch::kInt64));
            goals_acc.add_(env_view_->is_goal().to(torch::kInt64).sum());
            reward_sum_acc.add_(rewards.sum());

            if (config_.trunc_bootstrap) {
                const torch::Tensor post_obs = env_view_->obs();
                if (config_.normalize_obs) {
                    obs_stat_->normalize_async(
                        post_obs,
                        norm_obs_buf,
                        config_.min_obs_std,
                        config_.max_obs_mean_range,
                        stream);
                    buffer_->set_trunc_values(t, ppo_->infer_critic(norm_obs_buf));
                } else {
                    buffer_->set_trunc_values(t, ppo_->infer_critic(post_obs));
                }
            }

            env_set_->reset_masked(nullptr);
        }

        GIGALEARN_CUDA_CHECK(cudaEventRecord(rollout_end_ev.get(), stream));

        // Final bootstrap value V(obs_T)
        torch::Tensor bootstrap_values;
        {
            const torch::Tensor final_obs = env_view_->obs();
            if (config_.normalize_obs) {
                obs_stat_->normalize_async(
                    final_obs,
                    norm_obs_buf,
                    config_.min_obs_std,
                    config_.max_obs_mean_range,
                    stream);
                bootstrap_values = ppo_->infer_critic(norm_obs_buf);
            } else {
                bootstrap_values = ppo_->infer_critic(final_obs);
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

        const PPOMetrics ppo_metrics = ppo_->learn(*buffer_);

        GIGALEARN_CUDA_CHECK(cudaEventRecord(update_end_ev.get(), stream));
        GIGALEARN_CUDA_CHECK(cudaEventSynchronize(update_end_ev.get()));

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
            reward_sum_acc.item<float>() / static_cast<float>(batch_size);

        if (!std::isfinite(mean_reward)) {
            throw std::runtime_error(
                "Learner::run: non-finite mean_reward detected at update " +
                std::to_string(update));
        }

        const double sps_env = static_cast<double>(batch_size) / rollout_sec;
        const double sps_train = static_cast<double>(batch_size) / total_sec;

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

        current_update_ = update;
        global_steps_ += batch_size;
        env_steps_ += N * T;
        total_touches_ += touches;
        total_goals_ += goals;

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
        summary.vram_allocated_mb = vram_allocated_mb;
        summary.vram_driver_used_mb = vram_driver_used_mb;

        if ((update % config_.log_interval_updates == 0) || (update == target_updates)) {
            std::printf(
                "update=%4lld/%lld | global_steps=%10lld | sps_env=%10.0f | sps_train=%10.0f | "
                "mean_reward=%+.5f | touches=%5lld | goals=%4lld | "
                "policy_loss=%+.5f | value_loss=%.5f | entropy=%.4f | "
                "kl=%.5f | clip=%.3f | vram_mb=%.1f (gpu_used=%.1f)\n",
                static_cast<long long>(update),
                static_cast<long long>(target_updates),
                static_cast<long long>(global_steps_),
                sps_env,
                sps_train,
                mean_reward,
                static_cast<long long>(touches),
                static_cast<long long>(goals),
                ppo_metrics.policy_loss,
                ppo_metrics.value_loss,
                ppo_metrics.entropy,
                ppo_metrics.approx_kl,
                ppo_metrics.clip_fraction,
                vram_allocated_mb,
                vram_driver_used_mb);
            std::fflush(stdout);
        }
    }

    if (!config_.save_path.empty()) {
        save_checkpoint(config_.save_path);
    }

    return summary;
}

} // namespace gigalearn_cuda
