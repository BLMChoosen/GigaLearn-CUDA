#pragma once

#include "gigalearn_cuda/experience_buffer.hpp"
#include "gigalearn_cuda/models.hpp"

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace gigalearn_cuda {

class DistributedContext;
struct DynamicPPOConfig;

enum class LRScheduleType {
    Constant,
    Linear,
    Cosine
};

[[nodiscard]] LRScheduleType parse_lr_schedule(const std::string& name);
[[nodiscard]] const char* lr_schedule_name(LRScheduleType type) noexcept;
// Returns the multiplicative LR factor for the given schedule at progress in [0, 1].
// final_lr < 0 means "same as base_lr". If base_lr <= 0 returns 1.0.
[[nodiscard]] double lr_schedule_factor(
    LRScheduleType schedule,
    double base_lr,
    double final_lr,
    double progress);

struct PPOLearnerConfig {
    int64_t rollout_steps = 32;
    int64_t minibatch_size = 4096;
    int epochs = 4;
    double policy_lr = 3e-4;
    double critic_lr = 3e-4;
    // < 0 => fallback to min(policy_lr, critic_lr) via ModelSet.
    double shared_head_lr = -1.0;
    LRScheduleType lr_schedule = LRScheduleType::Constant;
    // < 0 => same as base lr.
    double lr_final = -1.0;
    float gamma = 0.99f;
    float gae_lambda = 0.95f;
    float clip_coef = 0.2f;
    float ent_coef = 0.01f;
    float vf_coef = 0.5f;
    float max_grad_norm = 0.5f;
    float policy_temperature = 1.0f;
    float reward_clip_range = 0.0f;
    bool normalize_advantages = true;
    bool mask_entropy = false;
    bool normalize_entropy = false;
    bool deterministic = false;
    bool clip_vloss = false;
    AmpMode amp_mode = AmpMode::None;
    float amp_init_scale = 65536.0f;
    int64_t amp_growth_interval = 2000;

    PartialModelConfig shared_head{};
    PartialModelConfig policy{
        {256, 256},
        ModelActivationType::Tanh,
        ModelOptimType::Adam,
        ModelInitType::Orthogonal,
        false,
        true,
        1e-5};
    PartialModelConfig critic{
        {256, 256},
        ModelActivationType::Tanh,
        ModelOptimType::Adam,
        ModelInitType::Orthogonal,
        false,
        true,
        1e-5};
};

struct PPOMetrics {
    float policy_loss = 0.0f;
    float value_loss = 0.0f;
    float entropy = 0.0f;
    float approx_kl = 0.0f;
    float clip_fraction = 0.0f;
    float explained_variance = 0.0f;
    int64_t num_minibatches = 0;
    float amp_scale = 1.0f;
    int64_t amp_overflow_skips = 0;
    int64_t nan_count = 0;
};

class PPOLearner {
public:
    PPOLearner(
        int64_t obs_dim,
        int64_t num_actions,
        PPOLearnerConfig config,
        torch::Device device);

    PPOLearner(const PPOLearner&) = delete;
    PPOLearner& operator=(const PPOLearner&) = delete;
    PPOLearner(PPOLearner&&) = delete;
    PPOLearner& operator=(PPOLearner&&) = delete;
    ~PPOLearner() = default;

    static void make_models(
        bool make_critic,
        int64_t obs_dim,
        int64_t num_actions,
        const PartialModelConfig& shared_head_config,
        const PartialModelConfig& policy_config,
        const PartialModelConfig& critic_config,
        torch::Device device,
        ModelSet& out_models);

    void infer_actions_and_values(
        const torch::Tensor& obs,
        const torch::Tensor& action_masks,
        torch::Tensor& out_actions,
        torch::Tensor& out_log_probs,
        torch::Tensor& out_values);

    [[nodiscard]] torch::Tensor infer_critic(const torch::Tensor& obs);
    [[nodiscard]] torch::Tensor infer_policy_probs(
        const torch::Tensor& obs,
        const torch::Tensor& action_masks);

    PPOMetrics learn(
        ExperienceBuffer& buffer,
        DistributedContext* dist = nullptr,
        cudaStream_t stream = nullptr);

    void save_to(const std::filesystem::path& folder) const;
    void load_from(const std::filesystem::path& folder);
    void set_learning_rates(
        double policy_lr,
        double critic_lr,
        double shared_head_lr = -1.0);
    void set_policy_frozen(bool frozen) noexcept { policy_frozen_ = frozen; }
    [[nodiscard]] bool policy_frozen() const noexcept { return policy_frozen_; }
    void apply_dynamic_config(const DynamicPPOConfig& ppo_cfg);

    [[nodiscard]] int64_t obs_dim() const noexcept { return obs_dim_; }
    [[nodiscard]] int64_t num_actions() const noexcept { return num_actions_; }
    [[nodiscard]] const PPOLearnerConfig& config() const noexcept { return config_; }
    [[nodiscard]] torch::Device device() const noexcept { return device_; }
    [[nodiscard]] ModelSet& models() noexcept { return models_; }
    [[nodiscard]] const ModelSet& models() const noexcept { return models_; }
    [[nodiscard]] const CudaGradScaler& grad_scaler() const noexcept { return *grad_scaler_; }

private:
    int64_t obs_dim_ = 0;
    int64_t num_actions_ = 0;
    PPOLearnerConfig config_{};
    torch::Device device_;
    ModelSet models_;
    std::optional<CudaGradScaler> grad_scaler_;
    bool policy_frozen_ = false;
};

} // namespace gigalearn_cuda
