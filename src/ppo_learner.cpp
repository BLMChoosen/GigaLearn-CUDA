#include "gigalearn_cuda/ppo_learner.hpp"
#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/distributed.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace gigalearn_cuda {

LRScheduleType parse_lr_schedule(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (const char ch : name) {
        lower.push_back(
            static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "constant") {
        return LRScheduleType::Constant;
    }
    if (lower == "linear") {
        return LRScheduleType::Linear;
    }
    if (lower == "cosine") {
        return LRScheduleType::Cosine;
    }
    throw std::invalid_argument(
        "Unknown LR schedule '" + name + "' (expected constant, linear, or cosine)");
}

const char* lr_schedule_name(LRScheduleType type) noexcept {
    switch (type) {
    case LRScheduleType::Constant:
        return "constant";
    case LRScheduleType::Linear:
        return "linear";
    case LRScheduleType::Cosine:
        return "cosine";
    }
    return "unknown";
}

double lr_schedule_factor(
    LRScheduleType schedule,
    double base_lr,
    double final_lr,
    double progress)
{
    if (!std::isfinite(base_lr) || base_lr <= 0.0) {
        return 1.0;
    }
    const double resolved_final =
        (std::isfinite(final_lr) && final_lr >= 0.0) ? final_lr : base_lr;
    const double final_ratio = resolved_final / base_lr;
    const double p = std::isfinite(progress)
        ? std::clamp(progress, 0.0, 1.0)
        : 0.0;
    constexpr double kPi = 3.14159265358979323846;

    switch (schedule) {
    case LRScheduleType::Constant:
        return 1.0;
    case LRScheduleType::Linear:
        return 1.0 + (final_ratio - 1.0) * p;
    case LRScheduleType::Cosine:
        return final_ratio + (1.0 - final_ratio) * 0.5 * (1.0 + std::cos(kPi * p));
    }
    throw std::invalid_argument("Unknown LRScheduleType");
}

namespace {

void validate_ppo_config(
    int64_t obs_dim,
    int64_t num_actions,
    const PPOLearnerConfig& cfg)
{
    if (obs_dim <= 0) {
        throw std::invalid_argument("PPOLearner: obs_dim must be > 0");
    }
    if (num_actions <= 0) {
        throw std::invalid_argument("PPOLearner: num_actions must be > 0");
    }
    if (cfg.rollout_steps <= 0) {
        throw std::invalid_argument("PPOLearner: rollout_steps must be > 0");
    }
    if (cfg.minibatch_size <= 0) {
        throw std::invalid_argument("PPOLearner: minibatch_size must be > 0");
    }
    if (cfg.epochs <= 0) {
        throw std::invalid_argument("PPOLearner: epochs must be > 0");
    }
    if (!std::isfinite(cfg.policy_lr) || cfg.policy_lr < 0.0) {
        throw std::invalid_argument("PPOLearner: policy_lr must be finite and >= 0");
    }
    if (!std::isfinite(cfg.critic_lr) || cfg.critic_lr < 0.0) {
        throw std::invalid_argument("PPOLearner: critic_lr must be finite and >= 0");
    }
    if (!std::isfinite(cfg.shared_head_lr)) {
        throw std::invalid_argument("PPOLearner: shared_head_lr must be finite (or negative sentinel)");
    }
    if (!std::isfinite(cfg.lr_final)) {
        throw std::invalid_argument("PPOLearner: lr_final must be finite (or negative sentinel)");
    }
    switch (cfg.lr_schedule) {
    case LRScheduleType::Constant:
    case LRScheduleType::Linear:
    case LRScheduleType::Cosine:
        break;
    default:
        throw std::invalid_argument("PPOLearner: unknown lr_schedule");
    }
    if (!std::isfinite(cfg.gamma) || cfg.gamma < 0.0f || cfg.gamma > 1.0f) {
        throw std::invalid_argument("PPOLearner: gamma must be in [0, 1]");
    }
    if (!std::isfinite(cfg.gae_lambda) || cfg.gae_lambda < 0.0f || cfg.gae_lambda > 1.0f) {
        throw std::invalid_argument("PPOLearner: gae_lambda must be in [0, 1]");
    }
    if (!std::isfinite(cfg.clip_coef) || cfg.clip_coef <= 0.0f) {
        throw std::invalid_argument("PPOLearner: clip_coef must be finite and > 0");
    }
    if (!std::isfinite(cfg.ent_coef) || cfg.ent_coef < 0.0f) {
        throw std::invalid_argument("PPOLearner: ent_coef must be finite and >= 0");
    }
    if (!std::isfinite(cfg.vf_coef) || cfg.vf_coef < 0.0f) {
        throw std::invalid_argument("PPOLearner: vf_coef must be finite and >= 0");
    }
    if (!std::isfinite(cfg.max_grad_norm) || cfg.max_grad_norm <= 0.0f) {
        throw std::invalid_argument("PPOLearner: max_grad_norm must be finite and > 0");
    }
    if (!std::isfinite(cfg.policy_temperature) || cfg.policy_temperature <= 0.0f) {
        throw std::invalid_argument("PPOLearner: policy_temperature must be finite and > 0");
    }
    if (!std::isfinite(cfg.reward_clip_range) || cfg.reward_clip_range < 0.0f) {
        throw std::invalid_argument("PPOLearner: reward_clip_range must be finite and >= 0");
    }
    if (cfg.amp_mode != AmpMode::None &&
        cfg.amp_mode != AmpMode::Fp16 &&
        cfg.amp_mode != AmpMode::Bf16) {
        throw std::invalid_argument("PPOLearner: unknown amp_mode");
    }
    if (!std::isfinite(cfg.amp_init_scale) || cfg.amp_init_scale <= 0.0f) {
        throw std::invalid_argument("PPOLearner: amp_init_scale must be finite and > 0");
    }
    if (cfg.amp_growth_interval <= 0) {
        throw std::invalid_argument("PPOLearner: amp_growth_interval must be > 0");
    }
    if (!cfg.policy.is_valid()) {
        throw std::invalid_argument("PPOLearner: policy PartialModelConfig is invalid");
    }
    if (!cfg.critic.is_valid()) {
        throw std::invalid_argument("PPOLearner: critic PartialModelConfig is invalid");
    }
}

} // namespace

PPOLearner::PPOLearner(
    int64_t obs_dim,
    int64_t num_actions,
    PPOLearnerConfig config,
    torch::Device device)
    : obs_dim_(obs_dim)
    , num_actions_(num_actions)
    , config_(std::move(config))
    , device_(device.is_cuda() ? normalize_cuda_device(device) : device)
{
    validate_ppo_config(obs_dim_, num_actions_, config_);
    if (config_.amp_mode != AmpMode::None && !device_.is_cuda()) {
        throw std::invalid_argument("PPOLearner: AMP modes (fp16/bf16) require a CUDA device");
    }
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    grad_scaler_.emplace(
        device_,
        config_.amp_init_scale,
        2.0,
        0.5,
        config_.amp_growth_interval,
        config_.amp_mode == AmpMode::Fp16);
    make_models(
        /*make_critic=*/true,
        obs_dim_,
        num_actions_,
        config_.shared_head,
        config_.policy,
        config_.critic,
        device_,
        models_);
    set_learning_rates(config_.policy_lr, config_.critic_lr, config_.shared_head_lr);
}

void PPOLearner::make_models(
    bool make_critic,
    int64_t obs_dim,
    int64_t num_actions,
    const PartialModelConfig& shared_head_config,
    const PartialModelConfig& policy_config,
    const PartialModelConfig& critic_config,
    torch::Device device,
    ModelSet& out_models)
{
    const torch::Device norm_dev = device.is_cuda() ? normalize_cuda_device(device) : device;
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (norm_dev.is_cuda()) {
        cuda_guard.emplace(norm_dev.index());
    }

    ModelConfig full_policy_cfg(policy_config);
    full_policy_cfg.num_inputs = obs_dim;
    full_policy_cfg.num_outputs = num_actions;
    full_policy_cfg.add_output_layer = true;
    full_policy_cfg.output_init_gain = 0.01;

    ModelConfig full_critic_cfg(critic_config);
    full_critic_cfg.num_inputs = obs_dim;
    full_critic_cfg.num_outputs = 1;
    full_critic_cfg.add_output_layer = true;
    full_critic_cfg.output_init_gain = 1.0;

    if (shared_head_config.is_valid()) {
        ModelConfig full_shared_cfg(shared_head_config);
        full_shared_cfg.num_inputs = obs_dim;
        full_shared_cfg.num_outputs = 0;
        full_shared_cfg.add_output_layer = false;

        const int64_t head_out = full_shared_cfg.layer_sizes.back();
        full_policy_cfg.num_inputs = head_out;
        full_critic_cfg.num_inputs = head_out;

        out_models.add(std::make_unique<Model>("shared_head", full_shared_cfg, norm_dev));
    }

    out_models.add(std::make_unique<Model>("policy", full_policy_cfg, norm_dev));
    if (make_critic) {
        out_models.add(std::make_unique<Model>("critic", full_critic_cfg, norm_dev));
    }
}

void PPOLearner::infer_actions_and_values(
    const torch::Tensor& obs,
    const torch::Tensor& action_masks,
    torch::Tensor& out_actions,
    torch::Tensor& out_log_probs,
    torch::Tensor& out_values)
{
    torch::NoGradGuard no_grad;
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    models_.set_train(false);

    torch::Tensor logits;
    torch::Tensor values;
    {
        CudaAutocastGuard autocast_guard(config_.amp_mode);
        torch::Tensor features = obs;
        if (auto* shared = models_.get("shared_head")) {
            features = shared->forward(features);
        }

        logits = models_.get("policy")->forward(features);
        values = models_.get("critic")->forward(features).squeeze(-1);
    }
    logits = logits.to(torch::kFloat32);
    values = values.to(torch::kFloat32);

    auto [actions, log_probs] = sample_masked_actions(
        logits,
        action_masks,
        config_.deterministic,
        config_.policy_temperature);

    out_actions = std::move(actions);
    out_log_probs = std::move(log_probs);
    out_values = std::move(values);
}

torch::Tensor PPOLearner::infer_critic(const torch::Tensor& obs) {
    torch::NoGradGuard no_grad;
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    models_.set_train(false);

    torch::Tensor values;
    {
        CudaAutocastGuard autocast_guard(config_.amp_mode);
        torch::Tensor features = obs;
        if (auto* shared = models_.get("shared_head")) {
            features = shared->forward(features);
        }
        values = models_.get("critic")->forward(features).squeeze(-1);
    }
    return values.to(torch::kFloat32);
}

torch::Tensor PPOLearner::infer_policy_probs(
    const torch::Tensor& obs,
    const torch::Tensor& action_masks)
{
    torch::NoGradGuard no_grad;
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    models_.set_train(false);

    torch::Tensor logits;
    {
        CudaAutocastGuard autocast_guard(config_.amp_mode);
        torch::Tensor features = obs;
        if (auto* shared = models_.get("shared_head")) {
            features = shared->forward(features);
        }
        logits = models_.get("policy")->forward(features);
    }
    logits = logits.to(torch::kFloat32);
    return masked_log_probs(logits, action_masks, config_.policy_temperature).probs;
}

PPOMetrics PPOLearner::learn(
    ExperienceBuffer& buffer,
    DistributedContext* dist,
    cudaStream_t stream)
{
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    cudaStream_t active_stream = stream;
    if (active_stream == nullptr && device_.is_cuda()) {
        active_stream = c10::cuda::getCurrentCUDAStream(device_.index()).stream();
    }

    models_.set_train(true);

    const int64_t total_samples = buffer.total_samples();
    const int64_t effective_mb_size = std::min(config_.minibatch_size, total_samples);
    if (effective_mb_size <= 0) {
        throw std::runtime_error("PPOLearner::learn: buffer has zero samples");
    }

    float explained_variance = 0.0f;
    {
        torch::NoGradGuard no_grad;
        const torch::Tensor y_true = buffer.returns().reshape({-1}).to(torch::kFloat32);
        const torch::Tensor y_pred = buffer.values().reshape({-1}).to(torch::kFloat32);
        const torch::Tensor var_y = torch::var(y_true, /*unbiased=*/false);
        const torch::Tensor var_diff = torch::var(y_true - y_pred, /*unbiased=*/false);
        const torch::Tensor ev =
            (1.0f - var_diff / (var_y + 1e-8f)).clamp(-10.0f, 1.0f);
        explained_variance = ev.item<float>();
    }

    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    torch::Tensor policy_loss_sum = torch::zeros({}, f32_opts);
    torch::Tensor value_loss_sum = torch::zeros({}, f32_opts);
    torch::Tensor entropy_sum = torch::zeros({}, f32_opts);
    torch::Tensor approx_kl_sum = torch::zeros({}, f32_opts);
    torch::Tensor clip_frac_sum = torch::zeros({}, f32_opts);

    std::vector<torch::Tensor> all_params = models_.all_parameters();
    Model* const shared_model = models_.get("shared_head");
    Model* const policy_model = models_.get("policy");
    Model* const critic_model = models_.get("critic");

    const bool train_policy = config_.policy_lr > 0.0;
    const bool train_critic = config_.critic_lr > 0.0;

    auto step_optimizers = [&]() {
        if (policy_frozen_) {
            // Warmup/BC->RL transition: freeze policy (and shared head) optimizer steps
            // while the critic keeps training normally.
            if (critic_model != nullptr) {
                critic_model->step_optim();
            }
        } else {
            models_.step_optims();
        }
    };

    int64_t mb_count = 0;
    int64_t overflow_skips = 0;
    int64_t nan_count = 0;

    for (int epoch = 0; epoch < config_.epochs; ++epoch) {
        const torch::Tensor perm = buffer.sample_permutation();

        for (int64_t start = 0; start < total_samples; start += effective_mb_size) {
            const int64_t end = std::min(start + effective_mb_size, total_samples);
            const MinibatchView mb = buffer.get_minibatch(perm, start, end);

            torch::Tensor logits;
            torch::Tensor new_value;
            {
                CudaAutocastGuard autocast_guard(config_.amp_mode);
                torch::Tensor features = mb.obs;
                if (shared_model != nullptr) {
                    features = shared_model->forward(features);
                }

                logits = policy_model->forward(features);
                new_value = critic_model->forward(features).squeeze(-1);
            }
            logits = logits.to(torch::kFloat32);
            new_value = new_value.to(torch::kFloat32);

            const MaskedCategorical cat =
                masked_log_probs(logits, mb.action_masks, config_.policy_temperature);
            torch::Tensor new_log_prob =
                cat.log_probs.gather(-1, mb.actions.unsqueeze(-1)).squeeze(-1);
            torch::Tensor entropy = masked_entropy(
                cat,
                config_.mask_entropy,
                config_.normalize_entropy);
            torch::Tensor entropy_mean = entropy.mean();

            torch::Tensor logratio = new_log_prob - mb.log_probs;
            torch::Tensor ratio = logratio.exp();

            torch::Tensor mb_adv = mb.advantages;
            if (config_.normalize_advantages) {
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(/*unbiased=*/false) + 1e-8f);
            }

            torch::Tensor pg_loss1 = -mb_adv * ratio;
            torch::Tensor pg_loss2 =
                -mb_adv * ratio.clamp(1.0f - config_.clip_coef, 1.0f + config_.clip_coef);
            torch::Tensor pg_loss = torch::max(pg_loss1, pg_loss2).mean();

            torch::Tensor v_loss;
            if (config_.clip_vloss) {
                torch::Tensor old_values = mb.returns - mb.advantages;
                torch::Tensor v_clipped = old_values +
                    (new_value - old_values).clamp(-config_.clip_coef, config_.clip_coef);
                torch::Tensor v_loss_unclipped = (new_value - mb.returns).pow(2);
                torch::Tensor v_loss_clipped = (v_clipped - mb.returns).pow(2);
                v_loss = 0.5f * torch::max(v_loss_unclipped, v_loss_clipped).mean();
            } else {
                v_loss = 0.5f * torch::mse_loss(new_value, mb.returns);
            }

            torch::Tensor total_loss;
            if (train_policy && train_critic) {
                total_loss = pg_loss - config_.ent_coef * entropy_mean + config_.vf_coef * v_loss;
            } else if (train_policy) {
                total_loss = pg_loss - config_.ent_coef * entropy_mean;
            } else if (train_critic) {
                total_loss = config_.vf_coef * v_loss;
            }

            if (total_loss.defined()) {
                models_.zero_grads(/*set_to_none=*/true);
                if (grad_scaler_->is_enabled()) {
                    grad_scaler_->scale_loss(total_loss).backward();
                    if (dist != nullptr && dist->is_distributed()) {
                        dist->allreduce_gradients(all_params, active_stream);
                    }
                    if (grad_scaler_->unscale_and_check(all_params)) {
                        const torch::Tensor total_norm =
                            clip_grad_norm_device(all_params, config_.max_grad_norm);
                        if (total_norm.defined() && !torch::isfinite(total_norm).item<bool>()) {
                            models_.zero_grads(/*set_to_none=*/true);
                            ++nan_count;
                        } else {
                            step_optimizers();
                        }
                    } else {
                        models_.zero_grads(/*set_to_none=*/true);
                        ++overflow_skips;
                    }
                    grad_scaler_->update();
                } else {
                    total_loss.backward();
                    if (dist != nullptr && dist->is_distributed()) {
                        dist->allreduce_gradients(all_params, active_stream);
                    }
                    const torch::Tensor total_norm =
                        clip_grad_norm_device(all_params, config_.max_grad_norm);
                    if (total_norm.defined() && !torch::isfinite(total_norm).item<bool>()) {
                        models_.zero_grads(/*set_to_none=*/true);
                        ++nan_count;
                    } else {
                        step_optimizers();
                    }
                }
            }

            {
                torch::NoGradGuard no_grad;
                const torch::Tensor ratio_det = ratio.detach();
                const torch::Tensor logratio_det = logratio.detach();
                const torch::Tensor approx_kl = ((ratio_det - 1.0f) - logratio_det).mean();
                const torch::Tensor clip_frac =
                    ((ratio_det - 1.0f).abs() > config_.clip_coef).to(torch::kFloat32).mean();

                policy_loss_sum.add_(pg_loss.detach());
                value_loss_sum.add_(v_loss.detach());
                entropy_sum.add_(entropy_mean.detach());
                approx_kl_sum.add_(approx_kl);
                clip_frac_sum.add_(clip_frac);
            }
            ++mb_count;
        }
    }

    const float inv_mb = 1.0f / static_cast<float>(mb_count);
    PPOMetrics metrics{};
    metrics.policy_loss = (policy_loss_sum * inv_mb).item<float>();
    metrics.value_loss = (value_loss_sum * inv_mb).item<float>();
    metrics.entropy = (entropy_sum * inv_mb).item<float>();
    metrics.approx_kl = (approx_kl_sum * inv_mb).item<float>();
    metrics.clip_fraction = (clip_frac_sum * inv_mb).item<float>();
    metrics.explained_variance = explained_variance;
    metrics.num_minibatches = mb_count;
    metrics.amp_scale = grad_scaler_->current_scale();
    metrics.amp_overflow_skips = overflow_skips;

    if (!std::isfinite(metrics.policy_loss) ||
        !std::isfinite(metrics.value_loss) ||
        !std::isfinite(metrics.entropy) ||
        !std::isfinite(metrics.approx_kl) ||
        !std::isfinite(metrics.clip_fraction) ||
        !std::isfinite(metrics.explained_variance) ||
        !std::isfinite(metrics.amp_scale)) {
        ++nan_count;
    }
    metrics.nan_count = nan_count;

    return metrics;
}

void PPOLearner::save_to(const std::filesystem::path& folder) const {
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    models_.save(folder, /*save_optims=*/true);
}

void PPOLearner::load_from(const std::filesystem::path& folder) {
    if (!std::filesystem::is_directory(folder)) {
        throw std::runtime_error(
            "PPOLearner::load_from: checkpoint directory does not exist: " + folder.string());
    }
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    models_.load(folder, /*allow_missing=*/false, /*load_optims=*/true);
    set_learning_rates(config_.policy_lr, config_.critic_lr, config_.shared_head_lr);
}

void PPOLearner::set_learning_rates(
    double policy_lr,
    double critic_lr,
    double shared_head_lr)
{
    if (!std::isfinite(policy_lr) || policy_lr < 0.0) {
        throw std::invalid_argument("PPOLearner: policy_lr must be finite and >= 0");
    }
    if (!std::isfinite(critic_lr) || critic_lr < 0.0) {
        throw std::invalid_argument("PPOLearner: critic_lr must be finite and >= 0");
    }
    if (!std::isfinite(shared_head_lr)) {
        throw std::invalid_argument("PPOLearner: shared_head_lr must be finite");
    }
    config_.policy_lr = policy_lr;
    config_.critic_lr = critic_lr;
    config_.shared_head_lr = shared_head_lr;
    models_.set_learning_rates(policy_lr, critic_lr, shared_head_lr);
}

void PPOLearner::apply_dynamic_config(const DynamicPPOConfig& ppo_cfg) {
    PPOLearnerConfig candidate = config_;
    candidate.policy_lr =
        ppo_cfg.policy_lr >= 0.0 ? ppo_cfg.policy_lr : ppo_cfg.lr;
    candidate.critic_lr =
        ppo_cfg.critic_lr >= 0.0 ? ppo_cfg.critic_lr : ppo_cfg.lr;
    candidate.shared_head_lr =
        ppo_cfg.shared_head_lr >= 0.0 ? ppo_cfg.shared_head_lr : ppo_cfg.lr;
    candidate.ent_coef = ppo_cfg.ent_coef;
    candidate.gamma = ppo_cfg.gamma;
    candidate.gae_lambda = ppo_cfg.gae_lambda;
    candidate.clip_coef = ppo_cfg.clip_range;
    candidate.epochs = ppo_cfg.epochs;
    candidate.minibatch_size = ppo_cfg.minibatch_size;
    candidate.vf_coef = ppo_cfg.vf_coef;
    candidate.max_grad_norm = ppo_cfg.max_grad_norm;
    validate_ppo_config(obs_dim_, num_actions_, candidate);

    config_ = std::move(candidate);
    set_learning_rates(config_.policy_lr, config_.critic_lr, config_.shared_head_lr);
}

} // namespace gigalearn_cuda
