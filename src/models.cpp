#include "gigalearn_cuda/models.hpp"

#include <torch/nn/init.h>
#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/linear.h>
#include <torch/nn/modules/normalization.h>
#include <torch/optim/adam.h>
#include <torch/optim/adamw.h>
#include <torch/serialize.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace gigalearn_cuda {
namespace {

void add_activation_module(torch::nn::Sequential& seq, ModelActivationType type) {
    switch (type) {
    case ModelActivationType::ReLU:
        seq->push_back(torch::nn::ReLU());
        return;
    case ModelActivationType::LeakyReLU:
        seq->push_back(torch::nn::LeakyReLU());
        return;
    case ModelActivationType::Sigmoid:
        seq->push_back(torch::nn::Sigmoid());
        return;
    case ModelActivationType::Tanh:
        seq->push_back(torch::nn::Tanh());
        return;
    }
    throw std::invalid_argument("Unknown ModelActivationType");
}

std::unique_ptr<torch::optim::Optimizer> make_optimizer(
    ModelOptimType type,
    std::vector<torch::Tensor> params,
    double lr,
    double adam_eps)
{
    switch (type) {
    case ModelOptimType::Adam: {
        auto opts = torch::optim::AdamOptions(lr).eps(adam_eps);
        return std::make_unique<torch::optim::Adam>(std::move(params), opts);
    }
    case ModelOptimType::AdamW: {
        auto opts = torch::optim::AdamWOptions(lr).eps(adam_eps);
        return std::make_unique<torch::optim::AdamW>(std::move(params), opts);
    }
    }
    throw std::invalid_argument("Unknown ModelOptimType");
}

void set_optimizer_lr(
    torch::optim::Optimizer& optimizer,
    ModelOptimType type,
    double lr)
{
    if (!std::isfinite(lr) || lr < 0.0) {
        throw std::invalid_argument("Learning rate must be finite and >= 0");
    }
    for (auto& group : optimizer.param_groups()) {
        switch (type) {
        case ModelOptimType::Adam:
            static_cast<torch::optim::AdamOptions&>(group.options()).lr(lr);
            break;
        case ModelOptimType::AdamW:
            static_cast<torch::optim::AdamWOptions&>(group.options()).lr(lr);
            break;
        }
    }
}

std::string to_upper_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::vector<std::vector<int64_t>> collect_seq_param_shapes(const torch::nn::Sequential& seq) {
    std::vector<std::vector<int64_t>> shapes;
    for (const auto& p : seq->parameters(/*recurse=*/true)) {
        shapes.emplace_back(p.sizes().begin(), p.sizes().end());
    }
    return shapes;
}

std::string format_shapes(const std::vector<std::vector<int64_t>>& shapes) {
    std::ostringstream oss;
    oss << "[ ";
    for (const auto& shape : shapes) {
        oss << "(";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) {
                oss << "x";
            }
            oss << shape[i];
        }
        oss << ") ";
    }
    oss << "]";
    return oss.str();
}

} // namespace

Model::Model(std::string name, ModelConfig config, torch::Device device)
    : name_(std::move(name))
    , config_(std::move(config))
    , device_(device)
    , seq_(torch::nn::Sequential())
{
    if (name_.empty()) {
        throw std::invalid_argument("Model name cannot be empty");
    }
    if (!config_.is_valid()) {
        throw std::invalid_argument("Invalid ModelConfig for model '" + name_ + "'");
    }

    int64_t last_size = config_.num_inputs;
    std::vector<torch::nn::Linear> hidden_linears;
    hidden_linears.reserve(config_.layer_sizes.size());
    torch::nn::Linear output_linear{nullptr};

    for (const int64_t width : config_.layer_sizes) {
        auto linear = torch::nn::Linear(last_size, width);
        hidden_linears.push_back(linear);
        seq_->push_back(linear);
        if (config_.add_layer_norm) {
            seq_->push_back(
                torch::nn::LayerNorm(torch::nn::LayerNormOptions({width})));
        }
        last_size = width;
        add_activation_module(seq_, config_.activation_type);
    }

    if (config_.add_output_layer) {
        output_linear = torch::nn::Linear(last_size, config_.num_outputs);
        seq_->push_back(output_linear);
    } else {
        config_.num_outputs = config_.layer_sizes.back();
    }

    register_module("seq", seq_);
    seq_->to(device_);

    if (config_.init_type == ModelInitType::Orthogonal) {
        torch::NoGradGuard no_grad;
        constexpr double kHiddenGain = 1.4142135623730950488; // sqrt(2.0)
        for (auto& linear : hidden_linears) {
            torch::nn::init::orthogonal_(linear->weight, kHiddenGain);
            if (linear->bias.defined()) {
                torch::nn::init::zeros_(linear->bias);
            }
        }
        if (output_linear) {
            torch::nn::init::orthogonal_(output_linear->weight, config_.output_init_gain);
            if (output_linear->bias.defined()) {
                torch::nn::init::zeros_(output_linear->bias);
            }
        }
    }

    optim_ = make_optimizer(
        config_.optim_type,
        this->parameters(/*recurse=*/true),
        0.0,
        config_.adam_eps);
}

torch::Tensor Model::forward(const torch::Tensor& input) {
    return seq_->forward(input);
}

void Model::set_optim_lr(double lr) {
    set_optimizer_lr(*optim_, config_.optim_type, lr);
}

void Model::step_optim() {
    optim_->step();
}

void Model::zero_grad(bool set_to_none) {
    optim_->zero_grad(set_to_none);
}

std::filesystem::path Model::get_model_path(const std::filesystem::path& folder) const {
    return folder / (to_upper_ascii(name_) + ".pt");
}

std::filesystem::path Model::get_optim_path(const std::filesystem::path& folder) const {
    return folder / (to_upper_ascii(name_) + "_OPTIM.pt");
}

void Model::save(const std::filesystem::path& folder, bool save_optim) const {
    std::filesystem::create_directories(folder);

    const std::filesystem::path model_path = get_model_path(folder);
    torch::save(seq_, model_path.string());

    if (save_optim) {
        torch::serialize::OutputArchive optim_archive;
        optim_->save(optim_archive);
        optim_archive.save_to(get_optim_path(folder).string());
    }
}

void Model::load(
    const std::filesystem::path& folder,
    bool allow_missing,
    bool load_optim)
{
    const std::filesystem::path model_path = get_model_path(folder);
    if (!std::filesystem::exists(model_path)) {
        if (allow_missing) {
            return;
        }
        throw std::runtime_error(
            "Model checkpoint '" + name_ + "' does not exist at: " + model_path.string());
    }

    const auto shapes_before = collect_seq_param_shapes(seq_);
    try {
        torch::load(seq_, model_path.string(), device_);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            "Failed to load model '" + name_ + "' from " + model_path.string() +
            ": " + e.what());
    }

    const auto shapes_after = collect_seq_param_shapes(seq_);
    if (shapes_before != shapes_after) {
        throw std::runtime_error(
            "Saved model '" + name_ + "' at " + model_path.string() +
            " has mismatched parameter shapes. Expected " + format_shapes(shapes_before) +
            ", got " + format_shapes(shapes_after));
    }

    seq_->to(device_);

    if (load_optim) {
        const std::filesystem::path optim_path = get_optim_path(folder);
        if (std::filesystem::exists(optim_path) &&
            std::filesystem::file_size(optim_path) > 0) {
            torch::serialize::InputArchive optim_archive;
            optim_archive.load_from(optim_path.string(), device_);
            optim_->load(optim_archive);
        }
    }
}

uint64_t Model::param_count() const {
    uint64_t total = 0;
    for (const auto& param : this->parameters(/*recurse=*/true)) {
        if (param.requires_grad()) {
            total += static_cast<uint64_t>(param.numel());
        }
    }
    return total;
}

Model* ModelSet::add(std::unique_ptr<Model> model) {
    if (!model) {
        throw std::invalid_argument("ModelSet::add received null model");
    }
    const std::string key = model->name();
    auto [it, inserted] = models_.emplace(key, std::move(model));
    if (!inserted) {
        it->second = std::move(model);
    }
    return it->second.get();
}

Model* ModelSet::get(const std::string& name) noexcept {
    const auto it = models_.find(name);
    return (it == models_.end()) ? nullptr : it->second.get();
}

const Model* ModelSet::get(const std::string& name) const noexcept {
    const auto it = models_.find(name);
    return (it == models_.end()) ? nullptr : it->second.get();
}

bool ModelSet::contains(const std::string& name) const noexcept {
    return models_.find(name) != models_.end();
}

void ModelSet::step_optims() {
    for (auto& [name, model] : models_) {
        (void)name;
        model->step_optim();
    }
}

void ModelSet::zero_grads(bool set_to_none) {
    for (auto& [name, model] : models_) {
        (void)name;
        model->zero_grad(set_to_none);
    }
}

void ModelSet::set_train(bool train) {
    for (auto& [name, model] : models_) {
        (void)name;
        model->train(train);
    }
}

void ModelSet::set_learning_rates(double lr) {
    for (auto& [name, model] : models_) {
        (void)name;
        model->set_optim_lr(lr);
    }
}

void ModelSet::set_learning_rates(
    double policy_lr,
    double critic_lr,
    double shared_head_lr)
{
    if (auto* policy = get("policy")) {
        policy->set_optim_lr(policy_lr);
    }
    if (auto* critic = get("critic")) {
        critic->set_optim_lr(critic_lr);
    }
    if (auto* shared = get("shared_head")) {
        shared->set_optim_lr(shared_head_lr >= 0.0 ? shared_head_lr : policy_lr);
    }
}

void ModelSet::save(const std::filesystem::path& folder, bool save_optims) const {
    std::filesystem::create_directories(folder);
    for (const auto& [name, model] : models_) {
        (void)name;
        model->save(folder, save_optims);
    }
}

void ModelSet::load(
    const std::filesystem::path& folder,
    bool allow_missing,
    bool load_optims)
{
    for (auto& [name, model] : models_) {
        (void)name;
        model->load(folder, allow_missing, load_optims);
    }
}

std::vector<torch::Tensor> ModelSet::all_parameters() const {
    std::vector<torch::Tensor> params;
    for (const auto& [name, model] : models_) {
        (void)name;
        auto model_params = model->parameters(/*recurse=*/true);
        params.insert(params.end(), model_params.begin(), model_params.end());
    }
    return params;
}

MaskedCategorical masked_log_probs(
    const torch::Tensor& logits,
    const torch::Tensor& action_masks,
    float temperature)
{
    if (!logits.defined() || !action_masks.defined()) {
        throw std::invalid_argument("masked_log_probs received undefined tensor");
    }
    if (logits.dim() != 2 || action_masks.sizes() != logits.sizes()) {
        throw std::invalid_argument("masked_log_probs expects matching 2D [B, A] tensors");
    }
    if (!std::isfinite(temperature) || temperature <= 0.0f) {
        throw std::invalid_argument("masked_log_probs requires finite temperature > 0");
    }

    constexpr float kDisabledLogit = -1e9f;
    torch::Tensor valid_mask = action_masks.to(torch::kBool);
    torch::Tensor scaled_logits =
        (temperature != 1.0f) ? (logits / temperature) : logits;
    torch::Tensor masked_logits = scaled_logits.masked_fill(~valid_mask, kDisabledLogit);
    torch::Tensor log_probs = torch::log_softmax(masked_logits, -1);
    torch::Tensor probs = log_probs.exp();

    return MaskedCategorical{
        std::move(log_probs),
        std::move(probs),
        std::move(valid_mask)};
}

std::pair<torch::Tensor, torch::Tensor> sample_masked_actions(
    const torch::Tensor& logits,
    const torch::Tensor& action_masks,
    bool deterministic,
    float temperature)
{
    const MaskedCategorical cat = masked_log_probs(logits, action_masks, temperature);
    torch::Tensor actions;
    if (deterministic) {
        actions = cat.log_probs.argmax(-1);
    } else {
        actions = torch::multinomial(cat.probs, 1, /*replacement=*/true).squeeze(-1);
    }
    torch::Tensor selected_log_probs =
        cat.log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1);
    return {std::move(actions), std::move(selected_log_probs)};
}

torch::Tensor masked_entropy(
    const MaskedCategorical& cat,
    bool mask_entropy,
    bool normalize_entropy)
{
    torch::Tensor terms = torch::where(
        cat.valid_mask,
        cat.probs * cat.log_probs,
        torch::zeros_like(cat.probs));
    torch::Tensor ent = -terms.sum(-1);

    if (normalize_entropy) {
        if (mask_entropy) {
            torch::Tensor valid_counts =
                cat.valid_mask.to(torch::kFloat32).sum(-1).clamp_min(2.0f);
            ent = ent / valid_counts.log();
        } else {
            const float denom = std::log(static_cast<float>(cat.probs.size(-1)));
            if (denom > 0.0f) {
                ent = ent / denom;
            }
        }
    }
    return ent;
}

torch::Tensor clip_grad_norm_device(
    const std::vector<torch::Tensor>& params,
    float max_norm)
{
    torch::NoGradGuard no_grad;
    if (max_norm <= 0.0f) {
        throw std::invalid_argument("clip_grad_norm_device requires max_norm > 0");
    }

    std::vector<torch::Tensor> grads;
    grads.reserve(params.size());
    for (const auto& param : params) {
        const auto& grad = param.grad();
        if (grad.defined()) {
            grads.push_back(grad);
        }
    }
    if (grads.empty()) {
        return {};
    }

    std::vector<torch::Tensor> norms;
    norms.reserve(grads.size());
    for (const auto& grad : grads) {
        norms.push_back(grad.detach().norm(2));
    }

    torch::Tensor total_norm =
        (norms.size() == 1) ? norms[0] : torch::stack(norms).norm(2);
    torch::Tensor clip_coef = (max_norm / (total_norm + 1e-6f)).clamp_max(1.0f);
    for (auto& grad : grads) {
        grad.mul_(clip_coef);
    }
    return total_norm;
}

} // namespace gigalearn_cuda
