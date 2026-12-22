#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gigalearn_cuda {

enum class ModelOptimType {
    Adam,
    AdamW
};

enum class ModelActivationType {
    ReLU,
    LeakyReLU,
    Sigmoid,
    Tanh
};

enum class ModelInitType {
    Default,
    Orthogonal
};

struct PartialModelConfig {
    std::vector<int64_t> layer_sizes = {};
    ModelActivationType activation_type = ModelActivationType::ReLU;
    ModelOptimType optim_type = ModelOptimType::Adam;
    ModelInitType init_type = ModelInitType::Orthogonal;
    bool add_layer_norm = false;
    bool add_output_layer = true;
    double adam_eps = 1e-5;

    [[nodiscard]] bool is_valid() const noexcept {
        if (layer_sizes.empty()) {
            return false;
        }
        for (int64_t size : layer_sizes) {
            if (size <= 0) {
                return false;
            }
        }
        return adam_eps >= 0.0;
    }
};

struct ModelConfig : PartialModelConfig {
    int64_t num_inputs = -1;
    int64_t num_outputs = -1;
    double output_init_gain = 1.0;

    ModelConfig() = default;
    explicit ModelConfig(const PartialModelConfig& partial)
        : PartialModelConfig(partial) {}

    [[nodiscard]] bool is_valid() const noexcept {
        return PartialModelConfig::is_valid() && num_inputs > 0 &&
               (num_outputs > 0 || !add_output_layer);
    }
};

class Model : public torch::nn::Module {
public:
    Model(std::string name, ModelConfig config, torch::Device device);

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) = delete;
    Model& operator=(Model&&) = delete;
    ~Model() override = default;

    torch::Tensor forward(const torch::Tensor& input);

    void set_optim_lr(double lr);
    void step_optim();
    void zero_grad(bool set_to_none = true);

    [[nodiscard]] std::filesystem::path get_model_path(
        const std::filesystem::path& folder) const;
    [[nodiscard]] std::filesystem::path get_optim_path(
        const std::filesystem::path& folder) const;

    void save(const std::filesystem::path& folder, bool save_optim = true) const;
    void load(
        const std::filesystem::path& folder,
        bool allow_missing = false,
        bool load_optim = true);

    [[nodiscard]] const std::string& name() const noexcept { return name_; }
    [[nodiscard]] const ModelConfig& config() const noexcept { return config_; }
    [[nodiscard]] torch::Device device() const noexcept { return device_; }
    [[nodiscard]] torch::optim::Optimizer& optimizer() noexcept { return *optim_; }
    [[nodiscard]] const torch::optim::Optimizer& optimizer() const noexcept { return *optim_; }
    [[nodiscard]] uint64_t param_count() const;

private:
    std::string name_;
    ModelConfig config_{};
    torch::Device device_;
    torch::nn::Sequential seq_{nullptr};
    std::unique_ptr<torch::optim::Optimizer> optim_;
};

class ModelSet {
public:
    ModelSet() = default;
    ModelSet(const ModelSet&) = delete;
    ModelSet& operator=(const ModelSet&) = delete;
    ModelSet(ModelSet&&) noexcept = default;
    ModelSet& operator=(ModelSet&&) noexcept = default;
    ~ModelSet() = default;

    Model* add(std::unique_ptr<Model> model);
    [[nodiscard]] Model* get(const std::string& name) noexcept;
    [[nodiscard]] const Model* get(const std::string& name) const noexcept;
    [[nodiscard]] Model* operator[](const std::string& name) noexcept { return get(name); }
    [[nodiscard]] const Model* operator[](const std::string& name) const noexcept { return get(name); }
    [[nodiscard]] bool contains(const std::string& name) const noexcept;

    void step_optims();
    void zero_grads(bool set_to_none = true);
    void set_train(bool train);
    void set_learning_rates(double lr);
    void set_learning_rates(
        double policy_lr,
        double critic_lr,
        double shared_head_lr = -1.0);

    void save(const std::filesystem::path& folder, bool save_optims = true) const;
    void load(
        const std::filesystem::path& folder,
        bool allow_missing = false,
        bool load_optims = true);

    [[nodiscard]] std::vector<torch::Tensor> all_parameters() const;
    [[nodiscard]] const std::map<std::string, std::unique_ptr<Model>>& models() const noexcept {
        return models_;
    }

private:
    std::map<std::string, std::unique_ptr<Model>> models_;
};

struct MaskedCategorical {
    torch::Tensor log_probs;
    torch::Tensor probs;
    torch::Tensor valid_mask;
};

[[nodiscard]] MaskedCategorical masked_log_probs(
    const torch::Tensor& logits,
    const torch::Tensor& action_masks,
    float temperature = 1.0f);

[[nodiscard]] std::pair<torch::Tensor, torch::Tensor> sample_masked_actions(
    const torch::Tensor& logits,
    const torch::Tensor& action_masks,
    bool deterministic = false,
    float temperature = 1.0f);

[[nodiscard]] torch::Tensor masked_entropy(
    const MaskedCategorical& cat,
    bool mask_entropy = false,
    bool normalize_entropy = false);

// Device-only L2 gradient norm clipping without CPU synchronization (.item()).
torch::Tensor clip_grad_norm_device(
    const std::vector<torch::Tensor>& params,
    float max_norm);

} // namespace gigalearn_cuda
