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
    Tanh,
    SiLU,
    GELU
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
    // Residual skip connections on hidden layers whose input width == output width
    // and that are not the first hidden layer (y = x + Act(LayerNorm?(Linear(x)))).
    bool residual = false;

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

    // Parameters of the underlying torch::nn::Sequential keyed exactly as
    // Sequential::named_parameters() (e.g. "0.weight", "2.linear.weight").
    // Used by the frozen .npz policy weight loader (--init-policy-weights).
    [[nodiscard]] std::vector<std::pair<std::string, torch::Tensor>> seq_named_parameters() const;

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

// Phase 5B: parsed metadata of a BC/IL policy export `.npz`
// (format "gigalearn-cuda-policy-npz", version 1). See tools/imit/contracts.py.
struct PolicyWeightsMetadata {
    std::string format;
    int64_t version = 0;
    int64_t obs_dim = 0;
    int64_t num_actions = 0;
    std::vector<int64_t> policy_layer_sizes;
    std::vector<int64_t> critic_layer_sizes;
    std::vector<int64_t> shared_head_layers;
    bool has_shared_head_layers = false;
    std::string activation;
    bool layer_norm = false;
    bool residual = false;
    bool shared_head = false;
    bool add_output_layer = true;
    std::string mode;
    bool normalize_obs = false;
    size_t policy_tensor_count = 0;
    size_t shared_head_tensor_count = 0;
};

// Loads an uncompressed `.npz` policy bundle into the "policy" (and, when
// present/required, "shared_head") models of `models`.
//
// - The archive must be a ZIP with stored (method 0, unencrypted) entries only;
//   the End-Of-Central-Directory record and central directory are parsed
//   explicitly (ZIP64 is rejected). Each entry is a NumPy `.npy` v1/v2/v3 array:
//   float32 weights (`<f4`, little-endian, `fortran_order: false`) keyed
//   `policy.<seq_key>` / `shared_head.<seq_key>`, plus a uint8 1-D `metadata`
//   entry holding UTF-8 JSON.
// - Metadata is validated against `expected_obs_dim`, `expected_num_actions`,
//   the optional `expected_mode` (compared only when both are non-empty), and
//   the active "policy"/"shared_head" ModelConfig topology (layer widths,
//   activation, LayerNorm, residual, shared-head presence, add_output_layer).
//   `normalize_obs=true` in metadata is rejected because observation
//   normalization statistics are not injected by this loader.
// - Weight keys must match the model's Sequential parameter names exactly
//   (missing/extra keys, dtype mismatches, shape mismatches, non-finite values
//   and corrupted ZIP entries all throw std::runtime_error). Loading is
//   all-or-nothing and copies in-place under torch::NoGradGuard so parameter
//   storage/addresses are preserved.
[[nodiscard]] PolicyWeightsMetadata load_policy_weights_npz(
    const std::filesystem::path& npz_path,
    ModelSet& models,
    int64_t expected_obs_dim,
    int64_t expected_num_actions,
    const std::string& expected_mode = "");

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

enum class AmpMode : uint8_t {
    None = 0,
    Fp16 = 1,
    Bf16 = 2
};

[[nodiscard]] torch::Device normalize_cuda_device(torch::Device device);

[[nodiscard]] AmpMode parse_amp_mode(const std::string& mode);
[[nodiscard]] const char* amp_mode_name(AmpMode mode) noexcept;

class CudaAutocastGuard {
public:
    explicit CudaAutocastGuard(AmpMode mode, bool cache_enabled = true);
    ~CudaAutocastGuard() noexcept;

    CudaAutocastGuard(const CudaAutocastGuard&) = delete;
    CudaAutocastGuard& operator=(const CudaAutocastGuard&) = delete;
    CudaAutocastGuard(CudaAutocastGuard&&) = delete;
    CudaAutocastGuard& operator=(CudaAutocastGuard&&) = delete;

    [[nodiscard]] bool active() const noexcept { return active_; }

private:
    bool active_ = false;
    bool prev_enabled_ = false;
    torch::ScalarType prev_dtype_ = torch::kFloat32;
    bool prev_cache_enabled_ = true;
};

class CudaGradScaler {
public:
    CudaGradScaler(
        torch::Device device,
        float init_scale = 65536.0f,
        double growth_factor = 2.0,
        double backoff_factor = 0.5,
        int64_t growth_interval = 2000,
        bool enabled = true);

    CudaGradScaler(const CudaGradScaler&) = delete;
    CudaGradScaler& operator=(const CudaGradScaler&) = delete;
    CudaGradScaler(CudaGradScaler&&) noexcept = default;
    CudaGradScaler& operator=(CudaGradScaler&&) noexcept = default;
    ~CudaGradScaler() = default;

    [[nodiscard]] bool is_enabled() const noexcept { return enabled_; }
    [[nodiscard]] const torch::Tensor& scale() const noexcept { return scale_; }
    [[nodiscard]] const torch::Tensor& growth_tracker() const noexcept { return growth_tracker_; }
    [[nodiscard]] const torch::Tensor& found_inf() const noexcept { return found_inf_; }
    [[nodiscard]] float current_scale() const;

    [[nodiscard]] torch::Tensor scale_loss(const torch::Tensor& loss) const;

    // Unscales defined gradients in-place and checks for NaN/Inf on GPU.
    // Returns true if finite (safe to clip and step), false if overflow occurred.
    [[nodiscard]] bool unscale_and_check(const std::vector<torch::Tensor>& params);

    // Updates scale_ and growth_tracker_ after unscale_and_check().
    void update();

private:
    torch::Device device_;
    bool enabled_ = true;
    double growth_factor_ = 2.0;
    double backoff_factor_ = 0.5;
    int64_t growth_interval_ = 2000;
    torch::Tensor scale_;
    torch::Tensor growth_tracker_;
    torch::Tensor found_inf_;
    bool has_unscaled_ = false;
};

// Device-only L2 gradient norm clipping without CPU synchronization (.item()).
torch::Tensor clip_grad_norm_device(
    const std::vector<torch::Tensor>& params,
    float max_norm);

} // namespace gigalearn_cuda
