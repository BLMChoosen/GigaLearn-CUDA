// Phase 5A Torch tests (network architecture, PPO schedules/freeze, guard eval).
// W1 owns the network/PPO section; W4 appends guard eval tests.
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/experience_buffer.hpp"
#include "gigalearn_cuda/learner.hpp"
#include "gigalearn_cuda/models.hpp"
#include "gigalearn_cuda/ppo_learner.hpp"

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gigalearn_cuda;

namespace {

int g_failures = 0;

#define T_CHECK(cond)                                                                  \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ << " : " #cond \
                      << "\n";                                                         \
            ++g_failures;                                                              \
        }                                                                              \
    } while (false)

#define T_CHECK_MSG(cond, msg_expr)                                   \
    do {                                                              \
        if (!(cond)) {                                                \
            std::ostringstream _oss;                                  \
            _oss << msg_expr;                                         \
            std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ \
                      << " : " #cond << " (" << _oss.str() << ")\n";  \
            ++g_failures;                                             \
        }                                                             \
    } while (false)

class TempDirGuard {
public:
    explicit TempDirGuard(const std::string& prefix) {
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        path_ = std::filesystem::temp_directory_path() /
            (prefix + "_" + std::to_string(stamp));
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }

    ~TempDirGuard() noexcept {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;

    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

bool near_double(double actual, double expected, double tol = 1e-12) {
    return std::isfinite(actual) && std::fabs(actual - expected) <= tol;
}

float max_abs_diff(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.sizes() != b.sizes()) {
        return std::numeric_limits<float>::infinity();
    }
    const torch::Tensor diff =
        (a.detach().to(torch::kCPU).to(torch::kFloat32) -
         b.detach().to(torch::kCPU).to(torch::kFloat32))
            .abs();
    return diff.max().item<float>();
}

void assert_all_finite(const torch::Tensor& t, const char* label) {
    const torch::Tensor cpu_t = t.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const float* ptr = cpu_t.data_ptr<float>();
    const int64_t n = cpu_t.numel();
    bool ok = true;
    for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) {
            ok = false;
            break;
        }
    }
    T_CHECK_MSG(ok, label << " has non-finite values");
}

std::unique_ptr<Model> make_model(
    const std::string& name,
    std::vector<int64_t> layer_sizes,
    int64_t num_inputs,
    int64_t num_outputs,
    ModelActivationType activation,
    bool layer_norm,
    bool residual,
    const torch::Device& dev)
{
    ModelConfig cfg;
    cfg.layer_sizes = std::move(layer_sizes);
    cfg.activation_type = activation;
    cfg.add_layer_norm = layer_norm;
    cfg.residual = residual;
    cfg.num_inputs = num_inputs;
    cfg.num_outputs = num_outputs;
    return std::make_unique<Model>(name, std::move(cfg), dev);
}

std::vector<torch::Tensor> clone_model_params(Model* model) {
    std::vector<torch::Tensor> out;
    for (const torch::Tensor& p : model->parameters(/*recurse=*/true)) {
        out.push_back(p.detach().clone());
    }
    return out;
}

float max_param_diff(
    const std::vector<torch::Tensor>& a,
    const std::vector<torch::Tensor>& b)
{
    if (a.size() != b.size()) {
        return std::numeric_limits<float>::infinity();
    }
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, max_abs_diff(a[i], b[i]));
    }
    return worst;
}

double model_optimizer_lr(const Model* model) {
    const auto& groups = model->optimizer().param_groups();
    if (groups.empty()) {
        return -1.0;
    }
    if (model->config().optim_type == ModelOptimType::AdamW) {
        return static_cast<const torch::optim::AdamWOptions&>(groups[0].options()).lr();
    }
    return static_cast<const torch::optim::AdamOptions&>(groups[0].options()).lr();
}

std::string read_file_text(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::vector<std::string> split_nonempty_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty()) {
            lines.push_back(line);
        }
    }
    return lines;
}

double parse_json_number_field(const std::string& line, const std::string& key) {
    const std::string needle = "\"" + key + "\":";
    const size_t pos = line.find(needle);
    if (pos == std::string::npos) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    size_t idx = pos + needle.size();
    while (idx < line.size() && (line[idx] == ' ' || line[idx] == '\t')) {
        ++idx;
    }
    const char* start = line.c_str() + idx;
    char* end = nullptr;
    const double value = std::strtod(start, &end);
    if (end == start) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return value;
}

// =============================================================================
// 1. SiLU / GELU forward + backward finite on CUDA
// =============================================================================
void test_activations_silu_gelu(const torch::Device& dev) {
    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    for (ModelActivationType act :
         {ModelActivationType::SiLU, ModelActivationType::GELU}) {
        for (bool ln : {false, true}) {
            auto model = make_model(
                "act", {32, 32}, 20, 8, act, ln, /*residual=*/false, dev);
            model->set_optim_lr(1e-3);
            auto x = torch::randn({8, 20}, f32_opts);
            auto y = model->forward(x);
            T_CHECK(y.sizes() == (torch::IntArrayRef{8, 8}));
            assert_all_finite(y, "activation forward");
            auto loss = y.pow(2).mean();
            model->zero_grad(true);
            loss.backward();
            bool any_grad = false;
            for (const auto& p : model->parameters(/*recurse=*/true)) {
                if (p.grad().defined()) {
                    assert_all_finite(p.grad(), "activation grad");
                    any_grad = true;
                }
            }
            T_CHECK(any_grad);
            model->step_optim();
            auto y2 = model->forward(x);
            assert_all_finite(y2, "activation post-step forward");
        }
    }
}

// =============================================================================
// 2. Variable widths ([1024,1024,512,512]) and separate critic dims
// =============================================================================
void test_variable_dims_and_modelset(const torch::Device& dev) {
    constexpr int64_t obs_dim = 24;
    constexpr int64_t num_actions = 10;
    PPOLearnerConfig cfg{};
    cfg.rollout_steps = 8;
    cfg.minibatch_size = 512;
    cfg.epochs = 1;
    cfg.policy_lr = 1e-4;
    cfg.critic_lr = 3e-4;
    cfg.policy.layer_sizes = {1024, 1024, 512, 512};
    cfg.policy.activation_type = ModelActivationType::SiLU;
    cfg.policy.add_layer_norm = true;
    cfg.policy.residual = true;
    cfg.critic.layer_sizes = {512, 512, 256, 256};
    cfg.critic.activation_type = ModelActivationType::GELU;
    cfg.critic.add_layer_norm = false;
    cfg.critic.residual = true;

    PPOLearner ppo(obs_dim, num_actions, cfg, dev);
    T_CHECK(ppo.config().policy_lr == 1e-4);
    T_CHECK(ppo.config().critic_lr == 3e-4);
    Model* policy = ppo.models().get("policy");
    Model* critic = ppo.models().get("critic");
    T_CHECK(policy != nullptr && critic != nullptr);
    T_CHECK(policy->config().layer_sizes == (std::vector<int64_t>{1024, 1024, 512, 512}));
    T_CHECK(critic->config().layer_sizes == (std::vector<int64_t>{512, 512, 256, 256}));
    T_CHECK(policy->config().residual && critic->config().residual);
    T_CHECK(policy->param_count() > critic->param_count());

    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    const auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(dev);
    auto obs = torch::randn({4, obs_dim}, f32_opts);
    auto masks = torch::ones({4, num_actions}, u8_opts);

    auto probs = ppo.infer_policy_probs(obs, masks);
    T_CHECK(probs.sizes() == (torch::IntArrayRef{4, num_actions}));
    assert_all_finite(probs, "variable-dims probs");
    T_CHECK((probs.sum(-1) - 1.0f).abs().max().item<float>() < 1e-4f);

    torch::Tensor actions, log_probs, values;
    ppo.infer_actions_and_values(obs, masks, actions, log_probs, values);
    T_CHECK(actions.sizes() == (torch::IntArrayRef{4}));
    T_CHECK(log_probs.sizes() == (torch::IntArrayRef{4}));
    T_CHECK(values.sizes() == (torch::IntArrayRef{4}));
    assert_all_finite(log_probs, "variable-dims log_probs");
    assert_all_finite(values, "variable-dims values");

    ppo.models().set_train(true);
    ppo.models().zero_grads(true);
    auto logits = policy->forward(obs);
    auto val = critic->forward(obs);
    T_CHECK(logits.sizes() == (torch::IntArrayRef{4, num_actions}));
    T_CHECK(val.sizes() == (torch::IntArrayRef{4, 1}));
    T_CHECK((val.squeeze(-1) - ppo.infer_critic(obs)).abs().max().item<float>() < 1e-4f);
    auto loss = logits.pow(2).mean() + val.pow(2).mean();
    loss.backward();
    for (const auto& p : policy->parameters(/*recurse=*/true)) {
        T_CHECK(p.grad().defined());
        assert_all_finite(p.grad(), "variable-dims policy grad");
    }
    for (const auto& p : critic->parameters(/*recurse=*/true)) {
        T_CHECK(p.grad().defined());
        assert_all_finite(p.grad(), "variable-dims critic grad");
    }
    ppo.models().step_optims();
}

// =============================================================================
// 3. Residual on/off + save/load round-trip (weights + optimizer bit-identical)
// =============================================================================
void test_residual_and_checkpoint_roundtrip(const torch::Device& dev) {
    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    constexpr int64_t kIn = 12;
    constexpr int64_t kOut = 6;
    const std::vector<int64_t> dims{64, 64, 32, 32};

    int variant = 0;
    for (bool residual : {false, true}) {
        for (bool ln : {false, true}) {
            ++variant;
            torch::manual_seed(1000 + variant);
            TempDirGuard dir("gigalearn_p5_residual");
            auto model = make_model(
                "res", dims, kIn, kOut, ModelActivationType::Tanh, ln, residual, dev);
            model->set_optim_lr(1e-3);

            // Structural check: legacy Sequential when residual=false, custom blocks otherwise.
            const auto keys = model->named_parameters().keys();
            bool has_block_linear = false;
            bool first_is_legacy = false;
            for (const auto& key : keys) {
                if (key.find(".linear.") != std::string::npos) {
                    has_block_linear = true;
                }
                if (key == "seq.0.weight") {
                    first_is_legacy = true;
                }
            }
            // First layer (index 0) is always a legacy Linear->[LayerNorm]->Activation chain.
            T_CHECK(first_is_legacy);
            if (residual) {
                T_CHECK_MSG(has_block_linear, "residual model missing ResidualBlock params");
            } else {
                T_CHECK(!has_block_linear);
            }

            auto x1 = torch::randn({16, kIn}, f32_opts);
            auto x2 = torch::randn({16, kIn}, f32_opts);
            auto probe = torch::randn({8, kIn}, f32_opts);

            auto run_step = [](Model& m, const torch::Tensor& x) {
                m.train(true);
                m.zero_grad(true);
                auto y = m.forward(x);
                auto loss = y.pow(2).mean();
                loss.backward();
                for (const auto& p : m.parameters(/*recurse=*/true)) {
                    T_CHECK(p.grad().defined());
                    assert_all_finite(p.grad(), "residual grad");
                }
                m.step_optim();
            };

            // Forward/backward + output shape.
            auto y = model->forward(x1);
            T_CHECK(y.sizes() == (torch::IntArrayRef{16, kOut}));
            assert_all_finite(y, "residual forward");
            run_step(*model, x1);
            run_step(*model, x1);

            // Deterministic inference.
            model->train(false);
            auto p1 = model->forward(probe).detach().clone();
            auto p2 = model->forward(probe).detach().clone();
            T_CHECK(max_abs_diff(p1, p2) == 0.0f);

            model->save(dir.path(), /*save_optim=*/true);
            T_CHECK(std::filesystem::exists(dir.path() / "RES.pt"));
            T_CHECK(std::filesystem::exists(dir.path() / "RES_OPTIM.pt"));

            auto loaded = make_model(
                "res", dims, kIn, kOut, ModelActivationType::Tanh, ln, residual, dev);
            loaded->load(dir.path(), /*allow_missing=*/false, /*load_optim=*/true);
            loaded->set_optim_lr(1e-3);
            loaded->train(false);

            // Loaded parameters bit-identical.
            auto orig_params = clone_model_params(model.get());
            auto loaded_params = clone_model_params(loaded.get());
            T_CHECK_MSG(
                max_param_diff(orig_params, loaded_params) == 0.0f,
                "residual=" << residual << " ln=" << ln << " loaded params differ");

            // Forward parity after load.
            auto loaded_probe = loaded->forward(probe).detach().clone();
            T_CHECK_MSG(
                max_abs_diff(p1, loaded_probe) == 0.0f,
                "residual=" << residual << " ln=" << ln << " forward mismatch after load");

            // One more identical optimizer step: proves Adam state round-tripped bit-identically.
            run_step(*model, x2);
            run_step(*loaded, x2);
            auto orig_after = clone_model_params(model.get());
            auto loaded_after = clone_model_params(loaded.get());
            T_CHECK_MSG(
                max_param_diff(orig_after, loaded_after) == 0.0f,
                "residual=" << residual << " ln=" << ln
                            << " post-step mismatch (optimizer state) diff="
                            << max_param_diff(orig_after, loaded_after));
        }
    }
}

// =============================================================================
// 4. LR schedule helpers + PPO config/LR validation + dynamic config
// =============================================================================
void test_lr_schedule_helpers_and_validation(const torch::Device& dev) {
    T_CHECK(parse_lr_schedule("constant") == LRScheduleType::Constant);
    T_CHECK(parse_lr_schedule("linear") == LRScheduleType::Linear);
    T_CHECK(parse_lr_schedule("cosine") == LRScheduleType::Cosine);
    T_CHECK(std::string(lr_schedule_name(LRScheduleType::Constant)) == "constant");
    T_CHECK(std::string(lr_schedule_name(LRScheduleType::Linear)) == "linear");
    T_CHECK(std::string(lr_schedule_name(LRScheduleType::Cosine)) == "cosine");

    for (const std::string& bad : {"", "exponential", "step", "constantt"}) {
        bool threw = false;
        try {
            (void)parse_lr_schedule(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "parse_lr_schedule accepted invalid '" << bad << "'");
    }

    const double base = 1e-3;
    const double final_lr = 1e-4;
    const double ratio = final_lr / base;

    // Constant: factor always 1.
    for (double p : {0.0, 0.25, 0.5, 1.0}) {
        T_CHECK(near_double(
            lr_schedule_factor(LRScheduleType::Constant, base, final_lr, p), 1.0));
    }
    // Linear: 1 + (ratio - 1) * p.
    T_CHECK(near_double(lr_schedule_factor(LRScheduleType::Linear, base, final_lr, 0.0), 1.0));
    T_CHECK(near_double(
        lr_schedule_factor(LRScheduleType::Linear, base, final_lr, 0.5),
        0.5 * (1.0 + ratio)));
    T_CHECK(near_double(
        base * lr_schedule_factor(LRScheduleType::Linear, base, final_lr, 1.0), final_lr));
    T_CHECK(near_double(
        lr_schedule_factor(LRScheduleType::Linear, base, final_lr, -1.0), 1.0));
    T_CHECK(near_double(
        lr_schedule_factor(LRScheduleType::Linear, base, final_lr, 2.0), ratio));
    // Cosine: final_ratio + (1 - final_ratio) * 0.5 * (1 + cos(pi * p)).
    T_CHECK(near_double(lr_schedule_factor(LRScheduleType::Cosine, base, final_lr, 0.0), 1.0));
    T_CHECK(near_double(
        lr_schedule_factor(LRScheduleType::Cosine, base, final_lr, 0.5),
        ratio + (1.0 - ratio) * 0.5));
    T_CHECK(near_double(
        base * lr_schedule_factor(LRScheduleType::Cosine, base, final_lr, 1.0), final_lr));
    T_CHECK(near_double(
        lr_schedule_factor(LRScheduleType::Cosine, base, final_lr, 1.5), ratio));
    // final_lr < 0 => same as base lr (factor 1 at all progress values).
    for (LRScheduleType s :
         {LRScheduleType::Constant, LRScheduleType::Linear, LRScheduleType::Cosine}) {
        T_CHECK(near_double(lr_schedule_factor(s, base, -1.0, 0.5), 1.0));
        T_CHECK(near_double(lr_schedule_factor(s, base, base, 0.5), 1.0));
    }
    // base_lr <= 0 => factor 1.
    T_CHECK(near_double(lr_schedule_factor(LRScheduleType::Cosine, 0.0, final_lr, 0.5), 1.0));
    T_CHECK(near_double(lr_schedule_factor(LRScheduleType::Linear, -1.0, final_lr, 0.5), 1.0));

    // PPOLearnerConfig validation rejects invalid LRs / schedule.
    auto base_cfg = [&]() {
        PPOLearnerConfig cfg{};
        cfg.rollout_steps = 4;
        cfg.minibatch_size = 16;
        cfg.epochs = 1;
        cfg.policy.layer_sizes = {16};
        cfg.critic.layer_sizes = {16};
        cfg.policy.activation_type = ModelActivationType::Tanh;
        cfg.critic.activation_type = ModelActivationType::Tanh;
        return cfg;
    };
    auto expect_ctor_throws = [&](PPOLearnerConfig cfg, const char* label) {
        bool threw = false;
        try {
            PPOLearner ppo(16, 4, std::move(cfg), dev);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, label);
    };
    {
        auto c = base_cfg();
        c.policy_lr = -1.0;
        expect_ctor_throws(std::move(c), "negative policy_lr accepted");
    }
    {
        auto c = base_cfg();
        c.critic_lr = -0.01;
        expect_ctor_throws(std::move(c), "negative critic_lr accepted");
    }
    {
        auto c = base_cfg();
        c.policy_lr = std::numeric_limits<double>::quiet_NaN();
        expect_ctor_throws(std::move(c), "NaN policy_lr accepted");
    }
    {
        auto c = base_cfg();
        c.critic_lr = std::numeric_limits<double>::infinity();
        expect_ctor_throws(std::move(c), "Inf critic_lr accepted");
    }
    {
        auto c = base_cfg();
        c.shared_head_lr = std::numeric_limits<double>::quiet_NaN();
        expect_ctor_throws(std::move(c), "NaN shared_head_lr accepted");
    }
    {
        auto c = base_cfg();
        c.lr_final = std::numeric_limits<double>::infinity();
        expect_ctor_throws(std::move(c), "Inf lr_final accepted");
    }
    {
        auto c = base_cfg();
        c.lr_schedule = static_cast<LRScheduleType>(99);
        expect_ctor_throws(std::move(c), "invalid lr_schedule enum accepted");
    }

    // set_learning_rates (2 and 3 args), fallback semantics, validation, dynamic config.
    {
        auto c = base_cfg();
        c.policy.layer_sizes = {16, 16};
        c.critic.layer_sizes = {16, 16};
        c.shared_head.layer_sizes = {16};
        c.shared_head.activation_type = ModelActivationType::Tanh;
        c.shared_head.add_output_layer = false;
        c.policy_lr = 3e-4;
        c.critic_lr = 3e-4;
        c.shared_head_lr = -1.0;
        c.lr_schedule = LRScheduleType::Cosine;
        c.lr_final = 1e-5;
        PPOLearner ppo(16, 4, c, dev);
        Model* policy = ppo.models().get("policy");
        Model* critic = ppo.models().get("critic");
        Model* shared = ppo.models().get("shared_head");
        T_CHECK(policy != nullptr && critic != nullptr && shared != nullptr);
        T_CHECK(model_optimizer_lr(shared) == 3e-4);

        // 2-arg backwards-compatible overload falls back to min(policy, critic).
        ppo.set_learning_rates(1e-4, 3e-4);
        T_CHECK(model_optimizer_lr(policy) == 1e-4);
        T_CHECK(model_optimizer_lr(critic) == 3e-4);
        T_CHECK(model_optimizer_lr(shared) == 1e-4);

        // Explicit shared_head_lr.
        ppo.set_learning_rates(1e-4, 3e-4, 2e-4);
        T_CHECK(model_optimizer_lr(shared) == 2e-4);
        T_CHECK(ppo.config().shared_head_lr == 2e-4);

        auto expect_set_throws = [&](double plr, double clr, double slr, const char* label) {
            bool threw = false;
            try {
                ppo.set_learning_rates(plr, clr, slr);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            T_CHECK_MSG(threw, label);
        };
        expect_set_throws(-1.0, 1e-4, 1e-4, "set_learning_rates negative policy_lr");
        expect_set_throws(1e-4, std::numeric_limits<double>::quiet_NaN(), 1e-4,
                          "set_learning_rates NaN critic_lr");
        expect_set_throws(1e-4, 1e-4, std::numeric_limits<double>::infinity(),
                          "set_learning_rates Inf shared_head_lr");

        // apply_dynamic_config resolves optional fields and preserves structural schedule.
        DynamicPPOConfig dyn{};
        dyn.lr = 5e-4;
        dyn.policy_lr = -1.0;   // inherit lr
        dyn.critic_lr = 2e-4;   // explicit
        dyn.shared_head_lr = -1.0; // inherit lr
        dyn.epochs = 1;
        dyn.minibatch_size = 16;
        ppo.apply_dynamic_config(dyn);
        T_CHECK(ppo.config().policy_lr == 5e-4);
        T_CHECK(ppo.config().critic_lr == 2e-4);
        T_CHECK(ppo.config().shared_head_lr == 5e-4);
        T_CHECK(ppo.config().lr_schedule == LRScheduleType::Cosine);
        T_CHECK(ppo.config().lr_final == 1e-5);
        T_CHECK(model_optimizer_lr(policy) == 5e-4);
        T_CHECK(model_optimizer_lr(critic) == 2e-4);
        T_CHECK(model_optimizer_lr(shared) == 5e-4);
    }

    // Learner rejects negative freeze_policy_updates.
    {
        bool threw = false;
        try {
            LearnerConfig cfg{};
            cfg.freeze_policy_updates = -1;
            Learner learner(std::move(cfg));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK(threw);
    }
}

// =============================================================================
// 5. Policy freeze: policy/shared unchanged, critic updates
// =============================================================================
void test_policy_freeze_ppo_learner(const torch::Device& dev) {
    constexpr int64_t obs_dim = 16;
    constexpr int64_t num_actions = 4;
    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    const auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(dev);
    const auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(dev);

    torch::manual_seed(777);
    ExperienceBuffer buffer(8, 4, 1, obs_dim, num_actions, dev);
    buffer.obs().copy_(torch::randn({8, 4, obs_dim}, f32_opts));
    buffer.action_masks().fill_(1);
    buffer.actions().copy_(torch::randint(0, num_actions, {8, 4}, i64_opts));
    buffer.log_probs().fill_(-std::log(static_cast<float>(num_actions)));
    buffer.values().copy_(torch::randn({8, 4}, f32_opts));
    buffer.advantages().copy_(torch::randn({8, 4}, f32_opts));
    buffer.returns().copy_(torch::randn({8, 4}, f32_opts));
    buffer.terminated().zero_();
    buffer.truncated().zero_();

    PPOLearnerConfig cfg{};
    cfg.rollout_steps = 8;
    cfg.minibatch_size = 16;
    cfg.epochs = 1;
    cfg.policy_lr = 1e-3;
    cfg.critic_lr = 1e-3;
    cfg.shared_head_lr = 1e-3;
    cfg.policy.layer_sizes = {32, 32};
    cfg.policy.activation_type = ModelActivationType::SiLU;
    cfg.policy.residual = true;
    cfg.critic.layer_sizes = {32, 32};
    cfg.critic.activation_type = ModelActivationType::SiLU;
    cfg.critic.residual = true;
    cfg.shared_head.layer_sizes = {32};
    cfg.shared_head.activation_type = ModelActivationType::SiLU;
    cfg.shared_head.add_output_layer = false;

    PPOLearner ppo(obs_dim, num_actions, cfg, dev);
    Model* policy = ppo.models().get("policy");
    Model* critic = ppo.models().get("critic");
    Model* shared = ppo.models().get("shared_head");
    T_CHECK(policy != nullptr && critic != nullptr && shared != nullptr);

    auto policy_before = clone_model_params(policy);
    auto critic_before = clone_model_params(critic);
    auto shared_before = clone_model_params(shared);

    T_CHECK(!ppo.policy_frozen());
    ppo.set_policy_frozen(true);
    T_CHECK(ppo.policy_frozen());

    for (int i = 0; i < 2; ++i) {
        const PPOMetrics metrics = ppo.learn(buffer);
        T_CHECK_MSG(metrics.nan_count == 0, "frozen learn nan_count=" << metrics.nan_count);
        T_CHECK(std::isfinite(metrics.policy_loss));
        T_CHECK(std::isfinite(metrics.value_loss));
        T_CHECK(std::isfinite(metrics.entropy));
    }

    auto policy_after_frozen = clone_model_params(policy);
    auto critic_after_frozen = clone_model_params(critic);
    auto shared_after_frozen = clone_model_params(shared);
    T_CHECK_MSG(
        max_param_diff(policy_before, policy_after_frozen) == 0.0f,
        "policy changed while frozen");
    T_CHECK_MSG(
        max_param_diff(shared_before, shared_after_frozen) == 0.0f,
        "shared_head changed while frozen");
    T_CHECK_MSG(
        max_param_diff(critic_before, critic_after_frozen) > 0.0f,
        "critic did not update while frozen");

    // Unfreeze: policy and shared head train again.
    ppo.set_policy_frozen(false);
    const PPOMetrics unfrozen = ppo.learn(buffer);
    T_CHECK(unfrozen.nan_count == 0);
    auto policy_after_unfrozen = clone_model_params(policy);
    auto shared_after_unfrozen = clone_model_params(shared);
    T_CHECK_MSG(
        max_param_diff(policy_after_frozen, policy_after_unfrozen) > 0.0f,
        "policy did not update after unfreeze");
    T_CHECK_MSG(
        max_param_diff(shared_after_frozen, shared_after_unfrozen) > 0.0f,
        "shared_head did not update after unfreeze");
}

// =============================================================================
// 6. Tiny Learner end-to-end: residual + SiLU + cosine schedule + separate LRs
//    + freeze persistence across resume + metrics keys + CUDA Graph
// =============================================================================
void test_learner_phase5_end_to_end(const torch::Device& dev) {
    (void)dev;
    TempDirGuard tmp("gigalearn_p5_learner");
    const auto ckpt_dir = tmp.path() / "ckpt";
    const auto metrics_path = tmp.path() / "metrics.jsonl";

    auto make_cfg = [&](int64_t total_steps, int64_t freeze_updates) {
        LearnerConfig cfg{};
        cfg.mode = "1v1";
        cfg.env_config.num_envs = 64;
        cfg.env_config.cars_per_env = 2;
        cfg.env_config.default_tick_skip = 8;
        cfg.env_config.seed = 4242ULL;
        cfg.env_config.terminal_config.use_goal_score = true;
        cfg.env_config.terminal_config.use_timeout = true;
        cfg.env_config.terminal_config.timeout_seconds = 300.0f;
        cfg.env_config.reward_config.goal.weight = 10.0f;
        cfg.env_config.reward_config.touch.weight = 1.0f;
        cfg.env_config.reward_config.velocity_ball_to_goal.weight = 0.5f;
        cfg.env_config.reward_config.velocity_player_to_ball.weight = 0.1f;
        cfg.ppo.rollout_steps = 16;
        cfg.ppo.minibatch_size = 512;
        cfg.ppo.epochs = 1;
        cfg.ppo.policy_lr = 1e-4;
        cfg.ppo.critic_lr = 3e-4;
        cfg.ppo.shared_head_lr = 2e-4;
        cfg.ppo.lr_schedule = LRScheduleType::Cosine;
        cfg.ppo.lr_final = 5e-5;
        cfg.ppo.policy.layer_sizes = {64, 64};
        cfg.ppo.policy.activation_type = ModelActivationType::SiLU;
        cfg.ppo.policy.add_layer_norm = true;
        cfg.ppo.policy.residual = true;
        cfg.ppo.critic.layer_sizes = {64, 64};
        cfg.ppo.critic.activation_type = ModelActivationType::SiLU;
        cfg.ppo.critic.add_layer_norm = true;
        cfg.ppo.critic.residual = true;
        cfg.use_cuda_graph = true;
        cfg.total_steps = total_steps;
        cfg.log_interval_updates = 1;
        cfg.save_interval_updates = 1;
        cfg.freeze_policy_updates = freeze_updates;
        cfg.save_path = ckpt_dir;
        cfg.metrics_path = metrics_path;
        return cfg;
    };

    const std::vector<std::string> prior_metric_keys{
        "update",
        "total_steps",
        "env_steps",
        "timestamp",
        "goals_per_min",
        "conceded_per_min",
        "touches_per_min",
        "aerial_touch_pct",
        "avg_shot_speed",
        "demos",
        "supersonic_pct",
        "avg_boost",
        "elo",
        "win_rate_vs_snapshots",
        "approx_kl",
        "clip_fraction",
        "entropy",
        "value_loss",
        "explained_variance",
        "sps_env",
        "sps_train",
        "vram_mb",
        "amp_scale",
        "nan_count",
        "active_config_version",
        "lr_policy",
        "lr_critic",
    };

    // Run 1: 1 update (batch = 64*2*16 = 2048), freeze_policy_updates = 2.
    {
        LearnerConfig cfg = make_cfg(2048, 2);
        Learner learner(cfg);
        auto policy_before = clone_model_params(learner.ppo().models().get("policy"));
        auto critic_before = clone_model_params(learner.ppo().models().get("critic"));
        const TrainSummary summary = learner.run();
        T_CHECK(summary.updates == 1);
        T_CHECK(summary.global_steps == 2048);
        T_CHECK_MSG(summary.nan_count == 0, "run1 nan_count=" << summary.nan_count);
        T_CHECK(learner.policy_frozen_remaining() == 1);
        auto policy_after = clone_model_params(learner.ppo().models().get("policy"));
        auto critic_after = clone_model_params(learner.ppo().models().get("critic"));
        T_CHECK_MSG(
            max_param_diff(policy_before, policy_after) == 0.0f,
            "run1 policy changed during frozen update");
        T_CHECK_MSG(
            max_param_diff(critic_before, critic_after) > 0.0f,
            "run1 critic did not change");

        const std::string state = read_file_text(ckpt_dir / "TRAIN_STATE.json");
        T_CHECK(state.find("\"residual\": true") != std::string::npos);
        T_CHECK(state.find("\"activation\": \"silu\"") != std::string::npos);
        T_CHECK(state.find("\"lr_schedule\": \"cosine\"") != std::string::npos);
        T_CHECK(state.find("\"policy_frozen_remaining\": 1") != std::string::npos);
        T_CHECK(state.find("\"freeze_policy_updates\": 2") != std::string::npos);
        T_CHECK(state.find("\"policy_lr\":") != std::string::npos);
        T_CHECK(state.find("\"critic_lr\":") != std::string::npos);
        T_CHECK(state.find("\"shared_head_lr\":") != std::string::npos);
        T_CHECK(state.find("\"lr_final\":") != std::string::npos);
    }

    // Run 2: resume with freeze_policy_updates=0, but persisted remaining=1 keeps it frozen.
    {
        LearnerConfig cfg = make_cfg(4096, 0);
        cfg.resume_path = ckpt_dir;
        Learner learner(cfg);
        T_CHECK(learner.policy_frozen_remaining() == 1);
        auto policy_before = clone_model_params(learner.ppo().models().get("policy"));
        auto critic_before = clone_model_params(learner.ppo().models().get("critic"));
        const TrainSummary summary = learner.run();
        T_CHECK(summary.updates == 2);
        T_CHECK(summary.global_steps == 4096);
        T_CHECK_MSG(summary.nan_count == 0, "run2 nan_count=" << summary.nan_count);
        T_CHECK(learner.policy_frozen_remaining() == 0);
        auto policy_after = clone_model_params(learner.ppo().models().get("policy"));
        auto critic_after = clone_model_params(learner.ppo().models().get("critic"));
        T_CHECK_MSG(
            max_param_diff(policy_before, policy_after) == 0.0f,
            "run2 policy changed during persisted frozen update");
        T_CHECK_MSG(
            max_param_diff(critic_before, critic_after) > 0.0f,
            "run2 critic did not change");
        const std::string state = read_file_text(ckpt_dir / "TRAIN_STATE.json");
        T_CHECK(state.find("\"policy_frozen_remaining\": 0") != std::string::npos);
    }

    // Run 3: resume after freeze exhausted: policy updates normally.
    {
        LearnerConfig cfg = make_cfg(6144, 0);
        cfg.resume_path = ckpt_dir;
        Learner learner(cfg);
        T_CHECK(learner.policy_frozen_remaining() == 0);
        auto policy_before = clone_model_params(learner.ppo().models().get("policy"));
        const TrainSummary summary = learner.run();
        T_CHECK(summary.updates == 3);
        T_CHECK(summary.global_steps == 6144);
        T_CHECK_MSG(summary.nan_count == 0, "run3 nan_count=" << summary.nan_count);
        auto policy_after = clone_model_params(learner.ppo().models().get("policy"));
        T_CHECK_MSG(
            max_param_diff(policy_before, policy_after) > 0.0f,
            "run3 policy did not update after freeze exhausted");
    }

    // Metrics JSONL checks.
    const std::string metrics_text = read_file_text(metrics_path);
    const auto lines = split_nonempty_lines(metrics_text);
    T_CHECK_MSG(lines.size() == 3, "expected 3 metrics rows, got " << lines.size());
    for (size_t i = 0; i < lines.size(); ++i) {
        for (const auto& key : prior_metric_keys) {
            const std::string needle = "\"" + key + "\":";
            T_CHECK_MSG(
                lines[i].find(needle) != std::string::npos,
                "metrics row " << i << " missing key " << key);
        }
        const double nan_count = parse_json_number_field(lines[i], "nan_count");
        T_CHECK_MSG(nan_count == 0.0, "metrics row " << i << " nan_count=" << nan_count);
    }

    // Row 1: progress = 0 / 2048 = 0 -> base LRs.
    T_CHECK(near_double(
        parse_json_number_field(lines[0], "lr_policy"), 1e-4, 1e-10));
    T_CHECK(near_double(
        parse_json_number_field(lines[0], "lr_critic"), 3e-4, 1e-10));
    // Row 2: progress = 2048 / 4096 = 0.5 with cosine schedule.
    const double p2 = 0.5;
    const double expected_p2 = 1e-4 * lr_schedule_factor(
        LRScheduleType::Cosine, 1e-4, 5e-5, p2);
    const double expected_c2 = 3e-4 * lr_schedule_factor(
        LRScheduleType::Cosine, 3e-4, 5e-5, p2);
    T_CHECK_MSG(
        near_double(parse_json_number_field(lines[1], "lr_policy"), expected_p2, 1e-9),
        "row2 lr_policy=" << parse_json_number_field(lines[1], "lr_policy")
                          << " expected=" << expected_p2);
    T_CHECK_MSG(
        near_double(parse_json_number_field(lines[1], "lr_critic"), expected_c2, 1e-9),
        "row2 lr_critic=" << parse_json_number_field(lines[1], "lr_critic")
                          << " expected=" << expected_c2);
    // Row 3: progress = 4096 / 6144 = 2/3.
    const double expected_p3 = 1e-4 * lr_schedule_factor(
        LRScheduleType::Cosine, 1e-4, 5e-5, 4096.0 / 6144.0);
    const double expected_c3 = 3e-4 * lr_schedule_factor(
        LRScheduleType::Cosine, 3e-4, 5e-5, 4096.0 / 6144.0);
    T_CHECK_MSG(
        near_double(parse_json_number_field(lines[2], "lr_policy"), expected_p3, 1e-9),
        "row3 lr_policy=" << parse_json_number_field(lines[2], "lr_policy")
                          << " expected=" << expected_p3);
    T_CHECK_MSG(
        near_double(parse_json_number_field(lines[2], "lr_critic"), expected_c3, 1e-9),
        "row3 lr_critic=" << parse_json_number_field(lines[2], "lr_critic")
                          << " expected=" << expected_c3);

    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

// =============================================================================
// 7. W4: GuardEvalConfig validation
// =============================================================================
void test_guard_eval_config_validation(const torch::Device& dev) {
    (void)dev;

    GuardEvalConfig good{};
    good.enabled = true;
    good.interval_updates = 1;
    good.episodes = 4;
    good.num_envs = 4;
    good.step_timeout_seconds = 5.0f;

    validate_guard_eval_config(good, 2U);
    validate_guard_eval_config(good, 4U);
    validate_guard_eval_config(good, 6U);
    // Disabled config bypasses validation.
    {
        GuardEvalConfig disabled = good;
        disabled.enabled = false;
        disabled.interval_updates = 0;
        disabled.episodes = 0;
        disabled.num_envs = 0;
        disabled.step_timeout_seconds = -1.0f;
        disabled.freestyle_weight_air_dribble = -5.0f;
        validate_guard_eval_config(disabled, 3U);
    }

    auto expect_throws = [&](GuardEvalConfig cfg, uint32_t cars, const char* label) {
        bool threw = false;
        try {
            validate_guard_eval_config(cfg, cars);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, label);
    };

    expect_throws(good, 1U, "cars_per_env=1 accepted");
    expect_throws(good, 3U, "odd cars_per_env=3 accepted");
    expect_throws(good, 0U, "cars_per_env=0 accepted");
    {
        auto c = good;
        c.interval_updates = 0;
        expect_throws(c, 2U, "interval_updates=0 accepted");
    }
    {
        auto c = good;
        c.episodes = 0;
        expect_throws(c, 2U, "episodes=0 accepted");
    }
    {
        auto c = good;
        c.num_envs = 0;
        expect_throws(c, 2U, "num_envs=0 accepted");
    }
    {
        auto c = good;
        c.step_timeout_seconds = 0.0f;
        expect_throws(c, 2U, "step_timeout_seconds=0 accepted");
    }
    {
        auto c = good;
        c.step_timeout_seconds = std::numeric_limits<float>::quiet_NaN();
        expect_throws(c, 2U, "NaN step_timeout_seconds accepted");
    }
    {
        auto c = good;
        c.step_timeout_seconds = std::numeric_limits<float>::infinity();
        expect_throws(c, 2U, "Inf step_timeout_seconds accepted");
    }
    {
        auto c = good;
        c.freestyle_weight_air_dribble = -0.1f;
        expect_throws(c, 2U, "negative air_dribble weight accepted");
    }
    {
        auto c = good;
        c.freestyle_weight_musty = std::numeric_limits<float>::quiet_NaN();
        expect_throws(c, 2U, "NaN musty weight accepted");
    }
    {
        auto c = good;
        c.freestyle_mechanical_goal_bonus = std::numeric_limits<float>::infinity();
        expect_throws(c, 2U, "Inf mechanical_goal_bonus accepted");
    }
    {
        auto c = good;
        c.anchor = static_cast<GuardEvalConfig::Anchor>(99);
        expect_throws(c, 2U, "invalid anchor enum accepted");
    }

    // Learner constructor validates guard config before constructing env/CUDA work.
    {
        bool threw = false;
        try {
            LearnerConfig cfg{};
            cfg.env_config.num_envs = 2;
            cfg.env_config.cars_per_env = 3;
            cfg.guard_eval = good;
            Learner learner(std::move(cfg));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "Learner accepted odd cars_per_env with guard eval enabled");
    }
    {
        bool threw = false;
        try {
            LearnerConfig cfg{};
            cfg.env_config.num_envs = 2;
            cfg.env_config.cars_per_env = 2;
            cfg.guard_eval = good;
            cfg.guard_eval.interval_updates = 0;
            Learner learner(std::move(cfg));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "Learner accepted guard_eval.interval_updates=0");
    }

    // PolicyVersionManager direct constructor validates guard config too.
    {
        GpuEnvSetConfig base{};
        base.num_envs = 4;
        base.cars_per_env = 3;
        base.default_tick_skip = 8;
        base.seed = 42ULL;
        base.device_id = 0;
        PolicyVersionConfig pv{};
        pv.guard_eval = good;
        bool threw = false;
        try {
            PolicyVersionManager mgr(pv, base, dev);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "PolicyVersionManager accepted odd cars_per_env guard config");
    }
}

// =============================================================================
// 8. W4: Guard eval determinism + anchor save/load (PolicyVersionManager)
// =============================================================================
void test_guard_eval_determinism_and_anchor_persistence(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5_guard_anchor");
    torch::manual_seed(2025);

    GpuEnvSetConfig base{};
    base.num_envs = 8;
    base.cars_per_env = 2;
    base.default_tick_skip = 8;
    base.seed = 4242ULL;
    base.device_id = 0;

    PolicyVersionConfig pv{};
    pv.guard_eval.enabled = true;
    pv.guard_eval.interval_updates = 1;
    pv.guard_eval.episodes = 4;
    pv.guard_eval.num_envs = 4;
    pv.guard_eval.step_timeout_seconds = 3.0f;
    pv.guard_eval.anchor = GuardEvalConfig::Anchor::Initial;

    PolicyVersionManager mgr(pv, base, dev);
    const int64_t obs_dim = static_cast<int64_t>(
        compute_obs_dim(base.cars_per_env, base.obs_config));
    const int64_t num_actions = static_cast<int64_t>(constants::NUM_DISCRETE_ACTIONS);

    ModelConfig scfg{};
    scfg.layer_sizes = {16};
    scfg.activation_type = ModelActivationType::Tanh;
    scfg.add_output_layer = false;
    scfg.num_outputs = -1;
    scfg.num_inputs = obs_dim;
    ModelConfig pcfg{};
    pcfg.layer_sizes = {16, 16};
    pcfg.activation_type = ModelActivationType::Tanh;
    pcfg.add_output_layer = true;
    // Policy consumes shared_head features (width 16), not raw observations.
    pcfg.num_inputs = 16;
    pcfg.num_outputs = num_actions;

    ModelSet models;
    models.add(std::make_unique<Model>("shared_head", scfg, dev));
    models.add(std::make_unique<Model>("policy", pcfg, dev));

    T_CHECK(!mgr.has_guard_anchor());
    mgr.init_or_update_guard_anchor(models);
    T_CHECK(mgr.has_guard_anchor());
    T_CHECK(mgr.guard_anchor_models() != nullptr);
    T_CHECK(mgr.guard_anchor_models()->get("policy") != nullptr);
    T_CHECK(mgr.guard_anchor_models()->get("shared_head") != nullptr);

    GuardEvalResult r1 = mgr.run_guard_eval(models);
    GuardEvalResult r2 = mgr.run_guard_eval(models);
    T_CHECK(r1.ran && r2.ran);
    T_CHECK(r1.episodes == 4U && r2.episodes == 4U);
    T_CHECK(r1.wins + r1.losses + r1.draws == r1.episodes);
    T_CHECK(r1.wins == r2.wins && r1.losses == r2.losses && r1.draws == r2.draws);
    T_CHECK(std::isfinite(r1.win_rate) && r1.win_rate >= 0.0f && r1.win_rate <= 1.0f);
    T_CHECK(r1.win_rate == r2.win_rate);
    T_CHECK(std::isfinite(r1.air_dribble_per_min) && r1.air_dribble_per_min >= 0.0);
    T_CHECK(std::isfinite(r1.flip_reset_per_min) && r1.flip_reset_per_min >= 0.0);
    T_CHECK(std::isfinite(r1.double_tap_per_min) && r1.double_tap_per_min >= 0.0);
    T_CHECK(std::isfinite(r1.musty_per_min) && r1.musty_per_min >= 0.0);
    T_CHECK(std::isfinite(r1.mechanical_goal_pct) &&
            r1.mechanical_goal_pct >= 0.0 && r1.mechanical_goal_pct <= 100.0);
    T_CHECK(std::isfinite(r1.freestyle_score) && r1.freestyle_score >= 0.0);
    T_CHECK(r1.air_dribble_per_min == r2.air_dribble_per_min);
    T_CHECK(r1.flip_reset_per_min == r2.flip_reset_per_min);
    T_CHECK(r1.double_tap_per_min == r2.double_tap_per_min);
    T_CHECK(r1.musty_per_min == r2.musty_per_min);
    T_CHECK(r1.mechanical_goal_pct == r2.mechanical_goal_pct);
    T_CHECK(r1.freestyle_score == r2.freestyle_score);
    T_CHECK(r1.counters.total_agent_steps > 0U);
    T_CHECK(r1.counters.total_agent_steps == r2.counters.total_agent_steps);
    T_CHECK(r1.counters.air_dribble_events == r2.counters.air_dribble_events);
    T_CHECK(r1.counters.flip_reset_events == r2.counters.flip_reset_events);
    T_CHECK(r1.counters.double_tap_events == r2.counters.double_tap_events);
    T_CHECK(r1.counters.double_tap_goals == r2.counters.double_tap_goals);
    T_CHECK(r1.counters.musty_flick_events == r2.counters.musty_flick_events);
    T_CHECK(r1.counters.mechanical_goals == r2.counters.mechanical_goals);
    T_CHECK(r1.counters.total_goals == r2.counters.total_goals);

    // Missing anchor on a fresh manager initializes from current models and matches.
    {
        PolicyVersionManager mgr_auto(pv, base, dev);
        T_CHECK(!mgr_auto.has_guard_anchor());
        GuardEvalResult r_auto = mgr_auto.run_guard_eval(models);
        T_CHECK(r_auto.ran);
        T_CHECK(mgr_auto.has_guard_anchor());
        T_CHECK(r_auto.episodes == r1.episodes);
        T_CHECK(r_auto.wins == r1.wins && r_auto.losses == r1.losses && r_auto.draws == r1.draws);
        T_CHECK(r_auto.win_rate == r1.win_rate);
        T_CHECK(r_auto.freestyle_score == r1.freestyle_score);
    }

    // Anchor saved to folder/guard_anchor (POLICY.pt + SHARED_HEAD.pt) and restored.
    mgr.save_guard_anchor(tmp.path());
    T_CHECK(std::filesystem::exists(tmp.path() / "guard_anchor" / "POLICY.pt"));
    T_CHECK(std::filesystem::exists(tmp.path() / "guard_anchor" / "SHARED_HEAD.pt"));

    auto policy_anchor_params =
        clone_model_params(mgr.guard_anchor_models()->get("policy"));
    auto shared_anchor_params =
        clone_model_params(mgr.guard_anchor_models()->get("shared_head"));

    // Mutate the current source models so anchor restoration is distinguishable.
    {
        torch::NoGradGuard no_grad;
        for (const auto& p : models.get("policy")->parameters(/*recurse=*/true)) {
            p.add_(0.5f);
        }
        for (const auto& p : models.get("shared_head")->parameters(/*recurse=*/true)) {
            p.add_(0.25f);
        }
    }

    PolicyVersionManager mgr_loaded(pv, base, dev);
    T_CHECK(!mgr_loaded.has_guard_anchor());
    T_CHECK(mgr_loaded.load_guard_anchor(tmp.path(), models));
    T_CHECK(mgr_loaded.has_guard_anchor());
    T_CHECK(mgr_loaded.guard_anchor_models() != nullptr);
    auto loaded_policy_params =
        clone_model_params(mgr_loaded.guard_anchor_models()->get("policy"));
    auto loaded_shared_params =
        clone_model_params(mgr_loaded.guard_anchor_models()->get("shared_head"));
    T_CHECK_MSG(
        max_param_diff(policy_anchor_params, loaded_policy_params) == 0.0f,
        "restored guard anchor policy differs");
    T_CHECK_MSG(
        max_param_diff(shared_anchor_params, loaded_shared_params) == 0.0f,
        "restored guard anchor shared_head differs");

    // Missing anchor directory returns false without clobbering the existing anchor.
    T_CHECK(!mgr_loaded.load_guard_anchor(tmp.path() / "does_not_exist", models));
    T_CHECK(mgr_loaded.has_guard_anchor());

    // Disabled config yields ran=false and does not initialize guard resources.
    {
        PolicyVersionConfig pv_off = pv;
        pv_off.guard_eval.enabled = false;
        PolicyVersionManager mgr_off(pv_off, base, dev);
        GuardEvalResult r_off = mgr_off.run_guard_eval(models);
        T_CHECK(!r_off.ran);
        T_CHECK(!mgr_off.has_guard_anchor());
    }

    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

// =============================================================================
// 9. W4: Learner guard eval metrics + checkpoint/resume + disabled parity
// =============================================================================
void test_learner_guard_eval_end_to_end(const torch::Device& dev) {
    (void)dev;
    TempDirGuard tmp("gigalearn_p5_guard_learner");
    const auto ckpt_dir = tmp.path() / "ckpt";
    const auto metrics_path = tmp.path() / "metrics.jsonl";

    auto make_cfg = [&](int64_t total_steps, bool enable_guard) {
        LearnerConfig cfg{};
        cfg.mode = "1v1";
        cfg.env_config.num_envs = 32;
        cfg.env_config.cars_per_env = 2;
        cfg.env_config.default_tick_skip = 8;
        cfg.env_config.seed = 4242ULL;
        cfg.env_config.terminal_config.use_goal_score = true;
        cfg.env_config.terminal_config.use_timeout = true;
        cfg.env_config.terminal_config.timeout_seconds = 300.0f;
        cfg.env_config.reward_config.goal.weight = 10.0f;
        cfg.env_config.reward_config.touch.weight = 1.0f;
        cfg.env_config.reward_config.velocity_ball_to_goal.weight = 0.5f;
        cfg.env_config.reward_config.velocity_player_to_ball.weight = 0.1f;
        cfg.ppo.rollout_steps = 16;
        cfg.ppo.minibatch_size = 512;
        cfg.ppo.epochs = 1;
        cfg.ppo.policy_lr = 1e-4;
        cfg.ppo.critic_lr = 3e-4;
        cfg.ppo.shared_head_lr = 2e-4;
        cfg.ppo.policy.layer_sizes = {32, 32};
        cfg.ppo.policy.activation_type = ModelActivationType::Tanh;
        cfg.ppo.critic.layer_sizes = {32, 32};
        cfg.ppo.critic.activation_type = ModelActivationType::Tanh;
        cfg.total_steps = total_steps;
        cfg.log_interval_updates = 1;
        cfg.save_interval_updates = 1;
        cfg.use_cuda_graph = true;
        cfg.save_path = enable_guard ? ckpt_dir : std::filesystem::path{};
        cfg.metrics_path = enable_guard ? metrics_path : (tmp.path() / "metrics_off.jsonl");
        if (enable_guard) {
            cfg.guard_eval.enabled = true;
            cfg.guard_eval.interval_updates = 1;
            cfg.guard_eval.episodes = 4;
            cfg.guard_eval.num_envs = 4;
            cfg.guard_eval.step_timeout_seconds = 5.0f;
            cfg.guard_eval.anchor = GuardEvalConfig::Anchor::Initial;
        }
        return cfg;
    };

    const std::vector<std::string> guard_keys{
        "guard_winrate",
        "guard_air_dribble_per_min",
        "guard_flip_reset_per_min",
        "guard_double_tap_per_min",
        "guard_musty_per_min",
        "guard_mechanical_goal_pct",
        "guard_freestyle_score",
        "guard_episodes",
    };

    std::vector<torch::Tensor> initial_policy_params;
    {
        Learner learner(make_cfg(2048, true));
        T_CHECK(learner.policy_version_manager() != nullptr);
        T_CHECK(learner.policy_version_manager()->has_guard_anchor());
        initial_policy_params = clone_model_params(learner.ppo().models().get("policy"));

        const TrainSummary summary = learner.run();
        T_CHECK(summary.updates == 2);
        T_CHECK(summary.global_steps == 2048);
        T_CHECK_MSG(summary.nan_count == 0, "guard run nan_count=" << summary.nan_count);
        T_CHECK(summary.has_guard);
        T_CHECK(summary.guard_eval_ran);
        T_CHECK(summary.guard_episodes == 4U);
        T_CHECK(std::isfinite(summary.guard_winrate));
        T_CHECK(summary.guard_winrate >= 0.0f && summary.guard_winrate <= 1.0f);
        T_CHECK(std::isfinite(summary.guard_freestyle_score));
        T_CHECK(learner.guard_updates_since_eval() == 0);
        T_CHECK(learner.guard_last_eval_update() == 2);

        // Anchor stays at the Initial snapshot while policy weights trained.
        T_CHECK(learner.policy_version_manager()->has_guard_anchor());
        auto anchor_params = clone_model_params(
            learner.policy_version_manager()->guard_anchor_models()->get("policy"));
        T_CHECK_MSG(
            max_param_diff(initial_policy_params, anchor_params) == 0.0f,
            "Initial guard anchor drifted from initial policy");
        auto current_params = clone_model_params(learner.ppo().models().get("policy"));
        T_CHECK_MSG(
            max_param_diff(initial_policy_params, current_params) > 0.0f,
            "policy did not train during guard run");

        const std::string state = read_file_text(ckpt_dir / "TRAIN_STATE.json");
        T_CHECK(state.find("\"guard_updates_since_eval\": 0") != std::string::npos);
        T_CHECK(state.find("\"guard_last_eval_update\": 2") != std::string::npos);
        T_CHECK(std::filesystem::exists(ckpt_dir / "guard_anchor" / "POLICY.pt"));
    }

    const std::string metrics_text = read_file_text(metrics_path);
    const auto lines = split_nonempty_lines(metrics_text);
    T_CHECK_MSG(lines.size() == 2, "expected 2 guard metrics rows, got " << lines.size());
    for (size_t i = 0; i < lines.size(); ++i) {
        for (const auto& key : guard_keys) {
            const std::string needle = "\"" + key + "\":";
            T_CHECK_MSG(
                lines[i].find(needle) != std::string::npos,
                "guard metrics row " << i << " missing key " << key);
        }
        for (const auto& key : std::vector<std::string>{
                 "update", "elo", "lr_policy", "lr_critic",
                 "air_dribble_events", "spin_without_touch_pct"}) {
            const std::string needle = "\"" + key + "\":";
            T_CHECK_MSG(
                lines[i].find(needle) != std::string::npos,
                "guard metrics row " << i << " missing existing key " << key);
        }
        T_CHECK(std::isfinite(parse_json_number_field(lines[i], "nan_count")));
        T_CHECK(parse_json_number_field(lines[i], "nan_count") == 0.0);
        for (const auto& key : guard_keys) {
            const double val = parse_json_number_field(lines[i], key);
            T_CHECK_MSG(
                std::isfinite(val),
                "guard metrics row " << i << " key " << key << " not finite");
        }
        T_CHECK(parse_json_number_field(lines[i], "guard_episodes") == 4.0);
        const double wr = parse_json_number_field(lines[i], "guard_winrate");
        T_CHECK(wr >= 0.0 && wr <= 1.0);
        T_CHECK(parse_json_number_field(lines[i], "guard_freestyle_score") >= 0.0);
    }

    // Resume: guard anchor restored from checkpoint (Initial snapshot), then training
    // continues with guard evals appended to metrics.
    {
        LearnerConfig cfg2 = make_cfg(4096, true);
        cfg2.resume_path = ckpt_dir;
        Learner learner2(cfg2);
        T_CHECK(learner2.policy_version_manager() != nullptr);
        T_CHECK(learner2.policy_version_manager()->has_guard_anchor());
        auto restored_anchor = clone_model_params(
            learner2.policy_version_manager()->guard_anchor_models()->get("policy"));
        T_CHECK_MSG(
            max_param_diff(initial_policy_params, restored_anchor) == 0.0f,
            "resumed Initial guard anchor does not match original initial snapshot");
        T_CHECK(learner2.guard_updates_since_eval() == 0);
        T_CHECK(learner2.guard_last_eval_update() == 2);

        const TrainSummary summary2 = learner2.run();
        T_CHECK(summary2.updates == 4);
        T_CHECK(summary2.global_steps == 4096);
        T_CHECK_MSG(summary2.nan_count == 0, "resumed guard run nan_count=" << summary2.nan_count);
        T_CHECK(summary2.guard_eval_ran);
        T_CHECK(learner2.guard_updates_since_eval() == 0);
        T_CHECK(learner2.guard_last_eval_update() == 4);
        const auto all_lines = split_nonempty_lines(read_file_text(metrics_path));
        T_CHECK(all_lines.size() == 4);
        T_CHECK(all_lines[3].find("\"guard_freestyle_score\":") != std::string::npos);
    }

    // Legacy TRAIN_STATE without guard fields (and missing guard_anchor dir) loads with
    // defaults (counter 0, last eval 0) and initializes the anchor from loaded policy.
    {
        const auto old_ckpt = tmp.path() / "old_ckpt";
        std::filesystem::copy(
            ckpt_dir,
            old_ckpt,
            std::filesystem::copy_options::recursive |
                std::filesystem::copy_options::overwrite_existing);
        std::filesystem::remove_all(old_ckpt / "guard_anchor");
        std::string old_state;
        std::vector<std::string> old_lines;
        for (const auto& line : split_nonempty_lines(read_file_text(old_ckpt / "TRAIN_STATE.json"))) {
            if (line.find("\"guard_") != std::string::npos) {
                continue;
            }
            old_lines.push_back(line);
        }
        // Removing trailing fields may leave a trailing comma before the closing brace.
        for (size_t i = old_lines.size(); i > 0; --i) {
            const std::string& l = old_lines[i - 1];
            const size_t first_nonspace = l.find_first_not_of(" \t");
            const bool is_brace = first_nonspace != std::string::npos &&
                l[first_nonspace] == '}';
            if (is_brace) {
                continue;
            }
            if (!l.empty() && l.back() == ',') {
                old_lines[i - 1].pop_back();
            }
            break;
        }
        for (const auto& line : old_lines) {
            old_state += line;
            old_state += "\n";
        }
        T_CHECK(old_state.find("\"guard_") == std::string::npos);
        {
            std::ofstream ofs(old_ckpt / "TRAIN_STATE.json", std::ios::binary | std::ios::trunc);
            ofs << old_state;
        }

        LearnerConfig cfg3 = make_cfg(8192, true);
        cfg3.resume_path = old_ckpt;
        Learner learner3(cfg3);
        T_CHECK(learner3.policy_version_manager() != nullptr);
        T_CHECK(learner3.policy_version_manager()->has_guard_anchor());
        T_CHECK(learner3.guard_updates_since_eval() == 0);
        T_CHECK(learner3.guard_last_eval_update() == 0);
    }

    // Guard disabled: no manager, no guard_* metrics keys, existing schema unchanged.
    {
        Learner learner_off(make_cfg(1024, false));
        T_CHECK(learner_off.policy_version_manager() == nullptr);
        const TrainSummary summary_off = learner_off.run();
        T_CHECK(summary_off.updates == 1);
        T_CHECK(summary_off.nan_count == 0);
        T_CHECK(!summary_off.has_guard);
        T_CHECK(!summary_off.guard_eval_ran);
        const auto off_lines = split_nonempty_lines(
            read_file_text(tmp.path() / "metrics_off.jsonl"));
        T_CHECK(off_lines.size() == 1);
        T_CHECK(off_lines[0].find("\"guard_") == std::string::npos);
        T_CHECK(off_lines[0].find("\"lr_policy\":") != std::string::npos);
        T_CHECK(off_lines[0].find("\"spin_without_touch_pct\":") != std::string::npos);
    }

    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

}  // namespace

int main() {
    try {
        int count = 0;
        GIGALEARN_CUDA_CHECK(cudaGetDeviceCount(&count));
        T_CHECK(count >= 1);
        if (count < 1) {
            std::cerr << "No CUDA device available\n";
            return 2;
        }
        GIGALEARN_CUDA_CHECK(cudaSetDevice(0));
        const torch::Device dev(torch::kCUDA, 0);

        std::cout << "[phase5_torch] activations SiLU/GELU...\n";
        test_activations_silu_gelu(dev);
        std::cout << "[phase5_torch] variable dims + separate critic...\n";
        test_variable_dims_and_modelset(dev);
        std::cout << "[phase5_torch] residual + checkpoint round-trip...\n";
        test_residual_and_checkpoint_roundtrip(dev);
        std::cout << "[phase5_torch] LR schedule helpers + validation...\n";
        test_lr_schedule_helpers_and_validation(dev);
        std::cout << "[phase5_torch] policy freeze (PPOLearner)...\n";
        test_policy_freeze_ppo_learner(dev);
        std::cout << "[phase5_torch] Learner end-to-end (residual/SiLU/cosine/freeze/resume)...\n";
        test_learner_phase5_end_to_end(dev);
        std::cout << "[phase5_torch] guard eval config validation...\n";
        test_guard_eval_config_validation(dev);
        std::cout << "[phase5_torch] guard eval determinism + anchor persistence...\n";
        test_guard_eval_determinism_and_anchor_persistence(dev);
        std::cout << "[phase5_torch] Learner guard eval end-to-end...\n";
        test_learner_guard_eval_end_to_end(dev);
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 2;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "phase5 torch tests passed\n";
    return 0;
}
