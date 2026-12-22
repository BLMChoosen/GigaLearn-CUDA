#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/experience_buffer.hpp"
#include "gigalearn_cuda/gae.hpp"
#include "gigalearn_cuda/learner.hpp"
#include "gigalearn_cuda/models.hpp"
#include "gigalearn_cuda/policy_version_manager.hpp"
#include "gigalearn_cuda/ppo_learner.hpp"
#include "gigalearn_cuda/torch_env_view.hpp"
#include "gigalearn_cuda/welford_stat.hpp"

#include <ATen/autocast_mode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace gigalearn_cuda;

[[noreturn]] void fail_with(const std::string& msg, const char* file, int line) {
    std::ostringstream oss;
    oss << file << ":" << line << ": " << msg;
    throw std::runtime_error(oss.str());
}

#define TORCH_TEST_CHECK(cond)                                                 \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fail_with(std::string("Check failed: ") + #cond, __FILE__, __LINE__); \
        }                                                                      \
    } while (false)

#define TORCH_TEST_CHECK_MSG(cond, msg_expr)                                   \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::ostringstream _oss;                                           \
            _oss << msg_expr;                                                  \
            fail_with(_oss.str(), __FILE__, __LINE__);                         \
        }                                                                      \
    } while (false)

#define TORCH_TEST_CHECK_NEAR(actual, expected, tol)                           \
    do {                                                                       \
        const double _a = static_cast<double>(actual);                         \
        const double _e = static_cast<double>(expected);                       \
        const double _t = static_cast<double>(tol);                            \
        if (!std::isfinite(_a) || std::fabs(_a - _e) > _t) {                   \
            std::ostringstream _oss;                                           \
            _oss << "Check near failed: " << #actual << "=" << _a              \
                 << " vs expected " << #expected << "=" << _e                  \
                 << " (diff=" << std::fabs(_a - _e) << ", tol=" << _t << ")";  \
            fail_with(_oss.str(), __FILE__, __LINE__);                         \
        }                                                                      \
    } while (false)

class TempDirGuard {
public:
    explicit TempDirGuard(const std::string& prefix) {
        const auto stamp = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        path_ = std::filesystem::temp_directory_path() / (prefix + "_" + std::to_string(stamp));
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

void assert_all_finite(const torch::Tensor& t, const char* label) {
    const torch::Tensor cpu_t = t.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    const float* ptr = cpu_t.data_ptr<float>();
    const int64_t n = cpu_t.numel();
    for (int64_t i = 0; i < n; ++i) {
        TORCH_TEST_CHECK_MSG(
            std::isfinite(ptr[i]),
            label << " has non-finite value at index " << i << ": " << ptr[i]);
    }
}

float max_abs_diff(const torch::Tensor& a, const torch::Tensor& b) {
    TORCH_TEST_CHECK(a.sizes() == b.sizes());
    const torch::Tensor diff = (a.detach().to(torch::kCPU).to(torch::kFloat32) -
                                b.detach().to(torch::kCPU).to(torch::kFloat32))
                                   .abs();
    return diff.max().item<float>();
}

uint32_t splitmix_u32(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>((z ^ (z >> 31)) & 0xFFFFFFFFULL);
}

float uniform_f32(uint64_t& state, float lo, float hi) {
    const double u = static_cast<double>(splitmix_u32(state)) / 4294967296.0;
    return static_cast<float>(lo + u * (hi - lo));
}

// =============================================================================
// Test 1: CUDA Stream & Zero-Copy torch::from_blob Identity
// =============================================================================
void test_stream_and_zero_copy_from_blob() {
    TORCH_TEST_CHECK(torch::cuda::is_available());

    GpuEnvSetConfig cfg{};
    cfg.num_envs = 4;
    cfg.cars_per_env = 2;
    cfg.default_tick_skip = 8;
    cfg.seed = 101ULL;

    auto env = std::make_unique<GpuEnvSet>(cfg);
    {
        TorchEnvView view(*env);
        c10::cuda::CUDAStreamGuard stream_guard(view.cuda_stream());

        TORCH_TEST_CHECK(view.cuda_stream().stream() == env->stream());
        TORCH_TEST_CHECK(
            view.device() == torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(env->device_index())));

        // Step once with deterministic actions on the exact same stream.
        torch::Tensor d_actions = torch::zeros(
            {static_cast<int64_t>(env->total_cars())},
            torch::TensorOptions().dtype(torch::kInt32).device(view.device()));
        env->step(d_actions.data_ptr<int32_t>(), cfg.default_tick_skip);

        const int64_t N = static_cast<int64_t>(env->num_envs());
        const int64_t C = static_cast<int64_t>(env->cars_per_env());
        const int64_t B = static_cast<int64_t>(env->total_cars());
        const int64_t obs_dim = static_cast<int64_t>(env->obs_dim());
        const int64_t num_actions = static_cast<int64_t>(env->num_actions());

        const torch::Tensor t_obs = view.obs();
        const torch::Tensor t_obs_3d = view.obs_3d();
        const torch::Tensor t_masks = view.action_masks();
        const torch::Tensor t_parsed = view.parsed_actions();
        const torch::Tensor t_rewards = view.rewards();
        const torch::Tensor t_rewards_2d = view.rewards_2d();
        const torch::Tensor t_term = view.terminated();
        const torch::Tensor t_trunc = view.truncated();
        const torch::Tensor t_reset = view.reset_mask();
        const torch::Tensor t_touches = view.delta_touches_i32();
        const torch::Tensor t_is_goal = view.is_goal();

        TORCH_TEST_CHECK(t_obs.data_ptr<float>() == env->obs());
        TORCH_TEST_CHECK(t_obs_3d.data_ptr<float>() == env->obs());
        TORCH_TEST_CHECK(t_masks.data_ptr<uint8_t>() == env->action_masks());
        TORCH_TEST_CHECK(t_parsed.data_ptr<float>() == env->parsed_actions());
        TORCH_TEST_CHECK(t_rewards.data_ptr<float>() == env->rewards());
        TORCH_TEST_CHECK(t_rewards_2d.data_ptr<float>() == env->rewards());
        TORCH_TEST_CHECK(t_term.data_ptr<uint8_t>() == env->terminated());
        TORCH_TEST_CHECK(t_trunc.data_ptr<uint8_t>() == env->truncated());
        TORCH_TEST_CHECK(t_reset.data_ptr<uint8_t>() == env->reset_mask());
        TORCH_TEST_CHECK(
            static_cast<const void*>(t_touches.data_ptr<int32_t>()) ==
            static_cast<const void*>(env->delta_touches()));
        TORCH_TEST_CHECK(t_is_goal.data_ptr<uint8_t>() == env->is_goal());

        TORCH_TEST_CHECK(t_obs.sizes() == (torch::IntArrayRef{B, obs_dim}));
        TORCH_TEST_CHECK(t_obs_3d.sizes() == (torch::IntArrayRef{N, C, obs_dim}));
        TORCH_TEST_CHECK(t_masks.sizes() == (torch::IntArrayRef{B, num_actions}));
        TORCH_TEST_CHECK(t_parsed.sizes() == (torch::IntArrayRef{B, 8}));
        TORCH_TEST_CHECK(t_rewards.sizes() == (torch::IntArrayRef{B}));
        TORCH_TEST_CHECK(t_rewards_2d.sizes() == (torch::IntArrayRef{N, C}));
        TORCH_TEST_CHECK(t_term.sizes() == (torch::IntArrayRef{N}));
        TORCH_TEST_CHECK(t_trunc.sizes() == (torch::IntArrayRef{N}));
        TORCH_TEST_CHECK(t_reset.sizes() == (torch::IntArrayRef{N}));
        TORCH_TEST_CHECK(t_touches.sizes() == (torch::IntArrayRef{B}));
        TORCH_TEST_CHECK(t_is_goal.sizes() == (torch::IntArrayRef{N}));

        TORCH_TEST_CHECK(t_obs.scalar_type() == torch::kFloat32);
        TORCH_TEST_CHECK(t_masks.scalar_type() == torch::kUInt8);
        TORCH_TEST_CHECK(t_touches.scalar_type() == torch::kInt32);
        TORCH_TEST_CHECK(t_is_goal.scalar_type() == torch::kUInt8);

        assert_all_finite(t_obs, "TorchEnvView::obs");
        assert_all_finite(t_rewards, "TorchEnvView::rewards");

        env->reset_masked(nullptr);
    }

    // ADR-003 teardown: TorchEnvView and all Tensors are out of scope before stream drain & destroy.
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env->stream()));
    c10::cuda::CUDACachingAllocator::emptyCache();
    env.reset();
    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

// =============================================================================
// Test 2: CUDA GAE Kernel vs Exact CPU Reference Parity
// =============================================================================
void cpu_gae_reference(
    const std::vector<float>& rewards,
    const std::vector<float>& values,
    const std::vector<uint8_t>& terminated,
    const std::vector<uint8_t>& truncated,
    const std::vector<float>& bootstrap_values,
    const std::vector<float>& trunc_values,
    int64_t T,
    int64_t B,
    float gamma,
    float gae_lambda,
    float return_std,
    float reward_clip_range,
    bool apply_reward_clip,
    std::vector<float>& out_adv,
    std::vector<float>& out_ret,
    std::vector<float>& out_raw_ret)
{
    const size_t total = static_cast<size_t>(T * B);
    out_adv.assign(total, 0.0f);
    out_ret.assign(total, 0.0f);
    out_raw_ret.assign(total, 0.0f);

    const float inv_return_std = (return_std > 0.0f) ? (1.0f / return_std) : 1.0f;

    for (int64_t b = 0; b < B; ++b) {
        float last_gae = 0.0f;
        float prev_ret = 0.0f;

        for (int64_t t = T - 1; t >= 0; --t) {
            const size_t idx = static_cast<size_t>(t * B + b);
            const bool is_term = (terminated[idx] != 0);
            const bool is_trunc = (!is_term) && (truncated[idx] != 0);
            const float not_term = is_term ? 0.0f : 1.0f;
            const float not_done = (is_term || is_trunc) ? 0.0f : 1.0f;

            float cur_rew = rewards[idx] * inv_return_std;
            if (apply_reward_clip && reward_clip_range > 0.0f) {
                cur_rew = std::min(std::max(cur_rew, -reward_clip_range), reward_clip_range);
            }

            float next_val = 0.0f;
            if (is_trunc) {
                next_val = trunc_values[idx];
            } else {
                next_val = (t + 1 < T)
                    ? values[static_cast<size_t>((t + 1) * B + b)]
                    : bootstrap_values[static_cast<size_t>(b)];
            }

            const float delta = cur_rew + gamma * next_val * not_term - values[idx];
            last_gae = delta + gamma * gae_lambda * not_done * last_gae;

            out_adv[idx] = last_gae;
            out_ret[idx] = last_gae + values[idx];

            prev_ret = rewards[idx] + gamma * not_done * prev_ret;
            out_raw_ret[idx] = prev_ret;
        }
    }
}

void test_gae_cuda_vs_cpu_parity() {
    TORCH_TEST_CHECK(torch::cuda::is_available());

    constexpr int64_t T = 32;
    constexpr int64_t B = 16;
    const size_t total = static_cast<size_t>(T * B);

    uint64_t rng = 0x123456789ABCDEF0ULL;
    std::vector<float> h_rewards(total);
    std::vector<float> h_values(total);
    std::vector<float> h_trunc_values(total);
    std::vector<uint8_t> h_term(total, 0);
    std::vector<uint8_t> h_trunc(total, 0);
    std::vector<float> h_bootstrap(static_cast<size_t>(B));

    for (size_t i = 0; i < total; ++i) {
        h_rewards[i] = uniform_f32(rng, -5.0f, 5.0f);
        h_values[i] = uniform_f32(rng, -3.0f, 3.0f);
        h_trunc_values[i] = uniform_f32(rng, -4.0f, 4.0f);

        const uint32_t r = splitmix_u32(rng) % 16U;
        if (r == 0U) {
            h_term[i] = 1; // NORMAL
        } else if (r == 1U) {
            h_trunc[i] = 1; // TRUNCATED
        } else if (r == 2U) {
            // Simultaneous flags: NORMAL must take precedence over TRUNCATED.
            h_term[i] = 1;
            h_trunc[i] = 1;
        }
    }
    for (int64_t b = 0; b < B; ++b) {
        h_bootstrap[static_cast<size_t>(b)] = uniform_f32(rng, -2.5f, 2.5f);
    }

    // Explicitly exercise t == T - 1 boundaries for NORMAL, TRUNCATED, and NOT_TERMINAL.
    h_term[static_cast<size_t>((T - 1) * B + 0)] = 0;
    h_trunc[static_cast<size_t>((T - 1) * B + 0)] = 0; // NOT_TERMINAL -> bootstrap_values[0]
    h_term[static_cast<size_t>((T - 1) * B + 1)] = 1;
    h_trunc[static_cast<size_t>((T - 1) * B + 1)] = 0; // NORMAL -> next_val * 0
    h_term[static_cast<size_t>((T - 1) * B + 2)] = 0;
    h_trunc[static_cast<size_t>((T - 1) * B + 2)] = 1; // TRUNCATED -> trunc_values[T-1, 2]
    h_term[static_cast<size_t>((T - 1) * B + 3)] = 1;
    h_trunc[static_cast<size_t>((T - 1) * B + 3)] = 1; // NORMAL overrides TRUNCATED

    struct GaeCase {
        float gamma;
        float lambda;
        float return_std;
        float reward_clip_range;
        bool apply_reward_clip;
    };
    const std::vector<GaeCase> cases{
        {0.99f, 0.95f, 2.5f, 1.25f, true},
        {0.99f, 0.95f, 1.0f, 0.75f, true},  // clipping active even with return_std == 1.0f
        {0.98f, 0.90f, 1.5f, 0.50f, false}, // apply_reward_clip == false disables clipping
    };

    const torch::Device cuda_dev(torch::kCUDA, 0);
    cudaStream_t raw_stream = nullptr;
    GIGALEARN_CUDA_CHECK(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking));

    {
        c10::cuda::CUDAStream torch_stream =
            c10::cuda::getStreamFromExternal(raw_stream, 0);
        c10::cuda::CUDAStreamGuard guard(torch_stream);

        const torch::Tensor d_rewards =
            torch::from_blob(h_rewards.data(), {T, B}, torch::kFloat32).to(cuda_dev);
        const torch::Tensor d_values =
            torch::from_blob(h_values.data(), {T, B}, torch::kFloat32).to(cuda_dev);
        const torch::Tensor d_term =
            torch::from_blob(h_term.data(), {T, B}, torch::kUInt8).to(cuda_dev);
        const torch::Tensor d_trunc =
            torch::from_blob(h_trunc.data(), {T, B}, torch::kUInt8).to(cuda_dev);
        const torch::Tensor d_bootstrap =
            torch::from_blob(h_bootstrap.data(), {B}, torch::kFloat32).to(cuda_dev);
        const torch::Tensor d_trunc_vals =
            torch::from_blob(h_trunc_values.data(), {T, B}, torch::kFloat32).to(cuda_dev);

        torch::Tensor d_adv = torch::empty({T, B}, d_rewards.options());
        torch::Tensor d_ret = torch::empty({T, B}, d_rewards.options());
        torch::Tensor d_raw_ret = torch::empty({T, B}, d_rewards.options());

        std::vector<float> cpu_adv;
        std::vector<float> cpu_ret;
        std::vector<float> cpu_raw_ret;

        for (const auto& c : cases) {
            GAE::compute_cuda(
                d_rewards,
                d_values,
                d_term,
                d_trunc,
                d_bootstrap,
                d_trunc_vals,
                d_adv,
                d_ret,
                &d_raw_ret,
                c.gamma,
                c.lambda,
                c.return_std,
                c.reward_clip_range,
                c.apply_reward_clip,
                raw_stream);
            GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(raw_stream));

            cpu_gae_reference(
                h_rewards,
                h_values,
                h_term,
                h_trunc,
                h_bootstrap,
                h_trunc_values,
                T,
                B,
                c.gamma,
                c.lambda,
                c.return_std,
                c.reward_clip_range,
                c.apply_reward_clip,
                cpu_adv,
                cpu_ret,
                cpu_raw_ret);

            const torch::Tensor ref_adv =
                torch::from_blob(cpu_adv.data(), {T, B}, torch::kFloat32).clone();
            const torch::Tensor ref_ret =
                torch::from_blob(cpu_ret.data(), {T, B}, torch::kFloat32).clone();
            const torch::Tensor ref_raw_ret =
                torch::from_blob(cpu_raw_ret.data(), {T, B}, torch::kFloat32).clone();

            TORCH_TEST_CHECK(max_abs_diff(d_adv, ref_adv) < 1e-5f);
            TORCH_TEST_CHECK(max_abs_diff(d_ret, ref_ret) < 1e-5f);
            TORCH_TEST_CHECK(max_abs_diff(d_raw_ret, ref_raw_ret) < 1e-5f);
        }
    }

    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(raw_stream));
    c10::cuda::CUDACachingAllocator::emptyCache();
    GIGALEARN_CUDA_CHECK(cudaStreamDestroy(raw_stream));
}

// =============================================================================
// Test 3: action_masks Zeroing Invalid Actions
// =============================================================================
void test_action_masks_zero_invalid_actions() {
    TORCH_TEST_CHECK(torch::cuda::is_available());

    const torch::Device cuda_dev(torch::kCUDA, 0);
    constexpr int64_t kBatch = 4096;
    constexpr int64_t kObsDim = 16;
    constexpr int64_t kNumActions = 90;

    PPOLearnerConfig cfg{};
    cfg.rollout_steps = 16;
    cfg.minibatch_size = 512;
    cfg.epochs = 1;
    cfg.policy.layer_sizes = {32};
    cfg.policy.add_layer_norm = false;
    cfg.critic.layer_sizes = {32};
    cfg.critic.add_layer_norm = false;

    PPOLearner ppo(kObsDim, kNumActions, cfg, cuda_dev);

    // Force policy output logits to +50.0f on odd columns (invalid) and -2.0f on even columns.
    {
        torch::NoGradGuard no_grad;
        auto params = ppo.models().get("policy")->parameters(/*recurse=*/true);
        TORCH_TEST_CHECK(params.size() == 4);
        params[2].zero_(); // output Linear weight
        std::vector<float> bias_vals(static_cast<size_t>(kNumActions), -2.0f);
        for (int64_t a = 1; a < kNumActions; a += 2) {
            bias_vals[static_cast<size_t>(a)] = 50.0f;
        }
        torch::Tensor bias_cpu =
            torch::from_blob(bias_vals.data(), {kNumActions}, torch::kFloat32).clone();
        params[3].copy_(bias_cpu.to(cuda_dev));
    }

    // Build [4096, 90] masks where all odd indices (logit +50.0f) are invalid (0) and
    // varied subsets of even indices (including single-action rows) are valid (1).
    std::vector<uint8_t> h_masks(static_cast<size_t>(kBatch * kNumActions), 0);
    for (int64_t row = 0; row < kBatch; ++row) {
        if (row % 8 == 0) {
            // Single valid action edge case (even column).
            const int64_t only_valid = ((row / 8) % (kNumActions / 2)) * 2;
            h_masks[static_cast<size_t>(row * kNumActions + only_valid)] = 1;
        } else {
            for (int64_t a = 0; a < kNumActions; a += 2) {
                if (((row + a / 2) % 3) != 0) {
                    h_masks[static_cast<size_t>(row * kNumActions + a)] = 1;
                }
            }
            // Guarantee at least one valid action per row.
            h_masks[static_cast<size_t>(row * kNumActions)] = 1;
        }
    }

    const torch::Tensor obs = torch::randn(
        {kBatch, kObsDim},
        torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
    const torch::Tensor masks =
        torch::from_blob(h_masks.data(), {kBatch, kNumActions}, torch::kUInt8).to(cuda_dev);

    const torch::Tensor probs = ppo.infer_policy_probs(obs, masks);
    TORCH_TEST_CHECK(probs.sizes() == (torch::IntArrayRef{kBatch, kNumActions}));
    assert_all_finite(probs, "infer_policy_probs");

    const torch::Tensor invalid_mask = ~masks.to(torch::kBool);
    const float max_invalid_prob =
        probs.masked_select(invalid_mask).max().item<float>();
    TORCH_TEST_CHECK_MSG(
        max_invalid_prob < 1e-12f,
        "Expected invalid action probability < 1e-12, got " << max_invalid_prob);

    torch::Tensor sampled_actions;
    torch::Tensor log_probs;
    torch::Tensor values;
    ppo.infer_actions_and_values(obs, masks, sampled_actions, log_probs, values);
    assert_all_finite(log_probs, "sampled log_probs");
    assert_all_finite(values, "sampled values");

    const torch::Tensor chosen_valid =
        masks.gather(-1, sampled_actions.unsqueeze(-1)).squeeze(-1);
    const int64_t invalid_draws = (chosen_valid == 0).sum().item<int64_t>();
    TORCH_TEST_CHECK_MSG(
        invalid_draws == 0,
        "Sampled " << invalid_draws << " invalid actions out of " << kBatch);

    // Check masked_entropy across raw and normalized+masked modes (including 1-valid-action rows).
    torch::Tensor raw_logits = torch::full(
        {kBatch, kNumActions},
        50.0f,
        torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
    raw_logits.masked_fill_(masks.to(torch::kBool), -1.5f);

    const MaskedCategorical cat = masked_log_probs(raw_logits, masks, 1.0f);
    const torch::Tensor ent_raw = masked_entropy(cat, false, false);
    const torch::Tensor ent_norm_masked = masked_entropy(cat, true, true);
    assert_all_finite(ent_raw, "masked_entropy(raw)");
    assert_all_finite(ent_norm_masked, "masked_entropy(norm+masked)");

    c10::cuda::CUDACachingAllocator::emptyCache();
}

// =============================================================================
// Test 4: ModelSet Checkpoint Save/Load Round-Trip (Parameters + Adam State)
// =============================================================================
void test_model_set_checkpoint_round_trip() {
    TORCH_TEST_CHECK(torch::cuda::is_available());

    const torch::Device cuda_dev(torch::kCUDA, 0);
    TempDirGuard tmp("gigalearn_model_ckpt");

    constexpr int64_t kObsDim = 12;
    constexpr int64_t kNumActions = 8;

    PartialModelConfig shared_cfg{};
    shared_cfg.layer_sizes = {32};
    shared_cfg.activation_type = ModelActivationType::Tanh;
    shared_cfg.optim_type = ModelOptimType::Adam;
    shared_cfg.init_type = ModelInitType::Orthogonal;
    shared_cfg.add_layer_norm = false;
    shared_cfg.add_output_layer = false;

    PartialModelConfig head_cfg = shared_cfg;
    head_cfg.add_output_layer = true;

    auto build_models = [&]() {
        ModelSet set;
        PPOLearner::make_models(
            /*make_critic=*/true,
            kObsDim,
            kNumActions,
            shared_cfg,
            head_cfg,
            head_cfg,
            cuda_dev,
            set);
        set.set_learning_rates(1e-3, 1e-3, 1e-3);
        return set;
    };

    ModelSet original = build_models();

    const torch::Tensor probe_obs = torch::randn(
        {16, kObsDim},
        torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
    const torch::Tensor train_obs1 = torch::randn(
        {32, kObsDim},
        torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
    const torch::Tensor train_obs2 = torch::randn(
        {32, kObsDim},
        torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));

    auto run_step = [](ModelSet& set, const torch::Tensor& x) {
        set.set_train(true);
        set.zero_grads(true);
        const torch::Tensor feat = set.get("shared_head")->forward(x);
        const torch::Tensor logits = set.get("policy")->forward(feat);
        const torch::Tensor val = set.get("critic")->forward(feat);
        const torch::Tensor loss = logits.pow(2).mean() + (val - 1.5f).pow(2).mean();
        loss.backward();
        set.step_optims();
    };

    // Perform 2 Adam steps so step counter, exp_avg, and exp_avg_sq are populated.
    run_step(original, train_obs1);
    run_step(original, train_obs1);
    original.save(tmp.path(), /*save_optims=*/true);

    // Snapshot saved weights & forward outputs before taking a 3rd step.
    original.set_train(false);
    std::vector<torch::Tensor> saved_params;
    for (const auto& p : original.all_parameters()) {
        saved_params.push_back(p.detach().clone());
    }
    const torch::Tensor orig_feat = original.get("shared_head")->forward(probe_obs).detach().clone();
    const torch::Tensor orig_logits = original.get("policy")->forward(orig_feat).detach().clone();
    const torch::Tensor orig_val = original.get("critic")->forward(orig_feat).detach().clone();

    // Advance original by one more step to record post-step parameters.
    run_step(original, train_obs2);
    std::vector<torch::Tensor> next_step_params;
    for (const auto& p : original.all_parameters()) {
        next_step_params.push_back(p.detach().clone());
    }

    // Fresh ModelSet loaded from disk must match parameters, outputs, AND optimizer state.
    ModelSet loaded = build_models();
    loaded.load(tmp.path(), /*allow_missing=*/false, /*load_optims=*/true);
    loaded.set_train(false);

    const auto loaded_params = loaded.all_parameters();
    TORCH_TEST_CHECK(loaded_params.size() == saved_params.size());
    for (size_t i = 0; i < saved_params.size(); ++i) {
        TORCH_TEST_CHECK(max_abs_diff(loaded_params[i], saved_params[i]) == 0.0f);
    }

    const torch::Tensor loaded_feat = loaded.get("shared_head")->forward(probe_obs);
    const torch::Tensor loaded_logits = loaded.get("policy")->forward(loaded_feat);
    const torch::Tensor loaded_val = loaded.get("critic")->forward(loaded_feat);
    TORCH_TEST_CHECK(max_abs_diff(loaded_logits, orig_logits) == 0.0f);
    TORCH_TEST_CHECK(max_abs_diff(loaded_val, orig_val) == 0.0f);

    run_step(loaded, train_obs2);
    const auto loaded_next_params = loaded.all_parameters();
    for (size_t i = 0; i < next_step_params.size(); ++i) {
        TORCH_TEST_CHECK_MSG(
            max_abs_diff(loaded_next_params[i], next_step_params[i]) < 1e-6f,
            "Post-step parameter mismatch at index " << i << " (optimizer state not restored)");
    }

    c10::cuda::CUDACachingAllocator::emptyCache();
}

// =============================================================================
// Test 5: GPU WelfordStat & BatchedWelfordStat CPU Parity
// =============================================================================
struct CpuWelfordScalar {
    int64_t count = 0;
    double mean = 0.0;
    double m2 = 0.0;

    void push(double x) {
        ++count;
        const double delta = x - mean;
        mean += delta / static_cast<double>(count);
        const double delta2 = x - mean;
        m2 += delta * delta2;
    }

    [[nodiscard]] double mean_val() const { return (count < 2) ? 0.0 : mean; }

    [[nodiscard]] double std_val() const {
        if (count < 2) {
            return 1.0;
        }
        const double var = m2 / static_cast<double>(count - 1);
        return (!std::isfinite(var) || var <= 1e-12) ? 1.0 : std::sqrt(var);
    }
};

void test_welford_gpu_vs_cpu_parity() {
    TORCH_TEST_CHECK(torch::cuda::is_available());

    const torch::Device cuda_dev(torch::kCUDA, 0);
    cudaStream_t raw_stream = nullptr;
    GIGALEARN_CUDA_CHECK(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking));

    {
        c10::cuda::CUDAStream torch_stream =
            c10::cuda::getStreamFromExternal(raw_stream, 0);
        c10::cuda::CUDAStreamGuard guard(torch_stream);

        // 5a. Edge cases: count < 2 and zero-variance batches -> std == 1.0f.
        {
            WelfordStat scalar_stat(cuda_dev);
            TORCH_TEST_CHECK(scalar_stat.count() == 0);
            TORCH_TEST_CHECK(scalar_stat.std_value_sync(raw_stream) == 1.0f);

            const torch::Tensor one = torch::full(
                {1}, 7.5f, torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
            scalar_stat.update_async(one, raw_stream);
            TORCH_TEST_CHECK(scalar_stat.count() == 1);
            TORCH_TEST_CHECK(scalar_stat.std_value_sync(raw_stream) == 1.0f);

            const torch::Tensor const_batch = torch::full(
                {63}, 7.5f, torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
            scalar_stat.update_async(const_batch, raw_stream);
            TORCH_TEST_CHECK(scalar_stat.count() == 64);
            TORCH_TEST_CHECK_NEAR(scalar_stat.mean_value_sync(raw_stream), 7.5, 1e-5);
            TORCH_TEST_CHECK(scalar_stat.std_value_sync(raw_stream) == 1.0f);

            BatchedWelfordStat batch_edge(4, cuda_dev);
            const torch::Tensor edge_obs = torch::full(
                {16, 4}, 42.5f, torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
            batch_edge.update_async(edge_obs, raw_stream);
            const auto edge_stds = batch_edge.std_values_sync(raw_stream);
            for (double s : edge_stds) {
                TORCH_TEST_CHECK(s == 1.0);
            }
            torch::Tensor edge_out;
            batch_edge.normalize_async(edge_obs, edge_out, 0.1f, 3.0f, raw_stream);
            // clamped_mean = 3.0f, clamped_std = 1.0f => (42.5 - 3.0) / 1.0 = 39.5f
            const torch::Tensor expected_edge = torch::full(
                {16, 4}, 39.5f, torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
            TORCH_TEST_CHECK(max_abs_diff(edge_out, expected_edge) < 1e-5f);
        }

        // 5b. Multi-batch streaming parity for scalar WelfordStat & BatchedWelfordStat.
        constexpr int64_t D = 19;
        const std::vector<int64_t> batch_sizes{1, 7, 64, 513, 1024};

        WelfordStat gpu_scalar(cuda_dev);
        BatchedWelfordStat gpu_batched(D, cuda_dev);
        CpuWelfordScalar cpu_scalar;
        std::vector<CpuWelfordScalar> cpu_batched(static_cast<size_t>(D));

        uint64_t rng = 0xCAFEBABE12345678ULL;
        for (int64_t rows : batch_sizes) {
            std::vector<float> h_scalar(static_cast<size_t>(rows));
            std::vector<float> h_obs(static_cast<size_t>(rows * D));

            for (int64_t r = 0; r < rows; ++r) {
                const float sv = uniform_f32(rng, -10.0f, 15.0f);
                h_scalar[static_cast<size_t>(r)] = sv;
                cpu_scalar.push(sv);

                for (int64_t d = 0; d < D; ++d) {
                    float val = 0.0f;
                    if (d == 0) {
                        val = 5.0f; // zero variance feature -> std == 1.0
                    } else if (d == 1) {
                        val = uniform_f32(rng, -0.02f, 0.02f); // triggers min_std clamp (0.1)
                    } else if (d == 2) {
                        val = uniform_f32(rng, 9.0f, 11.0f); // triggers max_mean_range clamp (3.0)
                    } else {
                        val = uniform_f32(rng, -2.0f * static_cast<float>(d % 5 + 1),
                                          3.0f * static_cast<float>(d % 4 + 1));
                    }
                    h_obs[static_cast<size_t>(r * D + d)] = val;
                    cpu_batched[static_cast<size_t>(d)].push(val);
                }
            }

            const torch::Tensor d_scalar =
                torch::from_blob(h_scalar.data(), {rows}, torch::kFloat32).to(cuda_dev);
            const torch::Tensor d_obs =
                torch::from_blob(h_obs.data(), {rows, D}, torch::kFloat32).to(cuda_dev);
            gpu_scalar.update_async(d_scalar, raw_stream);
            gpu_batched.update_async(d_obs, raw_stream);
        }

        TORCH_TEST_CHECK(gpu_scalar.count() == cpu_scalar.count);
        TORCH_TEST_CHECK_NEAR(gpu_scalar.mean_value_sync(raw_stream), cpu_scalar.mean_val(), 1e-5);
        TORCH_TEST_CHECK_NEAR(gpu_scalar.std_value_sync(raw_stream), cpu_scalar.std_val(), 1e-5);

        const std::vector<double> gpu_means = gpu_batched.mean_values_sync(raw_stream);
        const std::vector<double> gpu_stds = gpu_batched.std_values_sync(raw_stream);
        for (int64_t d = 0; d < D; ++d) {
            TORCH_TEST_CHECK_NEAR(
                gpu_means[static_cast<size_t>(d)],
                cpu_batched[static_cast<size_t>(d)].mean_val(),
                1e-5);
            TORCH_TEST_CHECK_NEAR(
                gpu_stds[static_cast<size_t>(d)],
                cpu_batched[static_cast<size_t>(d)].std_val(),
                1e-5);
        }

        // Verify BatchedWelfordStat::normalize_async output against exact CPU reference.
        constexpr int64_t kNormRows = 37;
        constexpr float kMinStd = 0.1f;
        constexpr float kMaxMeanRange = 3.0f;
        std::vector<float> h_in(static_cast<size_t>(kNormRows * D));
        std::vector<float> h_expected(static_cast<size_t>(kNormRows * D));
        for (int64_t r = 0; r < kNormRows; ++r) {
            for (int64_t d = 0; d < D; ++d) {
                const float x = uniform_f32(rng, -5.0f, 12.0f);
                h_in[static_cast<size_t>(r * D + d)] = x;
                const double raw_mean = cpu_batched[static_cast<size_t>(d)].mean_val();
                const float clamped_mean = std::min(
                    std::max(static_cast<float>(raw_mean), -kMaxMeanRange),
                    kMaxMeanRange);
                const double var =
                    cpu_batched[static_cast<size_t>(d)].m2 /
                    static_cast<double>(cpu_batched[static_cast<size_t>(d)].count - 1);
                const float clamped_std = (!std::isfinite(var) || var <= 1e-12)
                    ? 1.0f
                    : std::max(static_cast<float>(std::sqrt(var)), kMinStd);
                h_expected[static_cast<size_t>(r * D + d)] = (x - clamped_mean) / clamped_std;
            }
        }

        const torch::Tensor d_in =
            torch::from_blob(h_in.data(), {kNormRows, D}, torch::kFloat32).to(cuda_dev);
        torch::Tensor d_out;
        gpu_batched.normalize_async(d_in, d_out, kMinStd, kMaxMeanRange, raw_stream);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(raw_stream));

        const torch::Tensor ref_out =
            torch::from_blob(h_expected.data(), {kNormRows, D}, torch::kFloat32).clone();
        TORCH_TEST_CHECK(max_abs_diff(d_out, ref_out) < 1e-5f);

        // Verify JSON serialization round-trip preserves exact stats.
        const std::string scalar_json = gpu_scalar.to_json(raw_stream);
        WelfordStat restored_scalar(cuda_dev);
        restored_scalar.from_json(scalar_json, raw_stream);
        TORCH_TEST_CHECK(restored_scalar.count() == gpu_scalar.count());
        TORCH_TEST_CHECK_NEAR(
            restored_scalar.mean_value_sync(raw_stream),
            gpu_scalar.mean_value_sync(raw_stream),
            1e-9);
        TORCH_TEST_CHECK_NEAR(
            restored_scalar.std_value_sync(raw_stream),
            gpu_scalar.std_value_sync(raw_stream),
            1e-6);

        const std::string batched_json = gpu_batched.to_json(raw_stream);
        BatchedWelfordStat restored_batched(D, cuda_dev);
        restored_batched.from_json(batched_json, raw_stream);
        TORCH_TEST_CHECK(restored_batched.count() == gpu_batched.count());
        const auto restored_means = restored_batched.mean_values_sync(raw_stream);
        const auto restored_stds = restored_batched.std_values_sync(raw_stream);
        for (int64_t d = 0; d < D; ++d) {
            TORCH_TEST_CHECK_NEAR(
                restored_means[static_cast<size_t>(d)],
                gpu_means[static_cast<size_t>(d)],
                1e-9);
            TORCH_TEST_CHECK_NEAR(
                restored_stds[static_cast<size_t>(d)],
                gpu_stds[static_cast<size_t>(d)],
                1e-9);
        }
    }

    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(raw_stream));
    c10::cuda::CUDACachingAllocator::emptyCache();
    GIGALEARN_CUDA_CHECK(cudaStreamDestroy(raw_stream));
}

// =============================================================================
// Test 6: End-to-End Learner Smoke + Save/Resume Check
// =============================================================================
void test_learner_smoke_and_save_resume() {
    TORCH_TEST_CHECK(torch::cuda::is_available());

    TempDirGuard tmp("gigalearn_learner_ckpt");

    auto make_base_config = [&]() {
        LearnerConfig cfg{};
        cfg.mode = "1v1";
        cfg.env_config.num_envs = 64;
        cfg.env_config.cars_per_env = 2;
        cfg.env_config.default_tick_skip = 8;
        cfg.env_config.seed = 42ULL;
        cfg.env_config.terminal_config.use_goal_score = true;
        cfg.env_config.terminal_config.use_timeout = true;
        cfg.env_config.terminal_config.timeout_seconds = 300.0f;
        cfg.env_config.reward_config.goal.weight = 10.0f;
        cfg.env_config.reward_config.touch.weight = 1.0f;
        cfg.env_config.reward_config.velocity_ball_to_goal.weight = 0.5f;
        cfg.env_config.reward_config.velocity_player_to_ball.weight = 0.1f;
        cfg.ppo.rollout_steps = 16;
        cfg.ppo.minibatch_size = 512;
        cfg.ppo.epochs = 2;
        cfg.ppo.policy_lr = 3e-4;
        cfg.ppo.critic_lr = 3e-4;
        cfg.ppo.policy.layer_sizes = {64, 64};
        cfg.ppo.critic.layer_sizes = {64, 64};
        cfg.normalize_obs = true;
        cfg.normalize_rewards = true;
        cfg.ppo.reward_clip_range = 10.0f;
        cfg.log_interval_updates = 1;
        return cfg;
    };

    {
        LearnerConfig cfg = make_base_config();
        cfg.total_steps = 4096; // 2 updates of (N=64 * C=2 * T=16 = 2048)
        cfg.save_path = tmp.path();

        Learner learner(cfg);
        const TrainSummary summary = learner.run();

        TORCH_TEST_CHECK(summary.updates == 2);
        TORCH_TEST_CHECK(summary.global_steps == 4096);
        TORCH_TEST_CHECK(summary.env_steps == 2048);
        TORCH_TEST_CHECK(std::isfinite(summary.mean_reward));
        TORCH_TEST_CHECK(std::isfinite(summary.policy_loss));
        TORCH_TEST_CHECK(std::isfinite(summary.value_loss));
        TORCH_TEST_CHECK(std::isfinite(summary.entropy));
        TORCH_TEST_CHECK(std::isfinite(summary.approx_kl));
        TORCH_TEST_CHECK(std::isfinite(summary.clip_fraction));
        TORCH_TEST_CHECK(summary.sps_train > 0.0);
    }

    TORCH_TEST_CHECK(std::filesystem::exists(tmp.path() / "POLICY.pt"));
    TORCH_TEST_CHECK(std::filesystem::exists(tmp.path() / "CRITIC.pt"));
    TORCH_TEST_CHECK(std::filesystem::exists(tmp.path() / "OBS_STAT.json"));
    TORCH_TEST_CHECK(std::filesystem::exists(tmp.path() / "RETURN_STAT.json"));
    TORCH_TEST_CHECK(std::filesystem::exists(tmp.path() / "TRAIN_STATE.json"));

    {
        LearnerConfig resume_cfg = make_base_config();
        resume_cfg.total_steps = 6144; // 1 additional update from 4096
        resume_cfg.resume_path = tmp.path();

        Learner resumed(resume_cfg);
        TORCH_TEST_CHECK(resumed.current_update() == 2);
        TORCH_TEST_CHECK(resumed.global_steps() == 4096);

        const TrainSummary resumed_summary = resumed.run();
        TORCH_TEST_CHECK(resumed_summary.updates == 3);
        TORCH_TEST_CHECK(resumed_summary.global_steps == 6144);
        TORCH_TEST_CHECK(resumed_summary.env_steps == 3072);
        TORCH_TEST_CHECK(std::isfinite(resumed_summary.mean_reward));
        TORCH_TEST_CHECK(std::isfinite(resumed_summary.policy_loss));
        TORCH_TEST_CHECK(std::isfinite(resumed_summary.value_loss));
        TORCH_TEST_CHECK(std::isfinite(resumed_summary.entropy));
        TORCH_TEST_CHECK(std::isfinite(resumed_summary.approx_kl));
        TORCH_TEST_CHECK(std::isfinite(resumed_summary.clip_fraction));
    }

    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

// =============================================================================
// Test 7: Learner Monolithic CUDA Graph Smoke (Unnormalized, Normalized, Self-Play)
// =============================================================================
void test_learner_cuda_graph_smoke() {
    TORCH_TEST_CHECK(torch::cuda::is_available());

    auto make_graph_config = [](bool normalize_obs, bool self_play) {
        LearnerConfig cfg{};
        cfg.mode = "1v1";
        cfg.env_config.num_envs = 64;
        cfg.env_config.cars_per_env = 2;
        cfg.env_config.default_tick_skip = 8;
        cfg.env_config.seed = 314159ULL;
        cfg.env_config.terminal_config.use_goal_score = true;
        cfg.env_config.terminal_config.use_timeout = true;
        cfg.env_config.terminal_config.timeout_seconds = 300.0f;
        cfg.env_config.reward_config.goal.weight = 10.0f;
        cfg.env_config.reward_config.touch.weight = 1.0f;
        cfg.env_config.reward_config.velocity_ball_to_goal.weight = 0.5f;
        cfg.ppo.rollout_steps = 16;
        cfg.ppo.minibatch_size = 512;
        cfg.ppo.epochs = 2;
        cfg.ppo.policy_lr = 3e-4;
        cfg.ppo.critic_lr = 3e-4;
        cfg.ppo.policy.layer_sizes = {64, 64};
        cfg.ppo.critic.layer_sizes = {64, 64};
        cfg.normalize_obs = normalize_obs;
        cfg.normalize_rewards = true;
        cfg.ppo.reward_clip_range = 10.0f;
        cfg.use_cuda_graph = true;
        cfg.total_steps = 4096;
        cfg.log_interval_updates = 1;
        if (self_play) {
            cfg.policy_versions.train_against_old = true;
            cfg.policy_versions.train_against_old_chance = 1.0f;
            cfg.policy_versions.updates_per_version = 1;
            cfg.policy_versions.max_old_versions = 4;
        }
        return cfg;
    };

    auto assert_summary_finite = [](const TrainSummary& s) {
        TORCH_TEST_CHECK(std::isfinite(s.mean_reward));
        TORCH_TEST_CHECK(std::isfinite(s.policy_loss));
        TORCH_TEST_CHECK(std::isfinite(s.value_loss));
        TORCH_TEST_CHECK(std::isfinite(s.entropy));
        TORCH_TEST_CHECK(std::isfinite(s.approx_kl));
        TORCH_TEST_CHECK(std::isfinite(s.clip_fraction));
        TORCH_TEST_CHECK(s.sps_env > 0.0);
        TORCH_TEST_CHECK(s.sps_train > 0.0);
    };

    // 7a. Monolithic CUDA Graph without obs normalization.
    {
        LearnerConfig cfg = make_graph_config(/*normalize_obs=*/false, /*self_play=*/false);
        Learner learner(cfg);
        const TrainSummary summary = learner.run();
        TORCH_TEST_CHECK(summary.updates == 2);
        TORCH_TEST_CHECK(summary.global_steps == 4096);
        TORCH_TEST_CHECK(summary.env_steps == 2048);
        assert_summary_finite(summary);
    }

    // 7b. Monolithic CUDA Graph with normalize_obs = true -> device Welford count synced.
    {
        TempDirGuard tmp("gigalearn_graph_norm_ckpt");
        LearnerConfig cfg = make_graph_config(/*normalize_obs=*/true, /*self_play=*/false);
        cfg.save_path = tmp.path();

        Learner learner(cfg);
        const TrainSummary summary = learner.run();
        TORCH_TEST_CHECK(summary.updates == 2);
        TORCH_TEST_CHECK(summary.global_steps == 4096);
        TORCH_TEST_CHECK(summary.env_steps == 2048);
        assert_summary_finite(summary);

        const std::filesystem::path obs_stat_path = tmp.path() / "OBS_STAT.json";
        TORCH_TEST_CHECK(std::filesystem::exists(obs_stat_path));
        std::ifstream ifs(obs_stat_path, std::ios::binary);
        TORCH_TEST_CHECK(ifs.good());
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string obs_json = oss.str();
        TORCH_TEST_CHECK_MSG(
            obs_json.find("\"count\": 4096") != std::string::npos,
            "Expected OBS_STAT.json count == 4096 after graphed run, got: " << obs_json);

        // Also validate BatchedWelfordStat::update_devcount_async + count_sync directly.
        BatchedWelfordStat stat(static_cast<int64_t>(learner.env_set().obs_dim()),
                                torch::Device(torch::kCUDA, 0));
        const torch::Tensor batch = torch::ones(
            {32, static_cast<int64_t>(learner.env_set().obs_dim())},
            torch::TensorOptions().dtype(torch::kFloat32).device(torch::Device(torch::kCUDA, 0)));
        stat.update_devcount_async(batch, learner.env_set().stream());
        TORCH_TEST_CHECK(stat.count_sync(learner.env_set().stream()) == 32);
    }

    // 7c. Monolithic CUDA Graph + Self-Play (self_play_graph captured and replayed).
    {
        LearnerConfig cfg = make_graph_config(/*normalize_obs=*/true, /*self_play=*/true);
        Learner learner(cfg);
        const TrainSummary summary = learner.run();
        // Update 1 (full batch): 2048 steps + snapshot added.
        // Update 2 & 3 (self_play_graph, active_B=64 -> 1024 steps each): 3072 -> 4096 steps.
        TORCH_TEST_CHECK_MSG(
            summary.updates >= 3,
            "Expected >= 3 updates so self_play_graph executes, got " << summary.updates);
        TORCH_TEST_CHECK(summary.global_steps >= 4096);
        assert_summary_finite(summary);
        TORCH_TEST_CHECK(learner.policy_version_manager() != nullptr);
        TORCH_TEST_CHECK(!learner.policy_version_manager()->empty());
    }

    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

// =============================================================================
// Test 8: Mixed Precision (CudaAutocastGuard, CudaGradScaler, BF16 & FP16 Learner)
// =============================================================================
void test_amp_bf16_and_fp16_smoke() {
    TORCH_TEST_CHECK(torch::cuda::is_available());
    const torch::Device cuda_dev(torch::kCUDA, 0);

    // 8a. CudaAutocastGuard nesting and cache_enabled preservation.
    {
        const bool initial_enabled = at::autocast::is_autocast_enabled(at::kCUDA);
        const auto initial_dtype = at::autocast::get_autocast_dtype(at::kCUDA);
        const bool initial_cache = at::autocast::is_autocast_cache_enabled();
        TORCH_TEST_CHECK(!initial_enabled);

        {
            CudaAutocastGuard none_guard(AmpMode::None);
            TORCH_TEST_CHECK(!none_guard.active());
            TORCH_TEST_CHECK(!at::autocast::is_autocast_enabled(at::kCUDA));
        }

        {
            CudaAutocastGuard bf16_guard(AmpMode::Bf16, /*cache_enabled=*/true);
            TORCH_TEST_CHECK(bf16_guard.active());
            TORCH_TEST_CHECK(at::autocast::is_autocast_enabled(at::kCUDA));
            TORCH_TEST_CHECK(at::autocast::get_autocast_dtype(at::kCUDA) == at::kBFloat16);
            TORCH_TEST_CHECK(at::autocast::is_autocast_cache_enabled() == initial_cache);

            {
                CudaAutocastGuard fp16_nocache_guard(AmpMode::Fp16, /*cache_enabled=*/false);
                TORCH_TEST_CHECK(fp16_nocache_guard.active());
                TORCH_TEST_CHECK(at::autocast::is_autocast_enabled(at::kCUDA));
                TORCH_TEST_CHECK(at::autocast::get_autocast_dtype(at::kCUDA) == at::kHalf);
                TORCH_TEST_CHECK(!at::autocast::is_autocast_cache_enabled());
            }

            TORCH_TEST_CHECK(at::autocast::is_autocast_enabled(at::kCUDA));
            TORCH_TEST_CHECK(at::autocast::get_autocast_dtype(at::kCUDA) == at::kBFloat16);
            TORCH_TEST_CHECK(at::autocast::is_autocast_cache_enabled() == initial_cache);
        }

        TORCH_TEST_CHECK(at::autocast::is_autocast_enabled(at::kCUDA) == initial_enabled);
        TORCH_TEST_CHECK(at::autocast::get_autocast_dtype(at::kCUDA) == initial_dtype);
        TORCH_TEST_CHECK(at::autocast::is_autocast_cache_enabled() == initial_cache);
    }

    // 8b. CudaGradScaler finite step vs synthetic Inf grad backoff.
    {
        CudaGradScaler scaler(
            cuda_dev,
            /*init_scale=*/1024.0f,
            /*growth_factor=*/2.0,
            /*backoff_factor=*/0.5,
            /*growth_interval=*/2000,
            /*enabled=*/true);
        TORCH_TEST_CHECK_NEAR(scaler.current_scale(), 1024.0f, 1e-6);

        torch::Tensor p = torch::full(
            {4},
            3.0f,
            torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev).requires_grad(true));

        // Valid finite step: unscale_and_check passes, scale remains intact (1024).
        const torch::Tensor loss = scaler.scale_loss((p * p).sum());
        loss.backward();
        TORCH_TEST_CHECK(scaler.unscale_and_check({p}));
        const torch::Tensor expected_grad = torch::full(
            {4},
            6.0f,
            torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
        TORCH_TEST_CHECK(max_abs_diff(p.grad(), expected_grad) < 1e-4f);
        scaler.update();
        TORCH_TEST_CHECK_NEAR(scaler.current_scale(), 1024.0f, 1e-6);

        // Synthetic Inf grad: unscale_and_check returns false and update() halves scale.
        {
            torch::NoGradGuard no_grad;
            p.grad().fill_(std::numeric_limits<float>::infinity());
        }
        TORCH_TEST_CHECK(!scaler.unscale_and_check({p}));
        scaler.update();
        TORCH_TEST_CHECK_NEAR(scaler.current_scale(), 512.0f, 1e-6);

        // Subsequent finite step keeps halved scale intact.
        p.grad().zero_();
        const torch::Tensor loss2 = scaler.scale_loss((p * p).sum());
        loss2.backward();
        TORCH_TEST_CHECK(scaler.unscale_and_check({p}));
        scaler.update();
        TORCH_TEST_CHECK_NEAR(scaler.current_scale(), 512.0f, 1e-6);
    }

    // 8c. Learner smoke with AmpMode::Bf16 and AmpMode::Fp16 (+ CUDA Graph + normalize_obs).
    for (AmpMode mode : {AmpMode::Bf16, AmpMode::Fp16}) {
        LearnerConfig cfg{};
        cfg.mode = "1v1";
        cfg.env_config.num_envs = 64;
        cfg.env_config.cars_per_env = 2;
        cfg.env_config.default_tick_skip = 8;
        cfg.env_config.seed = 2026ULL + static_cast<uint64_t>(mode);
        cfg.env_config.terminal_config.use_goal_score = true;
        cfg.env_config.terminal_config.use_timeout = true;
        cfg.env_config.terminal_config.timeout_seconds = 300.0f;
        cfg.env_config.reward_config.goal.weight = 10.0f;
        cfg.env_config.reward_config.touch.weight = 1.0f;
        cfg.ppo.rollout_steps = 16;
        cfg.ppo.minibatch_size = 512;
        cfg.ppo.epochs = 2;
        cfg.ppo.policy_lr = 3e-4;
        cfg.ppo.critic_lr = 3e-4;
        cfg.ppo.policy.layer_sizes = {64, 64};
        cfg.ppo.critic.layer_sizes = {64, 64};
        cfg.ppo.amp_mode = mode;
        cfg.normalize_obs = true;
        cfg.normalize_rewards = true;
        cfg.ppo.reward_clip_range = 10.0f;
        cfg.use_cuda_graph = true;
        cfg.total_steps = 4096;
        cfg.log_interval_updates = 1;

        Learner learner(cfg);
        const TrainSummary summary = learner.run();
        TORCH_TEST_CHECK(summary.updates == 2);
        TORCH_TEST_CHECK(summary.global_steps == 4096);
        TORCH_TEST_CHECK(std::isfinite(summary.mean_reward));
        TORCH_TEST_CHECK(std::isfinite(summary.policy_loss));
        TORCH_TEST_CHECK(std::isfinite(summary.value_loss));
        TORCH_TEST_CHECK(std::isfinite(summary.entropy));
        TORCH_TEST_CHECK(std::isfinite(summary.approx_kl));
        TORCH_TEST_CHECK(std::isfinite(summary.clip_fraction));
        TORCH_TEST_CHECK(std::isfinite(summary.amp_scale) && summary.amp_scale > 0.0f);
        if (mode == AmpMode::Bf16) {
            TORCH_TEST_CHECK(summary.amp_overflow_skips == 0);
        }
    }

    c10::cuda::CUDACachingAllocator::emptyCache();
    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

// =============================================================================
// Test 9: PolicyVersionManager Round-Trip, Weight Copy, and ELO Skill Matches
// =============================================================================
void test_policy_version_manager_and_elo() {
    TORCH_TEST_CHECK(torch::cuda::is_available());
    const torch::Device cuda_dev(torch::kCUDA, 0);
    TempDirGuard tmp("gigalearn_pvm_elo");

    // 9a. PolicyVersionManager unit/integration checks: add, prune, save/load, copy, skill matches.
    {
        constexpr int64_t kNumActions = 90;

        PartialModelConfig shared_cfg{};
        shared_cfg.layer_sizes = {32};
        shared_cfg.add_output_layer = false;

        PartialModelConfig head_cfg{};
        head_cfg.layer_sizes = {32};
        head_cfg.add_output_layer = true;

        GpuEnvSetConfig env_cfg{};
        env_cfg.num_envs = 8;
        env_cfg.cars_per_env = 2;
        env_cfg.default_tick_skip = 8;
        env_cfg.seed = 777ULL;

        const int64_t real_obs_dim = static_cast<int64_t>(
            compute_obs_dim(env_cfg.cars_per_env, env_cfg.obs_config));
        ModelSet real_m1;
        ModelSet real_m2;
        ModelSet real_m3;
        PPOLearner::make_models(true, real_obs_dim, kNumActions, shared_cfg, head_cfg, head_cfg, cuda_dev, real_m1);
        PPOLearner::make_models(true, real_obs_dim, kNumActions, shared_cfg, head_cfg, head_cfg, cuda_dev, real_m2);
        PPOLearner::make_models(true, real_obs_dim, kNumActions, shared_cfg, head_cfg, head_cfg, cuda_dev, real_m3);
        {
            torch::NoGradGuard no_grad;
            for (auto& p : real_m2.all_parameters()) {
                p.add_(0.25f);
            }
            for (auto& p : real_m3.all_parameters()) {
                p.add_(0.50f);
            }
        }

        const std::filesystem::path versions_dir = tmp.path() / "versions";
        PolicyVersionConfig pvm_cfg{};
        pvm_cfg.save_versions = true;
        pvm_cfg.max_old_versions = 2;
        pvm_cfg.versions_dir = versions_dir;
        pvm_cfg.skill.enabled = true;
        pvm_cfg.skill.num_envs = 8;
        pvm_cfg.skill.eval_steps = 16;
        pvm_cfg.skill.update_interval = 1;

        {
            PolicyVersionManager pvm(pvm_cfg, env_cfg, real_obs_dim, kNumActions, cuda_dev);
            pvm.add_version(real_m1, /*global_steps=*/1000, /*update=*/1);
            pvm.add_version(real_m2, /*global_steps=*/2000, /*update=*/2);
            pvm.add_version(real_m3, /*global_steps=*/3000, /*update=*/3);

            // max_old_versions = 2 -> oldest (1000) pruned.
            TORCH_TEST_CHECK(pvm.num_versions() == 2);
            TORCH_TEST_CHECK(pvm.versions()[0].global_steps == 2000);
            TORCH_TEST_CHECK(pvm.versions()[1].global_steps == 3000);

            pvm.save_versions();
            TORCH_TEST_CHECK(!std::filesystem::exists(versions_dir / "1000"));
            TORCH_TEST_CHECK(std::filesystem::exists(versions_dir / "2000" / "POLICY.pt"));
            TORCH_TEST_CHECK(std::filesystem::exists(versions_dir / "2000" / "SHARED_HEAD.pt"));
            TORCH_TEST_CHECK(std::filesystem::exists(versions_dir / "2000" / "STATS.json"));
            TORCH_TEST_CHECK(std::filesystem::exists(versions_dir / "3000" / "POLICY.pt"));
            TORCH_TEST_CHECK(std::filesystem::exists(versions_dir / "3000" / "SHARED_HEAD.pt"));
            TORCH_TEST_CHECK(std::filesystem::exists(versions_dir / "3000" / "STATS.json"));

            // copy_policy_weights must preserve target parameter data_ptr() addresses.
            std::unique_ptr<ModelSet> dst =
                PolicyVersionManager::clone_policy_models(real_m1, cuda_dev);
            TORCH_TEST_CHECK(dst->get("critic") == nullptr);
            std::vector<const void*> before_ptrs;
            for (const auto& p : dst->all_parameters()) {
                before_ptrs.push_back(p.data_ptr());
            }
            PolicyVersionManager::copy_policy_weights(real_m3, *dst);
            const auto after_params = dst->all_parameters();
            TORCH_TEST_CHECK(after_params.size() == before_ptrs.size());
            for (size_t i = 0; i < after_params.size(); ++i) {
                TORCH_TEST_CHECK(after_params[i].data_ptr() == before_ptrs[i]);
            }

            auto assert_policy_models_equal = [](const ModelSet& lhs, const ModelSet& rhs) {
                for (const char* name : {"shared_head", "policy"}) {
                    const Model* lm = lhs.get(name);
                    const Model* rm = rhs.get(name);
                    TORCH_TEST_CHECK(lm != nullptr && rm != nullptr);
                    const auto lp = lm->parameters(/*recurse=*/true);
                    const auto rp = rm->parameters(/*recurse=*/true);
                    TORCH_TEST_CHECK(lp.size() == rp.size());
                    for (size_t i = 0; i < lp.size(); ++i) {
                        TORCH_TEST_CHECK(max_abs_diff(lp[i], rp[i]) == 0.0f);
                    }
                }
            };
            assert_policy_models_equal(*dst, real_m3);

            // run_skill_matches with obs_stat != nullptr.
            BatchedWelfordStat obs_stat(real_obs_dim, cuda_dev);
            const torch::Tensor synth_obs = torch::randn(
                {16, real_obs_dim},
                torch::TensorOptions().dtype(torch::kFloat32).device(cuda_dev));
            obs_stat.update_async(synth_obs);

            const SkillMatchResult skill_res = pvm.run_skill_matches(real_m3, &obs_stat);
            TORCH_TEST_CHECK(skill_res.ran);
            TORCH_TEST_CHECK(std::isfinite(skill_res.elo_rating));
            TORCH_TEST_CHECK(
                skill_res.win_rate == -1.0f ||
                (skill_res.win_rate >= 0.0f && skill_res.win_rate <= 1.0f));
        }

        // Round-trip load_versions into a fresh PolicyVersionManager.
        {
            PolicyVersionManager loaded_pvm(pvm_cfg, env_cfg, real_obs_dim, kNumActions, cuda_dev);
            const std::size_t count = loaded_pvm.load_versions(real_m1, /*cur_global_steps=*/3000);
            TORCH_TEST_CHECK(count == 2);
            TORCH_TEST_CHECK(loaded_pvm.versions()[0].global_steps == 2000);
            TORCH_TEST_CHECK(loaded_pvm.versions()[1].global_steps == 3000);

            for (const char* name : {"shared_head", "policy"}) {
                const Model* lm = loaded_pvm.versions()[0].models->get(name);
                const Model* rm = real_m2.get(name);
                TORCH_TEST_CHECK(lm != nullptr && rm != nullptr);
                const auto lp = lm->parameters(/*recurse=*/true);
                const auto rp = rm->parameters(/*recurse=*/true);
                TORCH_TEST_CHECK(lp.size() == rp.size());
                for (size_t i = 0; i < lp.size(); ++i) {
                    TORCH_TEST_CHECK(max_abs_diff(lp[i], rp[i]) == 0.0f);
                }
            }
        }
    }

    // 9b. End-to-end Learner with save_versions, train_against_old, and skill.enabled.
    {
        const std::filesystem::path ckpt_dir = tmp.path() / "learner_ckpt";
        const std::filesystem::path versions_dir = tmp.path() / "learner_versions";

        LearnerConfig cfg{};
        cfg.mode = "1v1";
        cfg.env_config.num_envs = 64;
        cfg.env_config.cars_per_env = 2;
        cfg.env_config.default_tick_skip = 8;
        cfg.env_config.seed = 9001ULL;
        cfg.env_config.terminal_config.use_goal_score = true;
        cfg.env_config.terminal_config.use_timeout = true;
        cfg.env_config.terminal_config.timeout_seconds = 300.0f;
        cfg.env_config.reward_config.goal.weight = 10.0f;
        cfg.env_config.reward_config.touch.weight = 1.0f;
        cfg.ppo.rollout_steps = 16;
        cfg.ppo.minibatch_size = 512;
        cfg.ppo.epochs = 2;
        cfg.ppo.policy_lr = 3e-4;
        cfg.ppo.critic_lr = 3e-4;
        cfg.ppo.policy.layer_sizes = {64, 64};
        cfg.ppo.critic.layer_sizes = {64, 64};
        cfg.normalize_obs = true;
        cfg.normalize_rewards = true;
        cfg.ppo.reward_clip_range = 10.0f;
        cfg.total_steps = 4096;
        cfg.save_path = ckpt_dir;
        cfg.policy_versions.save_versions = true;
        cfg.policy_versions.versions_dir = versions_dir;
        cfg.policy_versions.updates_per_version = 1;
        cfg.policy_versions.max_old_versions = 4;
        cfg.policy_versions.train_against_old = true;
        cfg.policy_versions.train_against_old_chance = 1.0f;
        cfg.policy_versions.skill.enabled = true;
        cfg.policy_versions.skill.num_envs = 8;
        cfg.policy_versions.skill.eval_steps = 16;
        cfg.policy_versions.skill.update_interval = 1;
        cfg.log_interval_updates = 1;

        Learner learner(cfg);
        const TrainSummary summary = learner.run();

        TORCH_TEST_CHECK(summary.has_elo);
        TORCH_TEST_CHECK(std::isfinite(summary.elo_rating));
        TORCH_TEST_CHECK(
            summary.win_rate == -1.0f ||
            (summary.win_rate >= 0.0f && summary.win_rate <= 1.0f));
        TORCH_TEST_CHECK(std::filesystem::exists(ckpt_dir / "SKILL_RATINGS.json"));
        TORCH_TEST_CHECK(std::filesystem::is_directory(versions_dir));

        int snapshot_folders = 0;
        for (const auto& entry : std::filesystem::directory_iterator(versions_dir)) {
            if (entry.is_directory() &&
                std::filesystem::exists(entry.path() / "POLICY.pt") &&
                std::filesystem::exists(entry.path() / "STATS.json"))
            {
                ++snapshot_folders;
            }
        }
        TORCH_TEST_CHECK(snapshot_folders >= 1);
    }

    c10::cuda::CUDACachingAllocator::emptyCache();
    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace

int main() {
    struct TestCase {
        const char* name;
        void (*fn)();
    };

    const TestCase tests[] = {
        {"stream_and_zero_copy_from_blob", &test_stream_and_zero_copy_from_blob},
        {"gae_cuda_vs_cpu_parity", &test_gae_cuda_vs_cpu_parity},
        {"action_masks_zero_invalid_actions", &test_action_masks_zero_invalid_actions},
        {"model_set_checkpoint_round_trip", &test_model_set_checkpoint_round_trip},
        {"welford_gpu_vs_cpu_parity", &test_welford_gpu_vs_cpu_parity},
        {"learner_smoke_and_save_resume", &test_learner_smoke_and_save_resume},
        {"learner_cuda_graph_smoke", &test_learner_cuda_graph_smoke},
        {"amp_bf16_and_fp16_smoke", &test_amp_bf16_and_fp16_smoke},
        {"policy_version_manager_and_elo", &test_policy_version_manager_and_elo},
    };

    try {
        for (const auto& tc : tests) {
            std::cout << "[RUN ] " << tc.name << '\n';
            tc.fn();
            std::cout << "[PASS] " << tc.name << '\n';
        }
        std::cout << "All " << std::size(tests) << " torch integration tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
