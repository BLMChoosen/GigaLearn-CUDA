#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/state_setter.cuh"
#include "gigalearn_cuda/version.hpp"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gigalearn_cuda::bench {

namespace {

constexpr uint32_t kBlockSize = 256;

struct BenchArgs {
    std::optional<uint32_t> team_size;
    uint32_t num_envs = 4096;
    uint32_t tick_skip = 8;
    uint32_t warmup_steps = 50;
    uint32_t steps = 500;
    uint64_t seed = 42ULL;
    bool cuda_graph = false;
    bool show_help = false;
};

struct CudaEventGuard {
    cudaEvent_t event = nullptr;

    CudaEventGuard() {
        GIGALEARN_CUDA_CHECK(cudaEventCreate(&event));
    }

    ~CudaEventGuard() noexcept {
        if (event != nullptr) {
            cudaEventDestroy(event);
            event = nullptr;
        }
    }

    CudaEventGuard(const CudaEventGuard&) = delete;
    CudaEventGuard& operator=(const CudaEventGuard&) = delete;
};

__global__ void k_sample_random_actions(
    curandStatePhilox4_32_10_t* __restrict__ d_rng_states,
    int32_t* __restrict__ d_actions,
    uint32_t total_cars,
    uint32_t num_actions)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_cars) {
        return;
    }

    curandStatePhilox4_32_10_t local_rng = d_rng_states[idx];
    const uint32_t sample = curand(&local_rng);
    d_rng_states[idx] = local_rng;
    d_actions[idx] = static_cast<int32_t>(sample % num_actions);
}

void launch_sample_random_actions(
    curandStatePhilox4_32_10_t* d_rng_states,
    int32_t* d_actions,
    uint32_t total_cars,
    uint32_t num_actions,
    cudaStream_t stream)
{
    if (total_cars == 0U) {
        return;
    }
    const uint32_t grid = (total_cars + kBlockSize - 1U) / kBlockSize;
    k_sample_random_actions<<<grid, kBlockSize, 0, stream>>>(
        d_rng_states,
        d_actions,
        total_cars,
        num_actions);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

uint64_t parse_u64(std::string_view text, std::string_view flag) {
    if (text.empty() || text.front() == '-') {
        throw std::invalid_argument(
            "Invalid unsigned integer for " + std::string(flag) + ": '" + std::string(text) + "'");
    }
    std::string str(text);
    std::size_t pos = 0;
    unsigned long long val = 0;
    try {
        val = std::stoull(str, &pos, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument(
            "Invalid unsigned integer for " + std::string(flag) + ": '" + str + "'");
    }
    if (pos != str.size()) {
        throw std::invalid_argument(
            "Trailing characters in " + std::string(flag) + ": '" + str + "'");
    }
    return static_cast<uint64_t>(val);
}

uint32_t parse_u32(std::string_view text, std::string_view flag) {
    const uint64_t val = parse_u64(text, flag);
    if (val > (std::numeric_limits<uint32_t>::max)()) {
        throw std::invalid_argument(
            "Value out of uint32_t range for " + std::string(flag) + ": '" + std::string(text) + "'");
    }
    return static_cast<uint32_t>(val);
}

void print_usage(const char* exe_name) {
    std::cout
        << "Usage: " << (exe_name ? exe_name : "gigalearn_cuda_bench") << " [options]\n"
        << "Options:\n"
        << "  --team-size <1|2>     Team size per side (1=1v1, 2=2v2; default: run both 1v1 and 2v2)\n"
        << "  --num-envs <N>        Number of parallel arenas (default: 4096)\n"
        << "  --tick-skip <K>       Physics ticks per env step (default: 8)\n"
        << "  --warmup-steps <W>    Warmup rollout iterations before timing (default: 50)\n"
        << "  --steps <S>           Timed rollout iterations (default: 500)\n"
        << "  --seed <seed>         RNG seed for environment and GPU action sampling (default: 42)\n"
        << "  --cuda-graph          Capture and replay rollout in 1 CUDA Graph (default: false)\n"
        << "  -h, --help            Show this help message\n";
}

BenchArgs parse_args(int argc, char** argv) {
    BenchArgs args{};

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            args.show_help = true;
            return args;
        }

        std::string_view flag = arg;
        std::optional<std::string_view> inline_val;
        const std::size_t eq_pos = arg.find('=');
        if (eq_pos != std::string_view::npos) {
            flag = arg.substr(0, eq_pos);
            inline_val = arg.substr(eq_pos + 1);
        }

        auto next_value = [&](std::string_view f) -> std::string_view {
            if (inline_val.has_value()) {
                return *inline_val;
            }
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for flag " + std::string(f));
            }
            return std::string_view(argv[++i]);
        };

        if (flag == "--team-size") {
            const uint32_t ts = parse_u32(next_value(flag), flag);
            if (ts != 1U && ts != 2U) {
                throw std::invalid_argument("--team-size must be 1 or 2");
            }
            args.team_size = ts;
        } else if (flag == "--num-envs") {
            args.num_envs = parse_u32(next_value(flag), flag);
        } else if (flag == "--tick-skip") {
            args.tick_skip = parse_u32(next_value(flag), flag);
        } else if (flag == "--warmup-steps") {
            args.warmup_steps = parse_u32(next_value(flag), flag);
        } else if (flag == "--steps") {
            args.steps = parse_u32(next_value(flag), flag);
        } else if (flag == "--seed") {
            args.seed = parse_u64(next_value(flag), flag);
        } else if (flag == "--cuda-graph") {
            if (inline_val.has_value()) {
                throw std::invalid_argument("--cuda-graph does not take a value");
            }
            args.cuda_graph = true;
        } else if (flag == "--no-cuda-graph") {
            if (inline_val.has_value()) {
                throw std::invalid_argument("--no-cuda-graph does not take a value");
            }
            args.cuda_graph = false;
        } else {
            throw std::invalid_argument("Unknown CLI argument: " + std::string(arg));
        }
    }

    if (args.num_envs < 1U) {
        throw std::invalid_argument("--num-envs must be >= 1");
    }
    if (args.tick_skip < 1U) {
        throw std::invalid_argument("--tick-skip must be >= 1");
    }
    if (args.steps < 1U) {
        throw std::invalid_argument("--steps must be >= 1");
    }

    return args;
}

std::string format_with_commas(double value) {
    if (!std::isfinite(value) || value <= 0.0) {
        return "0";
    }
    const uint64_t rounded = static_cast<uint64_t>(std::llround(value));
    std::string digits = std::to_string(rounded);
    std::string out;
    out.reserve(digits.size() + digits.size() / 3);
    int count = 0;
    for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
        if (count > 0 && (count % 3) == 0) {
            out.push_back(',');
        }
        out.push_back(*it);
        ++count;
    }
    return std::string(out.rbegin(), out.rend());
}

void run_benchmark(
    const BenchArgs& args,
    uint32_t team_size,
    const cudaDeviceProp& device_prop)
{
    GpuEnvSetConfig cfg{};
    cfg.num_envs = args.num_envs;
    cfg.cars_per_env = 2U * team_size;
    cfg.default_tick_skip = args.tick_skip;
    cfg.seed = args.seed;
    cfg.obs_config.mode = ObsMode::DefaultObs;
    cfg.state_setter_mode = StateSetterMode::KickoffState;
    cfg.terminal_config.use_goal_score = true;
    cfg.terminal_config.terminate_on_oob = false;
    cfg.terminal_config.use_no_touch = false;
    cfg.terminal_config.use_timeout = true;
    cfg.terminal_config.timeout_seconds = 300.0f;
    cfg.reward_config.goal.weight = 10.0f;
    cfg.reward_config.touch.weight = 1.0f;
    cfg.reward_config.velocity_ball_to_goal.weight = 0.5f;
    cfg.reward_config.velocity_player_to_ball.weight = 0.1f;

    GpuEnvSet env_set(cfg);
    const cudaStream_t stream = env_set.stream();
    const uint32_t total_cars = env_set.total_cars();
    const uint32_t num_actions = env_set.num_actions();

    DeviceBuffer<int32_t> d_actions(total_cars);
    DeviceBuffer<curandStatePhilox4_32_10_t> d_action_rng(total_cars);
    launch_init_rng(
        d_action_rng.data(),
        total_cars,
        args.seed ^ 0x9E3779B97F4A7C15ULL,
        stream);

    for (uint32_t w = 0; w < args.warmup_steps; ++w) {
        launch_sample_random_actions(
            d_action_rng.data(),
            d_actions.data(),
            total_cars,
            num_actions,
            stream);
        env_set.step_and_reset(d_actions.data(), args.tick_skip);
    }
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));

    CudaGraphHandle rollout_graph;
    if (args.cuda_graph) {
        cudaGraph_t captured = nullptr;
        GIGALEARN_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            launch_sample_random_actions(
                d_action_rng.data(),
                d_actions.data(),
                total_cars,
                num_actions,
                stream);
            env_set.step_core(d_actions.data(), args.tick_skip, false);
            env_set.reset_masked(nullptr);
        } catch (...) {
            cudaGraph_t aborted = nullptr;
            if (cudaStreamEndCapture(stream, &aborted) == cudaSuccess && aborted != nullptr) {
                cudaGraphDestroy(aborted);
            }
            throw;
        }
        GIGALEARN_CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        rollout_graph.instantiate(captured);
    }

    CudaEventGuard ev_start;
    CudaEventGuard ev_stop;

    GIGALEARN_CUDA_CHECK(cudaEventRecord(ev_start.event, stream));
    const auto t_start = std::chrono::steady_clock::now();

    if (args.cuda_graph) {
        for (uint32_t s = 0; s < args.steps; ++s) {
            rollout_graph.launch(stream);
        }
    } else {
        for (uint32_t s = 0; s < args.steps; ++s) {
            launch_sample_random_actions(
                d_action_rng.data(),
                d_actions.data(),
                total_cars,
                num_actions,
                stream);
            env_set.step_and_reset(d_actions.data(), args.tick_skip);
        }
    }

    GIGALEARN_CUDA_CHECK(cudaEventRecord(ev_stop.event, stream));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t_end = std::chrono::steady_clock::now();

    float gpu_elapsed_ms = 0.0f;
    GIGALEARN_CUDA_CHECK(cudaEventElapsedTime(&gpu_elapsed_ms, ev_start.event, ev_stop.event));

    const double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    const double safe_elapsed_s = (elapsed_s > 0.0) ? elapsed_s : 1e-12;
    const double elapsed_ms = elapsed_s * 1000.0;
    const double ms_per_step = elapsed_ms / static_cast<double>(args.steps);

    const double total_env_steps =
        static_cast<double>(env_set.num_envs()) * static_cast<double>(args.steps);
    const double total_agent_steps =
        total_env_steps * static_cast<double>(env_set.cars_per_env());
    const double total_physics_ticks =
        total_env_steps * static_cast<double>(args.tick_skip);

    const double env_sps = total_env_steps / safe_elapsed_s;
    const double agent_sps = total_agent_steps / safe_elapsed_s;
    const double physics_tps = total_physics_ticks / safe_elapsed_s;

    std::cout << "GigaLearn-CUDA v" << kVersionString
              << " End-to-End GPU Rollout Benchmark (" << team_size << "v" << team_size << ") "
              << (args.cuda_graph ? "(CUDA Graph)" : "(Eager)") << "\n"
              << std::fixed
              << "  Device         : " << device_prop.name
              << " (sm_" << device_prop.major << device_prop.minor << ")\n"
              << "  Config         : num_envs=" << env_set.num_envs()
              << ", cars_per_env=" << env_set.cars_per_env()
              << ", tick_skip=" << args.tick_skip
              << ", obs_dim=" << env_set.obs_dim()
              << ", actions=" << num_actions << "\n"
              << "  Iterations     : warmup=" << args.warmup_steps
              << ", timed_steps=" << args.steps
              << ", seed=" << args.seed << "\n"
              << "  Elapsed        : " << std::setprecision(4) << elapsed_s << " s ("
              << std::setprecision(2) << elapsed_ms << " ms wall, "
              << std::setprecision(2) << gpu_elapsed_ms << " ms GPU, "
              << std::setprecision(4) << ms_per_step << " ms/step)\n"
              << "  Env Steps/s    : " << format_with_commas(env_sps) << "\n"
              << "  Agent Steps/s  : " << format_with_commas(agent_sps) << "\n"
              << "  Physics Ticks/s: " << format_with_commas(physics_tps) << "\n";
}

} // namespace

} // namespace gigalearn_cuda::bench

int main(int argc, char** argv) {
    try {
        const gigalearn_cuda::bench::BenchArgs args =
            gigalearn_cuda::bench::parse_args(argc, argv);
        if (args.show_help) {
            gigalearn_cuda::bench::print_usage(argc > 0 ? argv[0] : nullptr);
            return 0;
        }

        int device_count = 0;
        GIGALEARN_CUDA_CHECK(cudaGetDeviceCount(&device_count));
        if (device_count < 1) {
            throw std::runtime_error("No CUDA device available");
        }

        int current_device = 0;
        GIGALEARN_CUDA_CHECK(cudaGetDevice(&current_device));
        cudaDeviceProp device_prop{};
        GIGALEARN_CUDA_CHECK(cudaGetDeviceProperties(&device_prop, current_device));

        std::vector<uint32_t> team_sizes;
        if (args.team_size.has_value()) {
            team_sizes.push_back(*args.team_size);
        } else {
            team_sizes.push_back(1U);
            team_sizes.push_back(2U);
        }

        for (std::size_t i = 0; i < team_sizes.size(); ++i) {
            if (i > 0) {
                std::cout << "\n";
            }
            gigalearn_cuda::bench::run_benchmark(args, team_sizes[i], device_prop);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Benchmark error: " << ex.what() << "\n";
        return 1;
    }
}
