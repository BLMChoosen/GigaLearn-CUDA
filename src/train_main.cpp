#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/learner.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
    std::optional<std::string> mode;
    bool smoke = false;

    std::optional<uint32_t> num_envs;
    std::optional<int64_t> rollout_steps;
    std::optional<int64_t> total_steps;
    std::optional<int64_t> minibatch_size;
    std::optional<int> epochs;

    std::optional<double> lr;
    std::filesystem::path save_dir;
    std::filesystem::path resume_dir;
    std::optional<std::filesystem::path> config_file;
    std::optional<std::filesystem::path> metrics_file;
    uint64_t save_interval = 50;

    uint32_t tick_skip = 8;
    uint64_t seed = 42ULL;
    std::optional<float> gamma;
    std::optional<float> gae_lambda;
    std::optional<float> clip_coef;
    std::optional<float> ent_coef;
    std::optional<float> vf_coef;
    std::optional<float> max_grad_norm;

    std::optional<int64_t> hidden_dim;
    std::optional<int64_t> layers;
    std::string activation = "tanh";
    std::string optim = "adam";
    std::optional<bool> add_layer_norm;
    bool shared_head = false;

    bool normalize_obs = false;
    bool normalize_rew = false;

    bool use_cuda_graph = false;
    std::string amp_mode = "none";

    bool save_versions = false;
    std::filesystem::path versions_dir;
    std::optional<int64_t> version_every_steps;
    int64_t version_every_updates = 0;
    int max_versions = 16;
    bool self_play = false;
    std::optional<float> self_play_chance;

    bool elo = false;
    int64_t elo_interval = 16;
    uint32_t elo_envs = 64;
    int64_t elo_steps = 128;

    int32_t render_env = -1;
    std::string render_host = "127.0.0.1";
    uint16_t render_port = 9273;
    double render_fps = 15.0;

    std::optional<float> timeout_seconds;
    std::optional<float> no_touch_timeout;
    std::optional<std::string> state_setter;
    std::filesystem::path replay_file;

    std::optional<float> goal_weight;
    std::optional<float> touch_weight;
    std::optional<float> ball_goal_weight;
    std::optional<float> player_ball_weight;

    std::optional<int> rank;
    std::optional<int> local_rank;
    std::optional<int> world_size;
    std::optional<int> device_id;
    std::filesystem::path nccl_id_file;

    int64_t log_interval = 1;
    bool help = false;
};

void print_help(const char* argv0) {
    std::cout
        << "Usage: " << (argv0 ? argv0 : "gigalearn_cuda_train") << " [OPTIONS]\n\n"
        << "Pure-GPU C++20/CUDA/LibTorch PPO trainer over RocketSim-CUDA.\n\n"
        << "Options:\n"
        << "  --mode <1v0|1v1|2v2|3v3>     Match mode (default: 1v1)\n"
        << "  --smoke                      Short automated smoke run (64 envs, T=16, 4096 steps)\n"
        << "  --num-envs <N>               Parallel arenas (default: 64 smoke, else 1024)\n"
        << "  --rollout-steps <T>          Rollout horizon T (default: 16 smoke, else 64)\n"
        << "  --total-steps <S>            Total agent steps (default: 4096 smoke, else 2097152)\n"
        << "  --minibatch-size <M>         Minibatch size (default: 512 smoke, else 16384)\n"
        << "  --epochs <E>                 PPO epochs per update (default: 2 smoke, else 3)\n"
        << "  --lr <LR>                    Policy/critic learning rate (default: 3e-4)\n"
        << "  --save <dir>                 Checkpoint output directory\n"
        << "  --resume <dir>               Checkpoint directory to resume from\n"
        << "  --save-interval <U>          Save checkpoint every U updates when --save is set (default: 50, 0=end only)\n"
        << "  --config <path>              Dynamic JSON config file (supports live hot-reload)\n"
        << "  --metrics-file <path>        Output path for metrics.jsonl telemetry\n"
        << "  --tick-skip <K>              120 Hz physics ticks per step (default: 8)\n"
        << "  --seed <seed>                Shared RNG seed (default: 42)\n"
        << "  --gamma <g>                  Discount factor (default: 0.99)\n"
        << "  --gae-lambda <l>             GAE lambda (default: 0.95)\n"
        << "  --clip-coef <c>              PPO clip coefficient (default: 0.2)\n"
        << "  --ent-coef <e>               Entropy coefficient (default: 0.01)\n"
        << "  --vf-coef <v>                Value loss coefficient (default: 0.5)\n"
        << "  --max-grad-norm <g>          Gradient norm clip threshold (default: 0.5)\n"
        << "  --hidden-dim <H>             Hidden layer width (default: 256)\n"
        << "  --layers, --num-layers <L>   Hidden layers per network (default: 2)\n"
        << "  --activation <act>           relu|leaky_relu|tanh|sigmoid (default: tanh)\n"
        << "  --optim <opt>                adam|adamw (default: adam)\n"
        << "  --layer-norm                 Enable LayerNorm in hidden layers\n"
        << "  --no-layer-norm              Disable LayerNorm in hidden layers (default)\n"
        << "  --shared-head                Enable shared MLP backbone before policy/critic\n"
        << "  --normalize-obs              Enable GPU Welford observation normalization\n"
        << "  --normalize-rew              Enable GPU Welford return standardization\n"
        << "  --cuda-graph                 Enable monolithic 1-step CUDA Graph rollout capture\n"
        << "  --no-cuda-graph              Disable CUDA Graph rollout capture (eager, default)\n"
        << "  --amp <none|fp16|bf16>       Mixed precision Tensor Cores mode (default: none)\n"
        << "  --save-versions              Persist historical policy snapshots to disk\n"
        << "  --versions-dir <dir>         Directory for saved policy versions\n"
        << "  --version-every-steps <S>    Save/add version every S global steps (default: 500000)\n"
        << "  --version-every-updates <U>  Save/add version every U updates (>0 overrides steps)\n"
        << "  --max-versions <M>           Maximum retained historical versions (default: 16)\n"
        << "  --self-play                  Enable self-play against frozen historical policies\n"
        << "  --self-play-chance <P>       Probability of self-play update in [0,1] (default: 0.25)\n"
        << "  --elo                        Enable GPU skill/ELO evaluation against old versions\n"
        << "  --elo-interval <U>           Run ELO matches every U updates (default: 16)\n"
        << "  --elo-envs <N>               Parallel arenas for ELO evaluation (default: 64)\n"
        << "  --elo-steps <S>              Steps per ELO evaluation burst (default: 128)\n"
        << "  --render-env <idx>           Stream single env_idx via UDP to RocketSimVis (-1=off)\n"
        << "  --render-host <ip>           RocketSimVis UDP target host (default: 127.0.0.1)\n"
        << "  --render-port <port>         RocketSimVis UDP target port (default: 9273)\n"
        << "  --render-fps <fps>           RocketSimVis UDP send rate cap in FPS (default: 15.0)\n"
        << "  --timeout-seconds <sec>      Episode timeout in sim seconds (default: 300.0)\n"
        << "  --no-touch-timeout <sec>     No-touch timeout in seconds (0=disabled, default: 0.0)\n"
        << "  --state-setter <mode>        kickoff|fuzzed|random|shot_striker|save_defense|aerial|\n"
        << "                               air_dribble|double_tap|wall_play|replay|weighted\n"
        << "  --replay-file <path>         GLR1 replay binary file for ReplayState/WeightedCurriculum\n"
        << "  --goal-weight <w>            Goal reward weight (default: 10.0)\n"
        << "  --touch-weight <w>           Touch reward weight (default: 1.0)\n"
        << "  --ball-goal-weight <w>       VelocityBallToGoal weight (default: 0.5)\n"
        << "  --player-ball-weight <w>     VelocityPlayerToBall weight (default: 0.1)\n"
        << "  --rank <R>                   Distributed global rank (fallback: env RANK)\n"
        << "  --local-rank <L>             Distributed local rank (fallback: env LOCAL_RANK)\n"
        << "  --world-size <W>             Distributed world size (fallback: env WORLD_SIZE)\n"
        << "  --device-id <D>              CUDA device index (default: local_rank or 0)\n"
        << "  --nccl-id-file <path>        Shared rendezvous file for NCCL unique ID\n"
        << "  --log-interval <U>           Log every U updates (default: 1)\n"
        << "  -h, --help                   Show this help message\n";
}

std::string next_arg(int& i, int argc, char** argv, std::string_view flag) {
    if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for flag: " + std::string(flag));
    }
    return std::string(argv[++i]);
}

int64_t parse_i64(const std::string& val, std::string_view flag) {
    size_t idx = 0;
    const long long parsed = std::stoll(val, &idx, 10);
    if (idx != val.size()) {
        throw std::invalid_argument(
            "Invalid integer for " + std::string(flag) + ": '" + val + "'");
    }
    return static_cast<int64_t>(parsed);
}

uint64_t parse_u64(const std::string& val, std::string_view flag) {
    if (!val.empty() && val[0] == '-') {
        throw std::invalid_argument(
            "Negative unsigned value for " + std::string(flag) + ": '" + val + "'");
    }
    size_t idx = 0;
    const unsigned long long parsed = std::stoull(val, &idx, 10);
    if (idx != val.size()) {
        throw std::invalid_argument(
            "Invalid unsigned integer for " + std::string(flag) + ": '" + val + "'");
    }
    return static_cast<uint64_t>(parsed);
}

double parse_f64(const std::string& val, std::string_view flag) {
    size_t idx = 0;
    const double parsed = std::stod(val, &idx);
    if (idx != val.size()) {
        throw std::invalid_argument(
            "Invalid float for " + std::string(flag) + ": '" + val + "'");
    }
    return parsed;
}

float parse_f32(const std::string& val, std::string_view flag) {
    return static_cast<float>(parse_f64(val, flag));
}

std::optional<int> parse_optional_env_int(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') {
        return std::nullopt;
    }
    const std::string s(raw);
    const int64_t val = parse_i64(s, name);
    return static_cast<int>(val);
}

CliOptions parse_cli(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            opts.help = true;
            return opts;
        } else if (arg == "--smoke") {
            opts.smoke = true;
        } else if (arg == "--mode") {
            opts.mode = next_arg(i, argc, argv, arg);
        } else if (arg == "--num-envs") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1) {
                throw std::invalid_argument("--num-envs must be >= 1");
            }
            opts.num_envs = static_cast<uint32_t>(v);
        } else if (arg == "--rollout-steps") {
            opts.rollout_steps = parse_i64(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--total-steps") {
            opts.total_steps = parse_i64(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--minibatch-size") {
            opts.minibatch_size = parse_i64(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--epochs") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1) {
                throw std::invalid_argument("--epochs must be >= 1");
            }
            opts.epochs = static_cast<int>(v);
        } else if (arg == "--lr") {
            opts.lr = parse_f64(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--save") {
            opts.save_dir = next_arg(i, argc, argv, arg);
            if (opts.save_dir.empty()) {
                throw std::invalid_argument("--save path cannot be empty");
            }
        } else if (arg == "--resume") {
            opts.resume_dir = next_arg(i, argc, argv, arg);
            if (opts.resume_dir.empty()) {
                throw std::invalid_argument("--resume path cannot be empty");
            }
        } else if (arg == "--save-interval") {
            opts.save_interval = parse_u64(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--config") {
            const std::filesystem::path p = next_arg(i, argc, argv, arg);
            if (p.empty()) {
                throw std::invalid_argument("--config path cannot be empty");
            }
            opts.config_file = p;
        } else if (arg == "--metrics-file") {
            const std::filesystem::path p = next_arg(i, argc, argv, arg);
            if (p.empty()) {
                throw std::invalid_argument("--metrics-file path cannot be empty");
            }
            opts.metrics_file = p;
        } else if (arg == "--tick-skip") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1) {
                throw std::invalid_argument("--tick-skip must be >= 1");
            }
            opts.tick_skip = static_cast<uint32_t>(v);
        } else if (arg == "--seed") {
            opts.seed = parse_u64(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--gamma") {
            opts.gamma = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--gae-lambda") {
            opts.gae_lambda = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--clip-coef") {
            opts.clip_coef = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--ent-coef") {
            opts.ent_coef = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--vf-coef") {
            opts.vf_coef = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--max-grad-norm") {
            opts.max_grad_norm = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--hidden-dim") {
            opts.hidden_dim = parse_i64(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--layers" || arg == "--num-layers") {
            opts.layers = parse_i64(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--activation") {
            opts.activation = next_arg(i, argc, argv, arg);
        } else if (arg == "--optim") {
            opts.optim = next_arg(i, argc, argv, arg);
        } else if (arg == "--layer-norm") {
            opts.add_layer_norm = true;
        } else if (arg == "--no-layer-norm") {
            opts.add_layer_norm = false;
        } else if (arg == "--shared-head") {
            opts.shared_head = true;
        } else if (arg == "--normalize-obs") {
            opts.normalize_obs = true;
        } else if (arg == "--normalize-rew") {
            opts.normalize_rew = true;
        } else if (arg == "--cuda-graph") {
            opts.use_cuda_graph = true;
        } else if (arg == "--no-cuda-graph") {
            opts.use_cuda_graph = false;
        } else if (arg == "--amp") {
            opts.amp_mode = next_arg(i, argc, argv, arg);
        } else if (arg == "--save-versions") {
            opts.save_versions = true;
        } else if (arg == "--versions-dir") {
            opts.versions_dir = next_arg(i, argc, argv, arg);
            if (opts.versions_dir.empty()) {
                throw std::invalid_argument("--versions-dir path cannot be empty");
            }
        } else if (arg == "--version-every-steps") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 0) {
                throw std::invalid_argument("--version-every-steps must be >= 0");
            }
            opts.version_every_steps = v;
        } else if (arg == "--version-every-updates") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 0) {
                throw std::invalid_argument("--version-every-updates must be >= 0");
            }
            opts.version_every_updates = v;
        } else if (arg == "--max-versions") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1) {
                throw std::invalid_argument("--max-versions must be >= 1");
            }
            opts.max_versions = static_cast<int>(v);
        } else if (arg == "--self-play") {
            opts.self_play = true;
        } else if (arg == "--self-play-chance") {
            const float p = parse_f32(next_arg(i, argc, argv, arg), arg);
            if (!std::isfinite(p) || p < 0.0f || p > 1.0f) {
                throw std::invalid_argument("--self-play-chance must be in [0, 1]");
            }
            opts.self_play_chance = p;
        } else if (arg == "--elo") {
            opts.elo = true;
        } else if (arg == "--elo-interval") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1) {
                throw std::invalid_argument("--elo-interval must be >= 1");
            }
            opts.elo_interval = v;
        } else if (arg == "--elo-envs") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1) {
                throw std::invalid_argument("--elo-envs must be >= 1");
            }
            opts.elo_envs = static_cast<uint32_t>(v);
        } else if (arg == "--elo-steps") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1) {
                throw std::invalid_argument("--elo-steps must be >= 1");
            }
            opts.elo_steps = v;
        } else if (arg == "--render-env") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < -1) {
                throw std::invalid_argument("--render-env must be >= -1");
            }
            opts.render_env = static_cast<int32_t>(v);
        } else if (arg == "--render-host") {
            opts.render_host = next_arg(i, argc, argv, arg);
            if (opts.render_host.empty()) {
                throw std::invalid_argument("--render-host cannot be empty");
            }
        } else if (arg == "--render-port") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1 || v > 65535) {
                throw std::invalid_argument("--render-port must be in [1, 65535]");
            }
            opts.render_port = static_cast<uint16_t>(v);
        } else if (arg == "--render-fps") {
            const double v = parse_f64(next_arg(i, argc, argv, arg), arg);
            if (!std::isfinite(v) || v < 0.0) {
                throw std::invalid_argument("--render-fps must be finite and >= 0");
            }
            opts.render_fps = v;
        } else if (arg == "--timeout-seconds") {
            opts.timeout_seconds = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--no-touch-timeout") {
            opts.no_touch_timeout = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--state-setter") {
            opts.state_setter = next_arg(i, argc, argv, arg);
        } else if (arg == "--replay-file") {
            opts.replay_file = next_arg(i, argc, argv, arg);
            if (opts.replay_file.empty()) {
                throw std::invalid_argument("--replay-file path cannot be empty");
            }
        } else if (arg == "--goal-weight") {
            opts.goal_weight = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--touch-weight") {
            opts.touch_weight = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--ball-goal-weight") {
            opts.ball_goal_weight = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--player-ball-weight") {
            opts.player_ball_weight = parse_f32(next_arg(i, argc, argv, arg), arg);
        } else if (arg == "--rank") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 0) {
                throw std::invalid_argument("--rank must be >= 0");
            }
            opts.rank = static_cast<int>(v);
        } else if (arg == "--local-rank") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 0) {
                throw std::invalid_argument("--local-rank must be >= 0");
            }
            opts.local_rank = static_cast<int>(v);
        } else if (arg == "--world-size") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 1) {
                throw std::invalid_argument("--world-size must be >= 1");
            }
            opts.world_size = static_cast<int>(v);
        } else if (arg == "--device-id") {
            const int64_t v = parse_i64(next_arg(i, argc, argv, arg), arg);
            if (v < 0) {
                throw std::invalid_argument("--device-id must be >= 0");
            }
            opts.device_id = static_cast<int>(v);
        } else if (arg == "--nccl-id-file") {
            opts.nccl_id_file = next_arg(i, argc, argv, arg);
            if (opts.nccl_id_file.empty()) {
                throw std::invalid_argument("--nccl-id-file path cannot be empty");
            }
        } else if (arg == "--log-interval") {
            opts.log_interval = parse_i64(next_arg(i, argc, argv, arg), arg);
        } else {
            throw std::invalid_argument("Unknown CLI argument: " + std::string(arg));
        }
    }
    return opts;
}

uint32_t cars_per_env_for_mode(std::string_view mode) {
    if (mode == "1v0") {
        return 1U;
    }
    if (mode == "1v1") {
        return 2U;
    }
    if (mode == "2v2") {
        return 4U;
    }
    if (mode == "3v3") {
        return 6U;
    }
    throw std::invalid_argument(
        "Invalid --mode '" + std::string(mode) + "'. Expected one of: 1v0, 1v1, 2v2, 3v3");
}

gigalearn_cuda::ModelActivationType parse_activation(std::string_view act) {
    if (act == "relu") {
        return gigalearn_cuda::ModelActivationType::ReLU;
    }
    if (act == "leaky_relu") {
        return gigalearn_cuda::ModelActivationType::LeakyReLU;
    }
    if (act == "tanh") {
        return gigalearn_cuda::ModelActivationType::Tanh;
    }
    if (act == "sigmoid") {
        return gigalearn_cuda::ModelActivationType::Sigmoid;
    }
    throw std::invalid_argument(
        "Invalid --activation '" + std::string(act) +
        "'. Expected: relu, leaky_relu, tanh, sigmoid");
}

gigalearn_cuda::ModelOptimType parse_optim(std::string_view opt) {
    if (opt == "adam") {
        return gigalearn_cuda::ModelOptimType::Adam;
    }
    if (opt == "adamw") {
        return gigalearn_cuda::ModelOptimType::AdamW;
    }
    throw std::invalid_argument(
        "Invalid --optim '" + std::string(opt) + "'. Expected: adam, adamw");
}

gigalearn_cuda::StateSetterMode parse_state_setter(std::string_view mode) {
    if (mode == "kickoff") {
        return gigalearn_cuda::StateSetterMode::KickoffState;
    }
    if (mode == "fuzzed" || mode == "fuzzed_kickoff") {
        return gigalearn_cuda::StateSetterMode::FuzzedKickoffState;
    }
    if (mode == "random") {
        return gigalearn_cuda::StateSetterMode::RandomState;
    }
    if (mode == "shot_striker") {
        return gigalearn_cuda::StateSetterMode::ShotStrikerState;
    }
    if (mode == "save_defense") {
        return gigalearn_cuda::StateSetterMode::SaveDefenseState;
    }
    if (mode == "aerial") {
        return gigalearn_cuda::StateSetterMode::AerialState;
    }
    if (mode == "air_dribble" || mode == "air_dribble_setup") {
        return gigalearn_cuda::StateSetterMode::AirDribbleSetupState;
    }
    if (mode == "double_tap" || mode == "double_tap_setup") {
        return gigalearn_cuda::StateSetterMode::DoubleTapSetupState;
    }
    if (mode == "wall_play") {
        return gigalearn_cuda::StateSetterMode::WallPlayState;
    }
    if (mode == "replay") {
        return gigalearn_cuda::StateSetterMode::ReplayState;
    }
    if (mode == "weighted" || mode == "weighted_curriculum") {
        return gigalearn_cuda::StateSetterMode::WeightedCurriculum;
    }
    throw std::invalid_argument(
        "Invalid --state-setter '" + std::string(mode) +
        "'. Expected: kickoff, fuzzed, random, shot_striker, save_defense, aerial, "
        "air_dribble, double_tap, wall_play, replay, weighted");
}

gigalearn_cuda::LearnerConfig build_learner_config(const CliOptions& opts) {
    std::optional<gigalearn_cuda::DynamicConfig> dyn_cfg;
    if (opts.config_file.has_value()) {
        dyn_cfg = gigalearn_cuda::load_dynamic_config_file(*opts.config_file);
    }

    const std::string mode = opts.mode.value_or(
        (dyn_cfg && dyn_cfg->structural.mode.has_value()) ? *dyn_cfg->structural.mode : "1v1");
    const uint32_t cars_per_env = cars_per_env_for_mode(mode);

    const uint32_t num_envs = opts.num_envs.value_or(
        opts.smoke ? 64U
                   : ((dyn_cfg && dyn_cfg->structural.num_envs.has_value())
                          ? *dyn_cfg->structural.num_envs
                          : 1024U));
    const int64_t rollout_steps = opts.rollout_steps.value_or(
        opts.smoke ? 16
                   : ((dyn_cfg && dyn_cfg->structural.rollout_steps.has_value())
                          ? *dyn_cfg->structural.rollout_steps
                          : 64));
    const int64_t total_steps = opts.total_steps.value_or(opts.smoke ? 4096 : 2097152);

    const int64_t hidden_dim = opts.hidden_dim.value_or(
        (dyn_cfg && dyn_cfg->structural.hidden_dim.has_value())
            ? *dyn_cfg->structural.hidden_dim
            : 256);
    const int64_t layers = opts.layers.value_or(
        (dyn_cfg && dyn_cfg->structural.num_layers.has_value())
            ? *dyn_cfg->structural.num_layers
            : 2);
    const bool add_layer_norm = opts.add_layer_norm.value_or(
        (dyn_cfg && dyn_cfg->structural.layer_norm.has_value())
            ? *dyn_cfg->structural.layer_norm
            : false);

    if (hidden_dim <= 0) {
        throw std::invalid_argument("--hidden-dim must be > 0");
    }
    if (layers <= 0) {
        throw std::invalid_argument("--layers / --num-layers must be > 0");
    }

    const int rank = opts.rank.value_or(parse_optional_env_int("RANK").value_or(0));
    const int world_size = opts.world_size.value_or(parse_optional_env_int("WORLD_SIZE").value_or(1));
    const std::optional<int> env_local_rank = parse_optional_env_int("LOCAL_RANK");
    const int local_rank = opts.local_rank.value_or(
        env_local_rank.value_or(opts.device_id.value_or(0)));
    const int device_id = opts.device_id.value_or(local_rank);

    gigalearn_cuda::LearnerConfig cfg{};
    cfg.mode = mode;
    cfg.total_steps = total_steps;
    cfg.device_id = device_id;
    cfg.shared_seed = opts.seed;
    cfg.distributed_config.rank = rank;
    cfg.distributed_config.local_rank = local_rank;
    cfg.distributed_config.world_size = world_size;
    cfg.distributed_config.nccl_id_file = opts.nccl_id_file;

    cfg.normalize_obs = opts.normalize_obs;
    cfg.normalize_rewards = opts.normalize_rew;
    cfg.trunc_bootstrap = true;
    cfg.use_cuda_graph = opts.use_cuda_graph;
    cfg.save_path = opts.save_dir;
    cfg.resume_path = opts.resume_dir;
    cfg.save_interval_updates = opts.save_interval;
    if (opts.config_file.has_value()) {
        cfg.config_path = *opts.config_file;
    }
    if (opts.metrics_file.has_value()) {
        cfg.metrics_path = *opts.metrics_file;
    } else if (!opts.save_dir.empty()) {
        cfg.metrics_path = opts.save_dir / "metrics.jsonl";
    }
    cfg.log_interval_updates = opts.log_interval;

    cfg.policy_versions.save_versions = opts.save_versions;
    cfg.policy_versions.versions_dir = opts.versions_dir;
    cfg.policy_versions.steps_per_version = opts.version_every_steps.value_or(500'000);
    cfg.policy_versions.updates_per_version = opts.version_every_updates;
    cfg.policy_versions.max_old_versions = opts.max_versions;
    cfg.policy_versions.train_against_old = opts.self_play;
    cfg.policy_versions.train_against_old_chance = opts.self_play_chance.value_or(0.25f);
    cfg.policy_versions.skill.enabled = opts.elo;
    cfg.policy_versions.skill.update_interval = opts.elo_interval;
    cfg.policy_versions.skill.num_envs = opts.elo_envs;
    cfg.policy_versions.skill.eval_steps = opts.elo_steps;

    cfg.render_env_idx = opts.render_env;
    cfg.render_config.host = opts.render_host;
    cfg.render_config.port = opts.render_port;
    cfg.render_fps = opts.render_fps;

    cfg.env_config.num_envs = num_envs;
    cfg.env_config.cars_per_env = cars_per_env;
    cfg.env_config.default_tick_skip = opts.tick_skip;
    cfg.env_config.seed = opts.seed + static_cast<uint64_t>(rank) * 1000ULL;
    cfg.env_config.device_id = device_id;
    cfg.env_config.replay_path = opts.replay_file;
    cfg.env_config.state_setter_mode = opts.state_setter.has_value()
        ? parse_state_setter(*opts.state_setter)
        : (dyn_cfg ? gigalearn_cuda::StateSetterMode::WeightedCurriculum
                   : gigalearn_cuda::StateSetterMode::KickoffState);
    cfg.force_state_setter_mode = opts.state_setter.has_value();

    cfg.env_config.terminal_config.use_goal_score = true;
    const float timeout_sec = opts.timeout_seconds.value_or(300.0f);
    const float no_touch_sec = opts.no_touch_timeout.value_or(0.0f);
    cfg.env_config.terminal_config.use_timeout = (timeout_sec > 0.0f);
    cfg.env_config.terminal_config.timeout_seconds = timeout_sec;
    cfg.env_config.terminal_config.use_no_touch = (no_touch_sec > 0.0f);
    cfg.env_config.terminal_config.no_touch_max_time = no_touch_sec;

    cfg.env_config.reward_config.goal.weight = opts.goal_weight.value_or(10.0f);
    cfg.env_config.reward_config.touch.weight = opts.touch_weight.value_or(1.0f);
    cfg.env_config.reward_config.velocity_ball_to_goal.weight = opts.ball_goal_weight.value_or(0.5f);
    cfg.env_config.reward_config.velocity_player_to_ball.weight = opts.player_ball_weight.value_or(0.1f);

    const int64_t default_mb = opts.smoke ? 512 : 16384;
    const int default_epochs = opts.smoke ? 2 : 3;

    cfg.ppo.rollout_steps = rollout_steps;
    cfg.ppo.minibatch_size = opts.minibatch_size.value_or(default_mb);
    cfg.ppo.epochs = opts.epochs.value_or(default_epochs);
    cfg.ppo.policy_lr = opts.lr.value_or(3e-4);
    cfg.ppo.critic_lr = opts.lr.value_or(3e-4);
    cfg.ppo.gamma = opts.gamma.value_or(0.99f);
    cfg.ppo.gae_lambda = opts.gae_lambda.value_or(0.95f);
    cfg.ppo.clip_coef = opts.clip_coef.value_or(0.2f);
    cfg.ppo.ent_coef = opts.ent_coef.value_or(0.01f);
    cfg.ppo.vf_coef = opts.vf_coef.value_or(0.5f);
    cfg.ppo.max_grad_norm = opts.max_grad_norm.value_or(0.5f);
    cfg.ppo.amp_mode = gigalearn_cuda::parse_amp_mode(opts.amp_mode);
    if (cfg.normalize_rewards) {
        cfg.ppo.reward_clip_range = 10.0f;
    }

    // Apply --config DynamicConfig first, then re-apply any explicit CLI overrides on top.
    if (dyn_cfg) {
        cfg.env_config.mutator_weights = gigalearn_cuda::to_mutator_weights(*dyn_cfg);
        cfg.env_config.replay_bucket_weights = gigalearn_cuda::to_replay_bucket_weights(*dyn_cfg);
        gigalearn_cuda::apply_dynamic_config(
            *dyn_cfg, cfg.env_config.reward_config, cfg.env_config.terminal_config);

        cfg.ppo.policy_lr = opts.lr.value_or(dyn_cfg->ppo.lr);
        cfg.ppo.critic_lr = opts.lr.value_or(dyn_cfg->ppo.lr);
        cfg.ppo.ent_coef = opts.ent_coef.value_or(dyn_cfg->ppo.ent_coef);
        cfg.ppo.gamma = opts.gamma.value_or(dyn_cfg->ppo.gamma);
        cfg.ppo.gae_lambda = opts.gae_lambda.value_or(dyn_cfg->ppo.gae_lambda);
        cfg.ppo.clip_coef = opts.clip_coef.value_or(dyn_cfg->ppo.clip_range);
        cfg.ppo.epochs = opts.epochs.value_or(opts.smoke ? default_epochs : dyn_cfg->ppo.epochs);
        cfg.ppo.minibatch_size = opts.minibatch_size.value_or(
            opts.smoke ? default_mb : dyn_cfg->ppo.minibatch_size);
        cfg.ppo.vf_coef = opts.vf_coef.value_or(dyn_cfg->ppo.vf_coef);
        cfg.ppo.max_grad_norm = opts.max_grad_norm.value_or(dyn_cfg->ppo.max_grad_norm);

        cfg.policy_versions.train_against_old_chance =
            opts.self_play_chance.value_or(dyn_cfg->self_play.chance);
        cfg.policy_versions.steps_per_version =
            opts.version_every_steps.value_or(dyn_cfg->self_play.snapshot_interval);

        if (opts.timeout_seconds.has_value()) {
            cfg.env_config.terminal_config.use_timeout = (*opts.timeout_seconds > 0.0f);
            cfg.env_config.terminal_config.timeout_seconds = *opts.timeout_seconds;
        }
        if (opts.no_touch_timeout.has_value()) {
            cfg.env_config.terminal_config.use_no_touch = (*opts.no_touch_timeout > 0.0f);
            cfg.env_config.terminal_config.no_touch_max_time = *opts.no_touch_timeout;
        }
        if (opts.goal_weight.has_value()) {
            cfg.env_config.reward_config.goal.weight = *opts.goal_weight;
        }
        if (opts.touch_weight.has_value()) {
            cfg.env_config.reward_config.touch.weight = *opts.touch_weight;
        }
        if (opts.ball_goal_weight.has_value()) {
            cfg.env_config.reward_config.velocity_ball_to_goal.weight = *opts.ball_goal_weight;
        }
        if (opts.player_ball_weight.has_value()) {
            cfg.env_config.reward_config.velocity_player_to_ball.weight = *opts.player_ball_weight;
        }

        cfg.config_applied_on_init = true;
        cfg.initial_config_version = dyn_cfg->version;
    }

    const auto act_type = parse_activation(opts.activation);
    const auto optim_type = parse_optim(opts.optim);
    const std::vector<int64_t> layer_sizes(
        static_cast<size_t>(layers), hidden_dim);

    gigalearn_cuda::PartialModelConfig net_cfg{};
    net_cfg.layer_sizes = layer_sizes;
    net_cfg.activation_type = act_type;
    net_cfg.optim_type = optim_type;
    net_cfg.init_type = gigalearn_cuda::ModelInitType::Orthogonal;
    net_cfg.add_layer_norm = add_layer_norm;
    net_cfg.add_output_layer = true;
    net_cfg.adam_eps = 1e-5;

    cfg.ppo.policy = net_cfg;
    cfg.ppo.critic = net_cfg;
    if (opts.shared_head) {
        cfg.ppo.shared_head = net_cfg;
        cfg.ppo.shared_head.add_output_layer = false;
    }

    return cfg;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const CliOptions opts = parse_cli(argc, argv);
        if (opts.help) {
            print_help(argc > 0 ? argv[0] : nullptr);
            return EXIT_SUCCESS;
        }

        const gigalearn_cuda::LearnerConfig cfg = build_learner_config(opts);
        gigalearn_cuda::Learner learner(cfg);
        const gigalearn_cuda::TrainSummary summary = learner.run();

        if (learner.distributed().rank() == 0) {
            std::cout << "Done | updates=" << summary.updates
                      << " | global_steps=" << summary.global_steps
                      << " | total_touches=" << summary.total_touches
                      << " | total_goals=" << summary.total_goals
                      << " | last_sps_train=" << static_cast<long long>(summary.sps_train)
                      << " | last_mean_reward=" << summary.mean_reward
                      << " | ev=" << summary.explained_variance
                      << " | config_v=" << summary.active_config_version;
            if (cfg.ppo.amp_mode == gigalearn_cuda::AmpMode::Fp16) {
                std::cout << " | amp_scale=" << summary.amp_scale
                          << " | amp_overflow_skips=" << summary.amp_overflow_skips;
            }
            if (summary.has_elo) {
                std::cout << " | elo=" << summary.elo_rating;
                if (summary.win_rate >= 0.0f) {
                    std::cout << " | win_rate=" << (summary.win_rate * 100.0f) << "%";
                } else {
                    std::cout << " | win_rate=n/a";
                }
            }
            std::cout << '\n';
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
