#include "gigalearn_cuda/policy_version_manager.hpp"

#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/obs_builder.cuh"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace gigalearn_cuda {
namespace {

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

class JsonCursor {
public:
    explicit JsonCursor(std::string_view sv) : sv_(sv) {}

    void skip_ws() {
        while (pos_ < sv_.size() &&
               std::isspace(static_cast<unsigned char>(sv_[pos_]))) {
            ++pos_;
        }
    }

    char peek() {
        skip_ws();
        if (pos_ >= sv_.size()) {
            throw std::runtime_error("Unexpected end of JSON");
        }
        return sv_[pos_];
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= sv_.size() || sv_[pos_] != c) {
            throw std::runtime_error(std::string("Expected '") + c + "' in JSON");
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
                    throw std::runtime_error("Invalid escape in JSON string");
                }
                out.push_back(sv_[pos_++]);
            } else {
                out.push_back(ch);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    double parse_double() {
        skip_ws();
        const size_t start = pos_;
        while (pos_ < sv_.size()) {
            const char ch = sv_[pos_];
            if (std::isdigit(static_cast<unsigned char>(ch)) || ch == '-' ||
                ch == '+' || ch == '.' || ch == 'e' || ch == 'E') {
                ++pos_;
            } else {
                break;
            }
        }
        if (pos_ == start) {
            throw std::runtime_error("Invalid number token in JSON");
        }
        return std::stod(std::string(sv_.substr(start, pos_ - start)));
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
            throw std::runtime_error("Invalid integer token in JSON");
        }
        return std::stoll(std::string(sv_.substr(start, pos_ - start)));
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

bool try_parse_nonneg_int64(const std::string& s, int64_t& out_val) {
    if (s.empty()) {
        return false;
    }
    for (char ch : s) {
        if (!std::isdigit(static_cast<unsigned char>(ch))) {
            return false;
        }
    }
    try {
        size_t idx = 0;
        const long long parsed = std::stoll(s, &idx, 10);
        if (idx != s.size() || parsed < 0) {
            return false;
        }
        out_val = static_cast<int64_t>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

std::string format_mode_name(uint32_t cars_per_env) {
    if (cars_per_env >= 2 && (cars_per_env % 2U) == 0U) {
        const uint32_t per_team = cars_per_env / 2U;
        return std::to_string(per_team) + "v" + std::to_string(per_team);
    }
    return std::to_string(cars_per_env) + "v0";
}

void validate_guard_eval_config_impl(const GuardEvalConfig& cfg, uint32_t cars_per_env) {
    if (!cfg.enabled) {
        return;
    }
    if (cars_per_env < 2U || (cars_per_env % 2U) != 0U) {
        throw std::invalid_argument(
            "GuardEvalConfig requires even cars_per_env >= 2 (1v1/2v2/3v3)");
    }
    if (cfg.interval_updates < 1) {
        throw std::invalid_argument(
            "GuardEvalConfig::interval_updates must be >= 1");
    }
    if (cfg.episodes < 1U) {
        throw std::invalid_argument("GuardEvalConfig::episodes must be >= 1");
    }
    if (cfg.num_envs < 1U) {
        throw std::invalid_argument("GuardEvalConfig::num_envs must be >= 1");
    }
    if (!std::isfinite(cfg.step_timeout_seconds) || cfg.step_timeout_seconds <= 0.0f) {
        throw std::invalid_argument(
            "GuardEvalConfig::step_timeout_seconds must be finite and > 0");
    }
    auto check_weight = [](float w, const char* name) {
        if (!std::isfinite(w) || w < 0.0f) {
            throw std::invalid_argument(
                std::string("GuardEvalConfig::") + name +
                " must be finite and >= 0");
        }
    };
    check_weight(cfg.freestyle_weight_air_dribble, "freestyle_weight_air_dribble");
    check_weight(cfg.freestyle_weight_flip_reset, "freestyle_weight_flip_reset");
    check_weight(cfg.freestyle_weight_double_tap, "freestyle_weight_double_tap");
    check_weight(cfg.freestyle_weight_musty, "freestyle_weight_musty");
    check_weight(cfg.freestyle_mechanical_goal_bonus, "freestyle_mechanical_goal_bonus");
    switch (cfg.anchor) {
    case GuardEvalConfig::Anchor::Initial:
    case GuardEvalConfig::Anchor::Best:
    case GuardEvalConfig::Anchor::Checkpoint:
        break;
    default:
        throw std::invalid_argument("GuardEvalConfig::anchor has invalid value");
    }
}

void validate_manager_config(
    const PolicyVersionConfig& cfg,
    const GpuEnvSetConfig& env_cfg)
{
    if (cfg.max_old_versions <= 0) {
        throw std::invalid_argument("PolicyVersionConfig::max_old_versions must be > 0");
    }
    if (cfg.steps_per_version < 0) {
        throw std::invalid_argument("PolicyVersionConfig::steps_per_version must be >= 0");
    }
    if (cfg.updates_per_version < 0) {
        throw std::invalid_argument("PolicyVersionConfig::updates_per_version must be >= 0");
    }
    if ((cfg.save_versions || cfg.train_against_old || cfg.skill.enabled) &&
        cfg.updates_per_version == 0 && cfg.steps_per_version == 0) {
        throw std::invalid_argument(
            "PolicyVersionConfig requires steps_per_version > 0 or updates_per_version > 0");
    }
    if (!std::isfinite(cfg.train_against_old_chance) ||
        cfg.train_against_old_chance < 0.0f ||
        cfg.train_against_old_chance > 1.0f) {
        throw std::invalid_argument(
            "PolicyVersionConfig::train_against_old_chance must be in [0, 1]");
    }
    if (cfg.train_against_old || cfg.skill.enabled) {
        if (env_cfg.cars_per_env < 2U || (env_cfg.cars_per_env % 2U) != 0U) {
            throw std::invalid_argument(
                "Self-play and skill tracking require even cars_per_env >= 2 (1v1/2v2/3v3)");
        }
    }
    if (cfg.skill.enabled) {
        if (cfg.skill.num_envs == 0U) {
            throw std::invalid_argument("SkillTrackerConfig::num_envs must be > 0");
        }
        if (cfg.skill.eval_steps <= 0) {
            throw std::invalid_argument("SkillTrackerConfig::eval_steps must be > 0");
        }
        if (cfg.skill.update_interval <= 0) {
            throw std::invalid_argument("SkillTrackerConfig::update_interval must be > 0");
        }
        if (!std::isfinite(cfg.skill.rating_inc) || cfg.skill.rating_inc <= 0.0f) {
            throw std::invalid_argument("SkillTrackerConfig::rating_inc must be finite and > 0");
        }
        if (!std::isfinite(cfg.skill.initial_rating)) {
            throw std::invalid_argument("SkillTrackerConfig::initial_rating must be finite");
        }
    }
    validate_guard_eval_config_impl(cfg.guard_eval, env_cfg.cars_per_env);
}

struct ModelTrainStateGuard {
    Model* shared = nullptr;
    Model* policy = nullptr;
    bool shared_was_training = false;
    bool policy_was_training = false;

    explicit ModelTrainStateGuard(ModelSet& models) {
        shared = models.get("shared_head");
        policy = models.get("policy");
        if (shared != nullptr) {
            shared_was_training = shared->is_training();
            shared->train(false);
        }
        if (policy != nullptr) {
            policy_was_training = policy->is_training();
            policy->train(false);
        }
    }

    ~ModelTrainStateGuard() {
        if (shared != nullptr) {
            shared->train(shared_was_training);
        }
        if (policy != nullptr) {
            policy->train(policy_was_training);
        }
    }
};

} // namespace

void validate_guard_eval_config(const GuardEvalConfig& cfg, uint32_t cars_per_env) {
    validate_guard_eval_config_impl(cfg, cars_per_env);
}

float& SkillRating::get_rating(const std::string& mode, float default_rating) {
    auto [it, inserted] = data.emplace(mode, default_rating);
    (void)inserted;
    return it->second;
}

float SkillRating::get_rating_or(const std::string& mode, float default_rating) const {
    const auto it = data.find(mode);
    return (it == data.end()) ? default_rating : it->second;
}

std::string SkillRating::to_json() const {
    std::ostringstream oss;
    oss << std::setprecision(9);
    oss << "{";
    bool first = true;
    for (const auto& [mode, rating] : data) {
        if (!first) {
            oss << ", ";
        }
        first = false;
        const float safe_val = std::isfinite(rating) ? rating : 0.0f;
        oss << "\"" << json_escape(mode) << "\": " << safe_val;
    }
    oss << "}";
    return oss.str();
}

void SkillRating::from_json(const std::string& json_str) {
    JsonCursor cur(json_str);
    std::map<std::string, float> parsed;
    cur.expect('{');
    if (cur.peek() != '}') {
        while (true) {
            const std::string key = cur.parse_string();
            cur.expect(':');
            const double val = cur.parse_double();
            if (!std::isfinite(val)) {
                throw std::runtime_error("SkillRating::from_json: non-finite rating value");
            }
            parsed[key] = static_cast<float>(val);
            if (cur.peek() == ',') {
                cur.expect(',');
            } else {
                break;
            }
        }
    }
    cur.expect('}');
    data = std::move(parsed);
}

PolicyVersionManager::PolicyVersionManager(
    PolicyVersionConfig config,
    GpuEnvSetConfig base_env_config,
    int64_t obs_dim,
    int64_t num_actions,
    torch::Device device)
    : config_(std::move(config))
    , base_env_config_(base_env_config)
    , obs_dim_(obs_dim)
    , num_actions_(num_actions)
    , device_(normalize_cuda_device(device))
    , rng_(base_env_config.seed ^ 0xA5A5A5A55A5A5A5AULL)
{
    if (obs_dim_ <= 0) {
        throw std::invalid_argument("PolicyVersionManager: obs_dim must be > 0");
    }
    if (num_actions_ <= 0) {
        throw std::invalid_argument("PolicyVersionManager: num_actions must be > 0");
    }
    validate_manager_config(config_, base_env_config_);
    base_env_config_.device_id = device_.index();

    if (config_.save_versions && config_.versions_dir.empty()) {
        config_.versions_dir = std::filesystem::path("checkpoints") / "policy_versions";
    }
    if (config_.save_versions && !config_.versions_dir.empty()) {
        std::filesystem::create_directories(config_.versions_dir);
    }

    last_skill_result_.elo_rating = config_.skill.initial_rating;
}

PolicyVersionManager::PolicyVersionManager(
    PolicyVersionConfig config,
    GpuEnvSetConfig base_env_config,
    torch::Device device)
    : PolicyVersionManager(
          std::move(config),
          base_env_config,
          static_cast<int64_t>(
              compute_obs_dim(base_env_config.cars_per_env, base_env_config.obs_config)),
          static_cast<int64_t>(constants::NUM_DISCRETE_ACTIONS),
          device)
{}

PolicyVersionManager::~PolicyVersionManager() noexcept {
    // ADR-003 strict teardown order:
    // 1. Destroy all frozen PolicyVersion/guard-anchor models and scratch tensors first.
    guard_actions_i32_.reset();
    guard_norm_obs_.reset();
    guard_cur_indices_.reset();
    guard_anc_indices_.reset();
    guard_anchor_models_.reset();
    versions_.clear();
    skill_actions_i32_.reset();
    skill_norm_obs_.reset();
    skill_new_goals_acc_.reset();
    skill_old_goals_acc_.reset();

    // 2. Destroy TorchEnvViews before draining streams and flushing allocator cache.
    guard_env_view_.reset();
    skill_env_view_.reset();

    // 3. Synchronize streams, empty LibTorch caching allocator, then destroy GpuEnvSets.
    if (guard_env_set_) {
        (void)cudaStreamSynchronize(guard_env_set_->stream());
    }
    if (skill_env_set_) {
        (void)cudaStreamSynchronize(skill_env_set_->stream());
    }
    c10::cuda::CUDACachingAllocator::emptyCache();
    guard_env_set_.reset();
    skill_env_set_.reset();
}

std::unique_ptr<ModelSet> PolicyVersionManager::clone_policy_models(
    const ModelSet& source,
    torch::Device device)
{
    const torch::Device norm_dev = normalize_cuda_device(device);
    c10::cuda::CUDAGuard device_guard(norm_dev.index());

    const Model* src_policy = source.get("policy");
    if (src_policy == nullptr) {
        throw std::invalid_argument(
            "PolicyVersionManager::clone_policy_models: source ModelSet missing 'policy'");
    }

    auto dst = std::make_unique<ModelSet>();
    if (const Model* src_shared = source.get("shared_head")) {
        dst->add(std::make_unique<Model>("shared_head", src_shared->config(), norm_dev));
    }
    dst->add(std::make_unique<Model>("policy", src_policy->config(), norm_dev));

    copy_policy_weights(source, *dst);

    {
        torch::NoGradGuard no_grad;
        for (auto& param : dst->all_parameters()) {
            param.requires_grad_(false);
        }
    }
    dst->set_train(false);
    return dst;
}

void PolicyVersionManager::copy_policy_weights(const ModelSet& src, ModelSet& dst) {
    torch::NoGradGuard no_grad;

    const Model* src_policy = src.get("policy");
    Model* dst_policy = dst.get("policy");
    if (src_policy == nullptr || dst_policy == nullptr) {
        throw std::invalid_argument(
            "PolicyVersionManager::copy_policy_weights: both ModelSets must contain 'policy'");
    }
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (dst_policy->device().is_cuda()) {
        cuda_guard.emplace(dst_policy->device().index());
    }

    const Model* src_shared = src.get("shared_head");
    Model* dst_shared = dst.get("shared_head");
    if ((src_shared == nullptr) != (dst_shared == nullptr)) {
        throw std::invalid_argument(
            "PolicyVersionManager::copy_policy_weights: 'shared_head' presence mismatch");
    }

    auto copy_model_params = [](const Model& s, Model& d) {
        const auto src_params = s.parameters(/*recurse=*/true);
        auto dst_params = d.parameters(/*recurse=*/true);
        if (src_params.size() != dst_params.size()) {
            throw std::invalid_argument(
                "PolicyVersionManager::copy_policy_weights: parameter count mismatch for '" +
                s.name() + "'");
        }
        for (size_t i = 0; i < src_params.size(); ++i) {
            if (src_params[i].sizes() != dst_params[i].sizes()) {
                throw std::invalid_argument(
                    "PolicyVersionManager::copy_policy_weights: parameter shape mismatch for '" +
                    s.name() + "'");
            }
            dst_params[i].copy_(src_params[i], /*non_blocking=*/true);
        }
    };

    if (src_shared != nullptr && dst_shared != nullptr) {
        copy_model_params(*src_shared, *dst_shared);
    }
    copy_model_params(*src_policy, *dst_policy);
}

std::pair<torch::Tensor, torch::Tensor> PolicyVersionManager::infer_policy_actions(
    ModelSet& models,
    const torch::Tensor& obs,
    const torch::Tensor& action_masks,
    bool deterministic,
    float temperature)
{
    torch::NoGradGuard no_grad;

    torch::Tensor features = obs;
    if (Model* shared = models.get("shared_head")) {
        features = shared->forward(features);
    }
    Model* policy = models.get("policy");
    if (policy == nullptr) {
        throw std::invalid_argument(
            "PolicyVersionManager::infer_policy_actions: ModelSet missing 'policy'");
    }
    torch::Tensor logits = policy->forward(features).to(torch::kFloat32);
    return sample_masked_actions(logits, action_masks, deterministic, temperature);
}

void PolicyVersionManager::sort_and_prune_versions() {
    std::sort(
        versions_.begin(),
        versions_.end(),
        [](const PolicyVersion& a, const PolicyVersion& b) {
            if (a.global_steps != b.global_steps) {
                return a.global_steps < b.global_steps;
            }
            return a.update < b.update;
        });

    while (static_cast<int>(versions_.size()) > config_.max_old_versions) {
        versions_.erase(versions_.begin());
    }
}

PolicyVersion& PolicyVersionManager::add_version(
    const ModelSet& source,
    int64_t global_steps,
    int64_t update)
{
    if (global_steps < 0) {
        throw std::invalid_argument("PolicyVersionManager::add_version: global_steps must be >= 0");
    }
    c10::cuda::CUDAGuard device_guard(device_.index());

    auto cloned = clone_policy_models(source, device_);

    auto existing = std::find_if(
        versions_.begin(),
        versions_.end(),
        [global_steps](const PolicyVersion& v) { return v.global_steps == global_steps; });

    if (existing != versions_.end()) {
        existing->update = update;
        existing->models = std::move(cloned);
        existing->ratings = cur_ratings_;
    } else {
        PolicyVersion ver{};
        ver.global_steps = global_steps;
        ver.update = update;
        ver.models = std::move(cloned);
        ver.ratings = cur_ratings_;
        versions_.push_back(std::move(ver));
    }

    sort_and_prune_versions();

    auto it = std::find_if(
        versions_.begin(),
        versions_.end(),
        [global_steps](const PolicyVersion& v) { return v.global_steps == global_steps; });
    if (it == versions_.end()) {
        return versions_.back();
    }
    return *it;
}

void PolicyVersionManager::save_versions() const {
    if (config_.versions_dir.empty()) {
        throw std::runtime_error(
            "PolicyVersionManager::save_versions: versions_dir is empty");
    }

    std::filesystem::create_directories(config_.versions_dir);

    std::unordered_set<int64_t> active_steps;
    active_steps.reserve(versions_.size());
    for (const auto& v : versions_) {
        active_steps.insert(v.global_steps);
    }

    for (const auto& entry : std::filesystem::directory_iterator(config_.versions_dir)) {
        if (!entry.is_directory()) {
            continue;
        }
        int64_t saved_steps = -1;
        if (!try_parse_nonneg_int64(entry.path().filename().string(), saved_steps)) {
            continue;
        }
        if (active_steps.find(saved_steps) == active_steps.end()) {
            std::filesystem::remove_all(entry.path());
        }
    }

    for (const auto& version : versions_) {
        if (!version.models) {
            continue;
        }
        const std::filesystem::path ver_dir =
            config_.versions_dir / std::to_string(version.global_steps);
        std::filesystem::create_directories(ver_dir);

        if (!std::filesystem::exists(ver_dir / "POLICY.pt")) {
            version.models->save(ver_dir, /*save_optims=*/false);
        }

        const std::filesystem::path stats_path = ver_dir / "STATS.json";
        std::ofstream ofs(stats_path, std::ios::binary | std::ios::trunc);
        if (!ofs.good()) {
            throw std::runtime_error(
                "PolicyVersionManager::save_versions: failed to open " + stats_path.string());
        }
        ofs << "{\n"
            << "  \"global_steps\": " << version.global_steps << ",\n"
            << "  \"update\": " << version.update << ",\n"
            << "  \"skill_ratings\": " << version.ratings.to_json() << "\n"
            << "}\n";
        if (!ofs.good()) {
            throw std::runtime_error(
                "PolicyVersionManager::save_versions: failed writing " + stats_path.string());
        }
    }
}

std::size_t PolicyVersionManager::load_versions(
    const ModelSet& template_models,
    int64_t cur_global_steps)
{
    versions_.clear();

    if (config_.versions_dir.empty() || !std::filesystem::exists(config_.versions_dir)) {
        return 0;
    }
    if (!std::filesystem::is_directory(config_.versions_dir)) {
        throw std::runtime_error(
            "PolicyVersionManager::load_versions: versions_dir is not a directory: " +
            config_.versions_dir.string());
    }

    std::vector<int64_t> saved_steps_list;
    for (const auto& entry : std::filesystem::directory_iterator(config_.versions_dir)) {
        if (!entry.is_directory()) {
            continue;
        }
        int64_t saved_steps = -1;
        if (try_parse_nonneg_int64(entry.path().filename().string(), saved_steps)) {
            if (cur_global_steps >= 0 && saved_steps > cur_global_steps) {
                throw std::runtime_error(
                    "PolicyVersionManager::load_versions: saved policy version (" +
                    std::to_string(saved_steps) + ") is newer than current global_steps (" +
                    std::to_string(cur_global_steps) + ")");
            }
            saved_steps_list.push_back(saved_steps);
        }
    }

    std::sort(saved_steps_list.begin(), saved_steps_list.end());
    if (static_cast<int>(saved_steps_list.size()) > config_.max_old_versions) {
        const auto drop = static_cast<std::ptrdiff_t>(
            saved_steps_list.size() - static_cast<size_t>(config_.max_old_versions));
        saved_steps_list.erase(saved_steps_list.begin(), saved_steps_list.begin() + drop);
    }

    c10::cuda::CUDAGuard device_guard(device_.index());

    for (int64_t saved_steps : saved_steps_list) {
        const std::filesystem::path ver_dir =
            config_.versions_dir / std::to_string(saved_steps);

        PolicyVersion ver{};
        ver.global_steps = saved_steps;
        ver.models = clone_policy_models(template_models, device_);
        ver.models->load(ver_dir, /*allow_missing=*/false, /*load_optims=*/false);
        {
            torch::NoGradGuard no_grad;
            for (auto& param : ver.models->all_parameters()) {
                param.requires_grad_(false);
            }
        }
        ver.models->set_train(false);

        const std::filesystem::path stats_path = ver_dir / "STATS.json";
        std::ifstream ifs(stats_path, std::ios::binary);
        if (!ifs.good()) {
            throw std::runtime_error(
                "PolicyVersionManager::load_versions: missing STATS.json at " +
                stats_path.string());
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string stats_content = oss.str();

        JsonCursor cur(stats_content);
        cur.expect('{');
        if (cur.peek() != '}') {
            while (true) {
                const std::string key = cur.parse_string();
                cur.expect(':');
                if (key == "update") {
                    ver.update = cur.parse_int64();
                } else if (key == "global_steps") {
                    (void)cur.parse_int64();
                } else if (key == "skill_ratings") {
                    cur.skip_ws();
                    std::string ratings_obj_str;
                    // Parse nested JSON object by slicing braces or parsing inline
                    cur.expect('{');
                    if (cur.peek() != '}') {
                        while (true) {
                            const std::string mode_k = cur.parse_string();
                            cur.expect(':');
                            const double rating_v = cur.parse_double();
                            if (!std::isfinite(rating_v)) {
                                throw std::runtime_error(
                                    "PolicyVersionManager::load_versions: non-finite rating in STATS.json");
                            }
                            ver.ratings.data[mode_k] = static_cast<float>(rating_v);
                            if (cur.peek() == ',') {
                                cur.expect(',');
                            } else {
                                break;
                            }
                        }
                    }
                    cur.expect('}');
                } else {
                    cur.skip_value();
                }
                if (cur.peek() == ',') {
                    cur.expect(',');
                } else {
                    break;
                }
            }
        }
        cur.expect('}');

        versions_.push_back(std::move(ver));
    }

    return versions_.size();
}

const PolicyVersion* PolicyVersionManager::select_opponent() const {
    return select_opponent(rng_);
}

const PolicyVersion* PolicyVersionManager::select_opponent(std::mt19937_64& rng) const {
    if (versions_.empty()) {
        return nullptr;
    }
    std::uniform_int_distribution<std::size_t> dist(0, versions_.size() - 1);
    return &versions_[dist(rng)];
}

bool PolicyVersionManager::select_opponent_and_copy(ModelSet& dst) const {
    return select_opponent_and_copy(dst, rng_);
}

bool PolicyVersionManager::select_opponent_and_copy(ModelSet& dst, uint64_t seed) const {
    std::mt19937_64 local_rng(seed);
    return select_opponent_and_copy(dst, local_rng);
}

bool PolicyVersionManager::select_opponent_and_copy(ModelSet& dst, std::mt19937_64& rng) const {
    const PolicyVersion* opponent = select_opponent(rng);
    if (opponent == nullptr || !opponent->models) {
        return false;
    }
    copy_policy_weights(*opponent->models, dst);
    return true;
}

void PolicyVersionManager::ensure_skill_env_initialized() {
    if (skill_env_set_) {
        return;
    }

    GpuEnvSetConfig skill_cfg = base_env_config_;
    skill_cfg.num_envs = config_.skill.num_envs;
    skill_cfg.state_setter_mode = StateSetterMode::FuzzedKickoffState;
    skill_cfg.terminal_config = TerminalConfig{};
    skill_cfg.terminal_config.use_goal_score = true;
    skill_cfg.terminal_config.terminate_on_oob = false;
    skill_cfg.terminal_config.use_no_touch = false;
    skill_cfg.terminal_config.use_timeout = true;
    skill_cfg.terminal_config.timeout_seconds = 300.0f;
    skill_cfg.reward_config = RewardConfig{};
    skill_cfg.seed = base_env_config_.seed ^ 0x9E3779B97F4A7C15ULL;

    skill_env_set_ = std::make_unique<GpuEnvSet>(skill_cfg);
    skill_env_view_ = std::make_unique<TorchEnvView>(*skill_env_set_);

    c10::cuda::CUDAStreamGuard stream_guard(skill_env_view_->cuda_stream());
    const int64_t total_cars = static_cast<int64_t>(skill_env_set_->total_cars());
    skill_actions_i32_ = torch::empty(
        {total_cars},
        torch::TensorOptions().dtype(torch::kInt32).device(device_));
    skill_new_goals_acc_ = torch::zeros(
        {},
        torch::TensorOptions().dtype(torch::kInt64).device(device_));
    skill_old_goals_acc_ = torch::zeros(
        {},
        torch::TensorOptions().dtype(torch::kInt64).device(device_));
}

SkillMatchResult PolicyVersionManager::run_skill_matches(
    ModelSet& current_models,
    const BatchedWelfordStat* obs_stat,
    float policy_temperature,
    float min_obs_std,
    float max_obs_mean_range)
{
    SkillMatchResult result{};
    result.elo_rating = current_elo();
    result.win_rate = last_win_rate_;

    if (!config_.skill.enabled || versions_.empty()) {
        return result;
    }

    ensure_skill_env_initialized();

    c10::cuda::CUDAStreamGuard stream_guard(skill_env_view_->cuda_stream());
    torch::NoGradGuard no_grad;
    ModelTrainStateGuard train_guard(current_models);

    const cudaStream_t stream = skill_env_set_->stream();
    const int64_t n_envs = static_cast<int64_t>(skill_env_set_->num_envs());
    const int64_t c_per_env = static_cast<int64_t>(skill_env_set_->cars_per_env());
    const int64_t total_cars = static_cast<int64_t>(skill_env_set_->total_cars());
    const int64_t team_cars = total_cars / 2;

    if (obs_stat != nullptr && !skill_norm_obs_.defined()) {
        skill_norm_obs_ = torch::empty(
            {total_cars, obs_dim_},
            torch::TensorOptions().dtype(torch::kFloat32).device(device_));
    }

    std::uniform_int_distribution<std::size_t> ver_dist(0, versions_.size() - 1);
    PolicyVersion& old_version = versions_[ver_dist(rng_)];
    if (!old_version.models) {
        throw std::runtime_error(
            "PolicyVersionManager::run_skill_matches: selected PolicyVersion has null models");
    }
    old_version.models->set_train(false);

    const int64_t new_team = std::uniform_int_distribution<int64_t>(0, 1)(rng_);
    const int64_t old_team = 1 - new_team;

    skill_env_set_->reset();
    skill_new_goals_acc_.zero_();
    skill_old_goals_acc_.zero_();

    const auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    const torch::Tensor is_goal_t = torch::from_blob(
        const_cast<uint8_t*>(skill_env_set_->is_goal()),
        {n_envs},
        u8_opts);
    const torch::Tensor scoring_team_t = torch::from_blob(
        const_cast<uint8_t*>(skill_env_set_->scoring_team()),
        {n_envs},
        u8_opts);

    torch::Tensor actions_i32_2d = skill_actions_i32_.view({n_envs, c_per_env});

    for (int64_t step = 0; step < config_.skill.eval_steps; ++step) {
        torch::Tensor obs_3d;
        if (obs_stat != nullptr) {
            const torch::Tensor raw_obs = skill_env_view_->obs();
            obs_stat->normalize_async(
                raw_obs,
                skill_norm_obs_,
                min_obs_std,
                max_obs_mean_range,
                stream);
            obs_3d = skill_norm_obs_.view({n_envs, c_per_env, obs_dim_});
        } else {
            obs_3d = skill_env_view_->obs_3d();
        }

        const torch::Tensor masks_3d =
            skill_env_view_->action_masks().view({n_envs, c_per_env, num_actions_});

        const torch::Tensor new_obs =
            obs_3d.slice(1, new_team, c_per_env, 2).reshape({team_cars, obs_dim_});
        const torch::Tensor old_obs =
            obs_3d.slice(1, old_team, c_per_env, 2).reshape({team_cars, obs_dim_});

        const torch::Tensor new_masks =
            masks_3d.slice(1, new_team, c_per_env, 2).reshape({team_cars, num_actions_});
        const torch::Tensor old_masks =
            masks_3d.slice(1, old_team, c_per_env, 2).reshape({team_cars, num_actions_});

        auto [new_actions, new_lp] = infer_policy_actions(
            current_models,
            new_obs,
            new_masks,
            config_.skill.deterministic,
            policy_temperature);
        (void)new_lp;

        auto [old_actions, old_lp] = infer_policy_actions(
            *old_version.models,
            old_obs,
            old_masks,
            config_.skill.deterministic,
            policy_temperature);
        (void)old_lp;

        actions_i32_2d.slice(1, new_team, c_per_env, 2)
            .copy_(new_actions.view({n_envs, c_per_env / 2}), /*non_blocking=*/true);
        actions_i32_2d.slice(1, old_team, c_per_env, 2)
            .copy_(old_actions.view({n_envs, c_per_env / 2}), /*non_blocking=*/true);

        skill_env_set_->step(
            skill_actions_i32_.data_ptr<int32_t>(),
            base_env_config_.default_tick_skip);

        const torch::Tensor goal_mask = (is_goal_t != 0);
        skill_new_goals_acc_.add_(
            (goal_mask & (scoring_team_t == new_team)).sum(torch::kInt64));
        skill_old_goals_acc_.add_(
            (goal_mask & (scoring_team_t == old_team)).sum(torch::kInt64));

        skill_env_set_->reset_masked(nullptr);
    }

    const int64_t new_goals = skill_new_goals_acc_.item<int64_t>();
    const int64_t old_goals = skill_old_goals_acc_.item<int64_t>();
    const int64_t total_goals = new_goals + old_goals;

    const std::string mode = mode_name();
    float& r_new = cur_ratings_.get_rating(mode, config_.skill.initial_rating);
    float& r_old = old_version.ratings.get_rating(mode, config_.skill.initial_rating);

    result.ran = true;
    result.opponent_version_steps = old_version.global_steps;
    result.new_goals = new_goals;
    result.old_goals = old_goals;

    if (total_goals == 0) {
        result.win_rate = -1.0f;
        result.elo_rating = r_new;
        result.elo_delta = 0.0f;
    } else {
        const float win_rate =
            static_cast<float>(new_goals) / static_cast<float>(total_goals);
        const float expected =
            1.0f / (1.0f + std::pow(10.0f, (r_old - r_new) / 400.0f));
        const float delta = config_.skill.rating_inc * (win_rate - expected);

        r_new += delta;
        r_old -= delta;

        result.win_rate = win_rate;
        result.elo_rating = r_new;
        result.elo_delta = delta;
    }

    last_win_rate_ = result.win_rate;
    last_skill_result_ = result;
    return result;
}

// ============================================================================
// Guard evaluation (Phase 5A W4)
// ============================================================================

namespace {
inline constexpr uint64_t kGuardEnvSeedXor = 0x5D5D5D5D9E3779B9ULL;
inline constexpr uint64_t kGuardFixedSeedXor = 0xABCDEF0123456789ULL;
inline constexpr uint32_t kGuardTicksPerSecond = 120U;
} // namespace

void PolicyVersionManager::init_or_update_guard_anchor(const ModelSet& source_models) {
    c10::cuda::CUDAGuard device_guard(device_.index());
    if (!guard_anchor_models_) {
        guard_anchor_models_ = clone_policy_models(source_models, device_);
    } else {
        copy_policy_weights(source_models, *guard_anchor_models_);
    }
    torch::NoGradGuard no_grad;
    for (auto& param : guard_anchor_models_->all_parameters()) {
        param.requires_grad_(false);
    }
    guard_anchor_models_->set_train(false);
}

void PolicyVersionManager::save_guard_anchor(const std::filesystem::path& folder) const {
    if (!guard_anchor_models_) {
        throw std::runtime_error(
            "PolicyVersionManager::save_guard_anchor: no guard anchor initialized");
    }
    c10::cuda::CUDAGuard device_guard(device_.index());
    const std::filesystem::path anchor_dir = folder / "guard_anchor";
    std::filesystem::create_directories(anchor_dir);
    guard_anchor_models_->save(anchor_dir, /*save_optims=*/false);
}

bool PolicyVersionManager::load_guard_anchor(
    const std::filesystem::path& folder,
    const ModelSet& template_models)
{
    const std::filesystem::path anchor_dir = folder / "guard_anchor";
    const std::filesystem::path policy_path = anchor_dir / "POLICY.pt";
    std::error_code ec;
    if (!std::filesystem::exists(policy_path, ec) ||
        !std::filesystem::is_regular_file(policy_path, ec)) {
        return false;
    }

    c10::cuda::CUDAGuard device_guard(device_.index());
    auto loaded = clone_policy_models(template_models, device_);
    loaded->load(anchor_dir, /*allow_missing=*/false, /*load_optims=*/false);
    {
        torch::NoGradGuard no_grad;
        for (auto& param : loaded->all_parameters()) {
            param.requires_grad_(false);
        }
    }
    loaded->set_train(false);
    guard_anchor_models_ = std::move(loaded);
    return true;
}

void PolicyVersionManager::ensure_guard_env_initialized() {
    if (guard_env_set_) {
        return;
    }

    const uint32_t effective_envs = std::max<uint32_t>(
        1U, std::min(config_.guard_eval.num_envs, config_.guard_eval.episodes));

    GpuEnvSetConfig guard_cfg = base_env_config_;
    guard_cfg.num_envs = effective_envs;
    guard_cfg.state_setter_mode = StateSetterMode::FuzzedKickoffState;
    guard_cfg.terminal_config = TerminalConfig{};
    guard_cfg.terminal_config.use_goal_score = true;
    guard_cfg.terminal_config.terminate_on_oob = false;
    guard_cfg.terminal_config.use_no_touch = false;
    guard_cfg.terminal_config.use_timeout = true;
    guard_cfg.terminal_config.timeout_seconds = config_.guard_eval.step_timeout_seconds;
    guard_cfg.reward_config = RewardConfig{};
    guard_cfg.seed = base_env_config_.seed ^ kGuardEnvSeedXor;
    guard_cfg.device_id = device_.index();

    guard_env_set_ = std::make_unique<GpuEnvSet>(guard_cfg);
    guard_env_view_ = std::make_unique<TorchEnvView>(*guard_env_set_);

    if (static_cast<int64_t>(guard_env_set_->obs_dim()) != obs_dim_) {
        throw std::runtime_error(
            "PolicyVersionManager: guard env obs_dim mismatch");
    }

    c10::cuda::CUDAStreamGuard stream_guard(guard_env_view_->cuda_stream());
    const int64_t n_envs = static_cast<int64_t>(guard_env_set_->num_envs());
    const int64_t c_per_env = static_cast<int64_t>(guard_env_set_->cars_per_env());
    const int64_t total_cars = static_cast<int64_t>(guard_env_set_->total_cars());
    if (c_per_env < 2 || (c_per_env % 2) != 0) {
        throw std::runtime_error(
            "PolicyVersionManager: guard env requires even cars_per_env >= 2");
    }
    const int64_t half_c = c_per_env / 2;

    guard_actions_i32_ = torch::empty(
        {total_cars},
        torch::TensorOptions().dtype(torch::kInt32).device(device_));

    std::vector<int64_t> cur_idx;
    std::vector<int64_t> anc_idx;
    cur_idx.reserve(static_cast<size_t>(total_cars / 2));
    anc_idx.reserve(static_cast<size_t>(total_cars / 2));
    for (int64_t e = 0; e < n_envs; ++e) {
        const int64_t cur_team = e & 1;
        for (int64_t k = 0; k < half_c; ++k) {
            cur_idx.push_back(e * c_per_env + cur_team + 2 * k);
            anc_idx.push_back(e * c_per_env + (1 - cur_team) + 2 * k);
        }
    }
    const auto i64_cpu_opts = torch::TensorOptions().dtype(torch::kInt64);
    guard_cur_indices_ = torch::from_blob(
        cur_idx.data(),
        {static_cast<int64_t>(cur_idx.size())},
        i64_cpu_opts).to(device_).contiguous();
    guard_anc_indices_ = torch::from_blob(
        anc_idx.data(),
        {static_cast<int64_t>(anc_idx.size())},
        i64_cpu_opts).to(device_).contiguous();
}

GuardEvalResult PolicyVersionManager::run_guard_eval(
    ModelSet& current_models,
    const BatchedWelfordStat* obs_stat,
    float policy_temperature,
    float min_obs_std,
    float max_obs_mean_range)
{
    GuardEvalResult result{};
    if (!config_.guard_eval.enabled) {
        return result;
    }

    if (!guard_anchor_models_) {
        init_or_update_guard_anchor(current_models);
    }

    ensure_guard_env_initialized();

    c10::cuda::CUDAStreamGuard stream_guard(guard_env_view_->cuda_stream());
    torch::NoGradGuard no_grad;
    ModelTrainStateGuard train_guard(current_models);

    const cudaStream_t stream = guard_env_set_->stream();
    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);

    const int64_t n_envs = static_cast<int64_t>(guard_env_set_->num_envs());
    const int64_t c_per_env = static_cast<int64_t>(guard_env_set_->cars_per_env());
    const int64_t total_cars = static_cast<int64_t>(guard_env_set_->total_cars());

    if (obs_stat != nullptr && !guard_norm_obs_.defined()) {
        guard_norm_obs_ = torch::empty({total_cars, obs_dim_}, f32_opts);
    }

    // Deterministic per-env episode quotas summing exactly to guard episodes.
    const uint32_t total_episode_quota = config_.guard_eval.episodes;
    std::vector<uint32_t> quota(static_cast<size_t>(n_envs), 0U);
    const uint32_t base_quota =
        total_episode_quota / static_cast<uint32_t>(n_envs);
    const uint32_t remainder =
        total_episode_quota % static_cast<uint32_t>(n_envs);
    uint32_t max_quota = 0U;
    for (size_t e = 0; e < quota.size(); ++e) {
        quota[e] = base_quota + (static_cast<uint32_t>(e) < remainder ? 1U : 0U);
        max_quota = std::max(max_quota, quota[e]);
    }

    const uint32_t tick_skip =
        (base_env_config_.default_tick_skip > 0U)
            ? base_env_config_.default_tick_skip
            : guard_env_set_->default_tick_skip();
    const uint64_t fixed_guard_seed =
        static_cast<uint64_t>(base_env_config_.seed) ^ kGuardFixedSeedXor;

    // Fixed deterministic initial states + reset sequence.
    launch_init_rng(
        guard_env_set_->rng_states(),
        guard_env_set_->total_cars(),
        fixed_guard_seed,
        stream);
    guard_env_set_->reset();
    guard_env_set_->reset_mechanic_counters();

    const int64_t steps_per_episode_cap = static_cast<int64_t>(std::ceil(
        static_cast<double>(config_.guard_eval.step_timeout_seconds) *
        static_cast<double>(kGuardTicksPerSecond) /
        static_cast<double>(tick_skip))) + 1;
    const int64_t max_steps =
        static_cast<int64_t>(max_quota) * steps_per_episode_cap + 100;

    std::vector<uint32_t> completed(static_cast<size_t>(n_envs), 0U);
    std::vector<uint8_t> h_reset(static_cast<size_t>(n_envs), 0U);
    std::vector<uint8_t> h_goal(static_cast<size_t>(n_envs), 0U);
    std::vector<uint8_t> h_scoring(static_cast<size_t>(n_envs), 0U);
    std::vector<uint32_t> h_touches(static_cast<size_t>(n_envs * c_per_env), 0U);
    std::vector<float> h_ball_z(static_cast<size_t>(n_envs), 0.0f);
    uint64_t total_touches_guard = 0U;
    uint64_t aerial_touches_guard = 0U;
    uint32_t wins = 0U;
    uint32_t losses = 0U;
    uint32_t draws = 0U;
    uint32_t counted_episodes = 0U;
    int64_t loop_steps = 0;

    while (true) {
        bool all_done = true;
        for (size_t e = 0; e < completed.size(); ++e) {
            if (completed[e] < quota[e]) {
                all_done = false;
                break;
            }
        }
        if (all_done) {
            break;
        }
        if (loop_steps >= max_steps) {
            throw std::runtime_error(
                "PolicyVersionManager::run_guard_eval: exceeded safety step cap (" +
                std::to_string(max_steps) + " steps) without completing guard episodes");
        }

        torch::Tensor obs_3d;
        if (obs_stat != nullptr) {
            const torch::Tensor raw_obs = guard_env_view_->obs();
            obs_stat->normalize_async(
                raw_obs,
                guard_norm_obs_,
                min_obs_std,
                max_obs_mean_range,
                stream);
            obs_3d = guard_norm_obs_.view({n_envs, c_per_env, obs_dim_});
        } else {
            obs_3d = guard_env_view_->obs_3d();
        }

        const torch::Tensor flat_obs =
            obs_3d.reshape({total_cars, obs_dim_});
        const torch::Tensor flat_masks =
            guard_env_view_->action_masks().view({total_cars, num_actions_});

        const torch::Tensor cur_obs =
            flat_obs.index_select(0, guard_cur_indices_);
        const torch::Tensor cur_masks =
            flat_masks.index_select(0, guard_cur_indices_);
        const torch::Tensor anc_obs =
            flat_obs.index_select(0, guard_anc_indices_);
        const torch::Tensor anc_masks =
            flat_masks.index_select(0, guard_anc_indices_);

        auto [cur_actions_i64, cur_lp] = infer_policy_actions(
            current_models,
            cur_obs,
            cur_masks,
            /*deterministic=*/true,
            policy_temperature);
        (void)cur_lp;
        auto [anc_actions_i64, anc_lp] = infer_policy_actions(
            *guard_anchor_models_,
            anc_obs,
            anc_masks,
            /*deterministic=*/true,
            policy_temperature);
        (void)anc_lp;

        const torch::Tensor cur_actions_i32 = cur_actions_i64.to(torch::kInt32);
        const torch::Tensor anc_actions_i32 = anc_actions_i64.to(torch::kInt32);
        guard_actions_i32_.index_copy_(0, guard_cur_indices_, cur_actions_i32);
        guard_actions_i32_.index_copy_(0, guard_anc_indices_, anc_actions_i32);

        guard_env_set_->step(
            guard_actions_i32_.data_ptr<int32_t>(),
            base_env_config_.default_tick_skip);

        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            h_reset.data(),
            guard_env_set_->reset_mask(),
            static_cast<size_t>(n_envs) * sizeof(uint8_t),
            cudaMemcpyDeviceToHost,
            stream));
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            h_goal.data(),
            guard_env_set_->is_goal(),
            static_cast<size_t>(n_envs) * sizeof(uint8_t),
            cudaMemcpyDeviceToHost,
            stream));
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            h_scoring.data(),
            guard_env_set_->scoring_team(),
            static_cast<size_t>(n_envs) * sizeof(uint8_t),
            cudaMemcpyDeviceToHost,
            stream));
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            h_touches.data(),
            guard_env_set_->delta_touches(),
            static_cast<size_t>(n_envs * c_per_env) * sizeof(uint32_t),
            cudaMemcpyDeviceToHost,
            stream));
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            h_ball_z.data(),
            guard_env_set_->sim_context().GetBallState().pos_z,
            static_cast<size_t>(n_envs) * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));

        for (size_t e = 0; e < completed.size(); ++e) {
            const float ball_z = h_ball_z[e];
            for (int64_t k = 0; k < c_per_env; ++k) {
                const uint32_t t =
                    h_touches[static_cast<size_t>(e) * static_cast<size_t>(c_per_env) +
                              static_cast<size_t>(k)];
                if (t == 0U) {
                    continue;
                }
                total_touches_guard += static_cast<uint64_t>(t);
                if (ball_z >= 250.0f) {
                    aerial_touches_guard += static_cast<uint64_t>(t);
                }
            }
        }

        for (size_t e = 0; e < completed.size(); ++e) {
            if (completed[e] >= quota[e]) {
                continue;
            }
            if (h_reset[e] == 0U) {
                continue;
            }
            ++completed[e];
            ++counted_episodes;
            if (h_goal[e] != 0U) {
                const uint8_t cur_team = static_cast<uint8_t>(e & 1U);
                if ((h_scoring[e] & 1U) == cur_team) {
                    ++wins;
                } else {
                    ++losses;
                }
            } else {
                ++draws;
            }
        }

        guard_env_set_->reset_masked(nullptr);
        ++loop_steps;
    }

    MechanicEventCounters counters{};
    guard_env_set_->read_mechanic_counters(counters);

    const double sim_minutes = std::max(
        static_cast<double>(loop_steps) *
            static_cast<double>(n_envs) *
            static_cast<double>(tick_skip) *
            static_cast<double>(constants::DELTA_TIME) / 60.0,
        1e-9);

    result.ran = true;
    result.episodes = counted_episodes;
    result.wins = wins;
    result.losses = losses;
    result.draws = draws;
    result.steps_executed = static_cast<uint64_t>(loop_steps);
    result.win_rate = (counted_episodes > 0U)
        ? static_cast<float>(
              (static_cast<double>(wins) + 0.5 * static_cast<double>(draws)) /
              static_cast<double>(counted_episodes))
        : 0.0f;
    result.counters = counters;
    result.air_dribble_per_min =
        static_cast<double>(counters.air_dribble_events) / sim_minutes;
    result.flip_reset_per_min =
        static_cast<double>(counters.flip_reset_events) / sim_minutes;
    result.double_tap_per_min =
        static_cast<double>(counters.double_tap_events) / sim_minutes;
    result.musty_per_min =
        static_cast<double>(counters.musty_flick_events) / sim_minutes;
    result.mechanical_goal_pct = (counters.total_goals > 0U)
        ? 100.0 * static_cast<double>(counters.mechanical_goals) /
              static_cast<double>(counters.total_goals)
        : 0.0;
    result.touches = total_touches_guard;
    result.aerial_touches = aerial_touches_guard;
    result.touches_per_min =
        static_cast<double>(total_touches_guard) / sim_minutes;
    result.aerial_touch_pct = (total_touches_guard > 0U)
        ? 100.0 * static_cast<double>(aerial_touches_guard) /
              static_cast<double>(total_touches_guard)
        : 0.0;

    const auto& gcfg = config_.guard_eval;
    const double sum_w =
        static_cast<double>(gcfg.freestyle_weight_air_dribble) +
        static_cast<double>(gcfg.freestyle_weight_flip_reset) +
        static_cast<double>(gcfg.freestyle_weight_double_tap) +
        static_cast<double>(gcfg.freestyle_weight_musty);
    const double weighted_avg_rates = (sum_w > 0.0)
        ? (static_cast<double>(gcfg.freestyle_weight_air_dribble) *
               result.air_dribble_per_min +
           static_cast<double>(gcfg.freestyle_weight_flip_reset) *
               result.flip_reset_per_min +
           static_cast<double>(gcfg.freestyle_weight_double_tap) *
               result.double_tap_per_min +
           static_cast<double>(gcfg.freestyle_weight_musty) *
               result.musty_per_min) /
              sum_w
        : 0.0;
    result.freestyle_score =
        weighted_avg_rates +
        static_cast<double>(gcfg.freestyle_mechanical_goal_bonus) *
            (result.mechanical_goal_pct / 100.0);

    return result;
}

SkillMatchResult PolicyVersionManager::on_update(
    ModelSet& current_models,
    int64_t global_steps,
    int64_t prev_global_steps,
    int64_t update,
    const BatchedWelfordStat* obs_stat,
    float policy_temperature,
    float min_obs_std,
    float max_obs_mean_range)
{
    const bool snapshot_enabled =
        config_.save_versions || config_.train_against_old || config_.skill.enabled;

    bool crossed = false;
    if (snapshot_enabled) {
        if (config_.updates_per_version > 0) {
            crossed = (prev_global_steps == 0 && versions_.empty()) ||
                      (update > 0 && (update % config_.updates_per_version == 0));
        } else if (config_.steps_per_version > 0) {
            crossed = (prev_global_steps == 0 && versions_.empty()) ||
                      ((global_steps / config_.steps_per_version) >
                       (prev_global_steps / config_.steps_per_version));
        }
    }

    if (crossed) {
        add_version(current_models, global_steps, update);
        if (config_.save_versions) {
            save_versions();
        }
    }

    SkillMatchResult result{};
    result.elo_rating = current_elo();
    result.win_rate = last_win_rate_;

    if (config_.skill.enabled) {
        ++updates_since_skill_;
        if (updates_since_skill_ >= config_.skill.update_interval && !versions_.empty()) {
            updates_since_skill_ = 0;
            result = run_skill_matches(
                current_models,
                obs_stat,
                policy_temperature,
                min_obs_std,
                max_obs_mean_range);
            if (config_.save_versions) {
                save_versions();
            }
        }
    }

    return result;
}

void PolicyVersionManager::set_self_play_params(
    float train_against_old_chance,
    int64_t steps_per_version)
{
    if (!std::isfinite(train_against_old_chance) ||
        train_against_old_chance < 0.0f ||
        train_against_old_chance > 1.0f) {
        throw std::invalid_argument(
            "PolicyVersionManager::set_self_play_params: chance must be in [0, 1]");
    }
    if (steps_per_version < 0) {
        throw std::invalid_argument(
            "PolicyVersionManager::set_self_play_params: steps_per_version must be >= 0");
    }
    config_.train_against_old_chance = train_against_old_chance;
    config_.steps_per_version = steps_per_version;
}

std::string PolicyVersionManager::ratings_to_json() const {
    return cur_ratings_.to_json();
}

void PolicyVersionManager::ratings_from_json(const std::string& json_str) {
    cur_ratings_.from_json(json_str);
    last_skill_result_.elo_rating = current_elo();
}

std::string PolicyVersionManager::mode_name() const {
    return format_mode_name(base_env_config_.cars_per_env);
}

float PolicyVersionManager::current_elo() const {
    return cur_ratings_.get_rating_or(mode_name(), config_.skill.initial_rating);
}

float PolicyVersionManager::current_elo(const std::string& mode) const {
    return cur_ratings_.get_rating_or(mode, config_.skill.initial_rating);
}

} // namespace gigalearn_cuda
