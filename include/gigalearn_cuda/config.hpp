#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace gigalearn_cuda {

// Forward declarations to keep config.hpp free of CUDA/RocketSim/LibTorch dependencies.
struct MutatorWeights;
struct ReplayBucketWeights;
struct RewardConfig;
struct TerminalConfig;

namespace json {

class JsonValue {
public:
    enum class Type : uint8_t {
        Null = 0,
        Bool = 1,
        Number = 2,
        String = 3,
        Array = 4,
        Object = 5
    };

    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue, std::less<>>;

    JsonValue() noexcept = default;
    JsonValue(std::nullptr_t) noexcept : storage_(std::monostate{}) {}
    JsonValue(bool b) noexcept : storage_(b) {}
    JsonValue(int v) noexcept : storage_(static_cast<double>(v)) {}
    JsonValue(int64_t v) noexcept : storage_(static_cast<double>(v)) {}
    JsonValue(double v) : storage_(v) {}
    JsonValue(const char* s) : storage_(std::string(s ? s : "")) {}
    JsonValue(std::string s) noexcept : storage_(std::move(s)) {}
    JsonValue(Array arr) noexcept : storage_(std::move(arr)) {}
    JsonValue(Object obj) noexcept : storage_(std::move(obj)) {}

    [[nodiscard]] Type type() const noexcept;
    [[nodiscard]] bool is_null() const noexcept { return std::holds_alternative<std::monostate>(storage_); }
    [[nodiscard]] bool is_bool() const noexcept { return std::holds_alternative<bool>(storage_); }
    [[nodiscard]] bool is_number() const noexcept { return std::holds_alternative<double>(storage_); }
    [[nodiscard]] bool is_string() const noexcept { return std::holds_alternative<std::string>(storage_); }
    [[nodiscard]] bool is_array() const noexcept { return std::holds_alternative<Array>(storage_); }
    [[nodiscard]] bool is_object() const noexcept { return std::holds_alternative<Object>(storage_); }

    [[nodiscard]] bool as_bool() const;
    [[nodiscard]] double as_number() const;
    [[nodiscard]] int64_t as_int64() const;
    [[nodiscard]] const std::string& as_string() const;
    [[nodiscard]] const Array& as_array() const;
    [[nodiscard]] Array& as_array();
    [[nodiscard]] const Object& as_object() const;
    [[nodiscard]] Object& as_object();

    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept;

    [[nodiscard]] static JsonValue parse(std::string_view text);
    [[nodiscard]] std::string dump(bool pretty = false, int indent = 2) const;

private:
    std::variant<std::monostate, bool, double, std::string, Array, Object> storage_;
};

} // namespace json

struct DynamicMutatorWeightsConfig {
    float kickoff = 1.0f;
    float fuzzed_kickoff = 0.0f;
    float random = 0.0f;
    float shot_striker = 0.0f;
    float save_defense = 0.0f;
    float aerial = 0.0f;
    float air_dribble = 0.0f;
    float double_tap = 0.0f;
    float wall_play = 0.0f;
    float replay = 0.0f;
    float wall_air_dribble = 0.0f;
    float backboard_double_tap = 0.0f;
    float hood_flick_musty = 0.0f;
};

struct DynamicReplayBucketWeightsConfig {
    float ground = 0.2f;
    float aerial = 0.25f;
    float wall = 0.2f;
    float save = 0.2f;
    float pre_goal = 0.15f;
};

struct DynamicRewardWeightsConfig {
    float goal = 10.0f;
    float concede_scale = -1.0f;
    float touch = 1.0f;
    float shot = 0.0f;
    float save = 0.0f;
    float assist = 0.0f;
    float velocity_ball_to_goal = 0.5f;
    float velocity_player_to_ball = 0.1f;
    float align_ball_goal = 0.0f;
    float air_touch = 0.0f;
    float air_dribble = 0.0f;
    float ball_speed = 0.0f;
    float boost_pickup = 0.0f;
    float save_boost = 0.0f;
    float demo = 0.0f;
    float demoed_scale = 0.0f;
    bool zero_sum = false;
    float team_spirit = 0.0f;
    float opponent_scale = 1.0f;
    float flip_reset = 0.0f;
    float double_tap = 0.0f;
    float double_tap_goal = 0.0f;
    float musty_flick = 0.0f;
    float mechanical_goal = 0.0f;
    float air_time = 0.0f;
};

struct DynamicPenaltyWeightsConfig {
    float spin_without_touch = 0.0f;
};

enum class PoolSampling : uint8_t {
    Uniform = 0,
    Elo = 1,
    Latest = 2,
    Weighted = 3
};

[[nodiscard]] PoolSampling parse_pool_sampling(const std::string& name);
[[nodiscard]] const char* pool_sampling_name(PoolSampling sampling) noexcept;

struct DynamicPPOConfig {
    double lr = 3e-4;
    // Optional per-model learning rates. Negative sentinel (-1.0) = inherit `lr`.
    // Values are clamped to [1e-6, 1e-2] when >= 0.
    double policy_lr = -1.0;
    double critic_lr = -1.0;
    double shared_head_lr = -1.0;
    float ent_coef = 0.01f;
    float gamma = 0.99f;
    float gae_lambda = 0.95f;
    float clip_range = 0.2f;
    int epochs = 3;
    int64_t minibatch_size = 16384;
    float vf_coef = 0.5f;
    float max_grad_norm = 0.5f;
};

struct DynamicSelfPlayConfig {
    float chance = 0.25f;
    int64_t snapshot_interval = 500'000;
    float timeout_seconds = 300.0f;
    float no_touch_timeout = 0.0f;
    float pool_fraction = 0.0f;
    PoolSampling pool_sampling = PoolSampling::Uniform;
};

struct DynamicStructuralMetadata {
    std::optional<std::string> mode;
    std::optional<uint32_t> num_envs;
    std::optional<int64_t> rollout_steps;
    std::optional<int64_t> hidden_dim;
    std::optional<int64_t> num_layers;
    std::optional<bool> layer_norm;
};

struct DynamicConfig {
    int64_t version = 1;
    DynamicMutatorWeightsConfig mutator_weights{};
    DynamicReplayBucketWeightsConfig replay_bucket_weights{};
    DynamicRewardWeightsConfig reward_weights{};
    DynamicPenaltyWeightsConfig penalty_weights{};
    DynamicPPOConfig ppo{};
    DynamicSelfPlayConfig self_play{};
    DynamicStructuralMetadata structural{};
};

// Trivially copyable POD payload for multi-GPU NCCL broadcast of hot-reloaded
// configuration and rollback requests.
struct PackedDynamicConfig {
    uint8_t has_config_update = 0;
    uint8_t has_rollback_request = 0;
    uint8_t zero_sum = 0;
    uint8_t reserved[4] = {};
    uint8_t pool_sampling = 0;
    int64_t rollback_request_id = 0;
    int64_t active_config_version = 1;

    float mutator_weights[13] = {
        1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f};
    float replay_bucket_weights[5] = {0.2f, 0.25f, 0.2f, 0.2f, 0.15f};

    float reward_goal = 10.0f;
    float reward_concede_scale = -1.0f;
    float reward_touch = 1.0f;
    float reward_shot = 0.0f;
    float reward_save = 0.0f;
    float reward_assist = 0.0f;
    float reward_velocity_ball_to_goal = 0.5f;
    float reward_velocity_player_to_ball = 0.1f;
    float reward_align_ball_goal = 0.0f;
    float reward_air_touch = 0.0f;
    float reward_air_dribble = 0.0f;
    float reward_ball_speed = 0.0f;
    float reward_boost_pickup = 0.0f;
    float reward_save_boost = 0.0f;
    float reward_demo = 0.0f;
    float reward_demoed_scale = 0.0f;
    float reward_team_spirit = 0.0f;
    float reward_opponent_scale = 1.0f;
    float reward_flip_reset = 0.0f;
    float reward_double_tap = 0.0f;
    float reward_double_tap_goal = 0.0f;
    float reward_musty_flick = 0.0f;
    float reward_mechanical_goal = 0.0f;
    float reward_air_time = 0.0f;
    float penalty_spin_without_touch = 0.0f;
    float self_play_pool_fraction = 0.0f;

    double ppo_lr = 3e-4;
    double ppo_policy_lr = -1.0;
    double ppo_critic_lr = -1.0;
    double ppo_shared_head_lr = -1.0;
    float ppo_ent_coef = 0.01f;
    float ppo_gamma = 0.99f;
    float ppo_gae_lambda = 0.95f;
    float ppo_clip_range = 0.2f;
    int32_t ppo_epochs = 3;
    int64_t ppo_minibatch_size = 16384;
    float ppo_vf_coef = 0.5f;
    float ppo_max_grad_norm = 0.5f;

    float self_play_chance = 0.25f;
    int64_t self_play_snapshot_interval = 500'000;
    float self_play_timeout_seconds = 300.0f;
    float self_play_no_touch_timeout = 0.0f;
};

static_assert(std::is_trivially_copyable_v<PackedDynamicConfig>,
              "PackedDynamicConfig must be trivially copyable for NCCL broadcast");
static_assert(std::is_standard_layout_v<PackedDynamicConfig>,
              "PackedDynamicConfig must have standard layout for NCCL broadcast");

void clamp_dynamic_config(DynamicConfig& cfg);

[[nodiscard]] DynamicConfig parse_dynamic_config_json(const std::string& json_str);
[[nodiscard]] DynamicConfig load_dynamic_config_file(const std::filesystem::path& path);
[[nodiscard]] std::string serialize_dynamic_config_json(
    const DynamicConfig& cfg,
    bool pretty = true);

[[nodiscard]] std::vector<std::string> detect_structural_mismatches(
    const DynamicConfig& loaded,
    const DynamicStructuralMetadata& active);

[[nodiscard]] PackedDynamicConfig pack_dynamic_config(
    const DynamicConfig& cfg,
    bool has_config_update = true,
    bool has_rollback_request = false,
    int64_t rollback_request_id = 0) noexcept;

[[nodiscard]] DynamicConfig unpack_dynamic_config(
    const PackedDynamicConfig& packed);

[[nodiscard]] MutatorWeights to_mutator_weights(const DynamicConfig& cfg) noexcept;
[[nodiscard]] ReplayBucketWeights to_replay_bucket_weights(const DynamicConfig& cfg) noexcept;
[[nodiscard]] RewardConfig to_reward_config(const DynamicConfig& cfg) noexcept;
[[nodiscard]] TerminalConfig to_terminal_config(const DynamicConfig& cfg) noexcept;

void apply_dynamic_config(
    const DynamicConfig& cfg,
    RewardConfig& reward_cfg,
    TerminalConfig& terminal_cfg) noexcept;

} // namespace gigalearn_cuda
