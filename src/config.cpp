#include "gigalearn_cuda/config.hpp"

#include "gigalearn_cuda/replay_setter.cuh"
#include "gigalearn_cuda/state_setter.cuh"
#include "gigalearn_cuda/terminal_reward.cuh"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gigalearn_cuda {
namespace json {

namespace {

constexpr int kMaxJsonDepth = 256;

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7FU) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp <= 0x10FFFFU) {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        throw std::invalid_argument("Invalid Unicode code point in JSON string");
    }
}

class Parser {
public:
    explicit Parser(std::string_view text) noexcept : text_(text) {
        if (text_.size() >= 3 &&
            static_cast<unsigned char>(text_[0]) == 0xEFU &&
            static_cast<unsigned char>(text_[1]) == 0xBBU &&
            static_cast<unsigned char>(text_[2]) == 0xBFU) {
            pos_ = 3;
        }
    }

    JsonValue parse_root() {
        skip_ws();
        JsonValue val = parse_value(0);
        skip_ws();
        if (pos_ != text_.size()) {
            throw std::invalid_argument(
                "Unexpected trailing characters in JSON at byte " + std::to_string(pos_));
        }
        return val;
    }

private:
    std::string_view text_;
    size_t pos_ = 0;

    void skip_ws() noexcept {
        while (pos_ < text_.size()) {
            const char ch = text_[pos_];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] char peek() const {
        if (pos_ >= text_.size()) {
            throw std::invalid_argument("Unexpected end of JSON input");
        }
        return text_[pos_];
    }

    [[nodiscard]] char take() {
        if (pos_ >= text_.size()) {
            throw std::invalid_argument("Unexpected end of JSON input");
        }
        return text_[pos_++];
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > text_.size()) {
            throw std::invalid_argument("Truncated \\uXXXX escape in JSON string");
        }
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char ch = text_[pos_++];
            val <<= 4U;
            if (ch >= '0' && ch <= '9') {
                val |= static_cast<uint32_t>(ch - '0');
            } else if (ch >= 'a' && ch <= 'f') {
                val |= static_cast<uint32_t>(10 + (ch - 'a'));
            } else if (ch >= 'A' && ch <= 'F') {
                val |= static_cast<uint32_t>(10 + (ch - 'A'));
            } else {
                throw std::invalid_argument("Invalid hex digit in \\uXXXX JSON escape");
            }
        }
        return val;
    }

    std::string parse_string() {
        if (take() != '"') {
            throw std::invalid_argument("Expected '\"' at start of JSON string");
        }
        std::string out;
        while (pos_ < text_.size()) {
            const char ch = text_[pos_++];
            const unsigned char uch = static_cast<unsigned char>(ch);
            if (ch == '"') {
                return out;
            }
            if (uch < 0x20U) {
                throw std::invalid_argument("Unescaped control character in JSON string");
            }
            if (ch != '\\') {
                out.push_back(ch);
                continue;
            }
            if (pos_ >= text_.size()) {
                throw std::invalid_argument("Unterminated escape sequence in JSON string");
            }
            const char esc = text_[pos_++];
            switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                const uint32_t cp = parse_hex4();
                if (cp >= 0xD800U && cp <= 0xDBFFU) {
                    if (pos_ + 2 > text_.size() || text_[pos_] != '\\' || text_[pos_ + 1] != 'u') {
                        throw std::invalid_argument("Unpaired high surrogate in JSON string");
                    }
                    pos_ += 2;
                    const uint32_t low = parse_hex4();
                    if (low < 0xDC00U || low > 0xDFFFU) {
                        throw std::invalid_argument("Invalid low surrogate in JSON string");
                    }
                    const uint32_t full =
                        0x10000U + (((cp - 0xD800U) << 10U) | (low - 0xDC00U));
                    append_utf8(out, full);
                } else if (cp >= 0xDC00U && cp <= 0xDFFFU) {
                    throw std::invalid_argument("Unpaired low surrogate in JSON string");
                } else {
                    append_utf8(out, cp);
                }
                break;
            }
            default:
                throw std::invalid_argument(
                    std::string("Invalid JSON escape sequence: \\") + esc);
            }
        }
        throw std::invalid_argument("Unterminated JSON string");
    }

    double parse_number() {
        const size_t start = pos_;
        if (pos_ < text_.size() && text_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= text_.size()) {
            throw std::invalid_argument("Invalid JSON number");
        }
        if (text_[pos_] == '0') {
            ++pos_;
            if (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
                throw std::invalid_argument("Leading zeros are not allowed in JSON numbers");
            }
        } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
                ++pos_;
            }
        } else {
            throw std::invalid_argument("Invalid JSON number");
        }

        if (pos_ < text_.size() && text_[pos_] == '.') {
            ++pos_;
            if (pos_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
                throw std::invalid_argument("Expected digit after decimal point in JSON number");
            }
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
                ++pos_;
            }
        }

        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= text_.size() || !std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
                throw std::invalid_argument("Expected digit in JSON number exponent");
            }
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
                ++pos_;
            }
        }

        const std::string_view token = text_.substr(start, pos_ - start);
        double value = 0.0;
        const auto res = std::from_chars(token.data(), token.data() + token.size(), value);
        if (res.ec != std::errc() || res.ptr != token.data() + token.size()) {
            throw std::invalid_argument("Out-of-range or invalid JSON number: " + std::string(token));
        }
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Non-finite JSON number is rejected: " + std::string(token));
        }
        return value;
    }

    JsonValue parse_array(int depth) {
        if (depth >= kMaxJsonDepth) {
            throw std::invalid_argument("JSON nesting depth exceeded maximum limit");
        }
        (void)take(); // '['
        skip_ws();
        JsonValue::Array arr;
        if (peek() == ']') {
            ++pos_;
            return JsonValue(std::move(arr));
        }
        while (true) {
            skip_ws();
            arr.push_back(parse_value(depth + 1));
            skip_ws();
            const char ch = take();
            if (ch == ']') {
                break;
            }
            if (ch != ',') {
                throw std::invalid_argument("Expected ',' or ']' in JSON array");
            }
        }
        return JsonValue(std::move(arr));
    }

    JsonValue parse_object(int depth) {
        if (depth >= kMaxJsonDepth) {
            throw std::invalid_argument("JSON nesting depth exceeded maximum limit");
        }
        (void)take(); // '{'
        skip_ws();
        JsonValue::Object obj;
        if (peek() == '}') {
            ++pos_;
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            if (peek() != '"') {
                throw std::invalid_argument("Expected string key in JSON object");
            }
            std::string key = parse_string();
            skip_ws();
            if (take() != ':') {
                throw std::invalid_argument("Expected ':' after key in JSON object");
            }
            skip_ws();
            JsonValue val = parse_value(depth + 1);
            obj.insert_or_assign(std::move(key), std::move(val));
            skip_ws();
            const char ch = take();
            if (ch == '}') {
                break;
            }
            if (ch != ',') {
                throw std::invalid_argument("Expected ',' or '}' in JSON object");
            }
        }
        return JsonValue(std::move(obj));
    }

    JsonValue parse_value(int depth) {
        skip_ws();
        const char ch = peek();
        if (ch == '"') {
            return JsonValue(parse_string());
        }
        if (ch == '{') {
            return parse_object(depth);
        }
        if (ch == '[') {
            return parse_array(depth);
        }
        if (ch == 't') {
            if (text_.substr(pos_, 4) == "true") {
                pos_ += 4;
                return JsonValue(true);
            }
            throw std::invalid_argument("Invalid literal in JSON");
        }
        if (ch == 'f') {
            if (text_.substr(pos_, 5) == "false") {
                pos_ += 5;
                return JsonValue(false);
            }
            throw std::invalid_argument("Invalid literal in JSON");
        }
        if (ch == 'n') {
            if (text_.substr(pos_, 4) == "null") {
                pos_ += 4;
                return JsonValue(nullptr);
            }
            throw std::invalid_argument("Invalid literal in JSON (NaN/null)");
        }
        if (ch == '-' || (ch >= '0' && ch <= '9')) {
            return JsonValue(parse_number());
        }
        throw std::invalid_argument(
            std::string("Unexpected token in JSON near '") + ch + "'");
    }
};

void escape_json_string(std::string& out, std::string_view sv) {
    out.push_back('"');
    for (unsigned char ch : sv) {
        switch (ch) {
        case '"': out.append("\\\""); break;
        case '\\': out.append("\\\\"); break;
        case '\b': out.append("\\b"); break;
        case '\f': out.append("\\f"); break;
        case '\n': out.append("\\n"); break;
        case '\r': out.append("\\r"); break;
        case '\t': out.append("\\t"); break;
        default:
            if (ch < 0x20U) {
                static constexpr char kHex[] = "0123456789abcdef";
                out.append("\\u00");
                out.push_back(kHex[(ch >> 4U) & 0xFU]);
                out.push_back(kHex[ch & 0xFU]);
            } else {
                out.push_back(static_cast<char>(ch));
            }
            break;
        }
    }
    out.push_back('"');
}

void dump_number(std::string& out, double value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("Cannot serialize non-finite JSON number");
    }
    if (value == 0.0) {
        out.push_back('0');
        return;
    }
    std::array<char, 64> buf{};
    const auto res = std::to_chars(buf.data(), buf.data() + buf.size(), value);
    if (res.ec != std::errc()) {
        throw std::runtime_error("Failed to format JSON number");
    }
    out.append(buf.data(), static_cast<size_t>(res.ptr - buf.data()));
}

void dump_value(
    const JsonValue& val,
    std::string& out,
    bool pretty,
    int indent_step,
    int depth)
{
    switch (val.type()) {
    case JsonValue::Type::Null:
        out.append("null");
        break;
    case JsonValue::Type::Bool:
        out.append(val.as_bool() ? "true" : "false");
        break;
    case JsonValue::Type::Number:
        dump_number(out, val.as_number());
        break;
    case JsonValue::Type::String:
        escape_json_string(out, val.as_string());
        break;
    case JsonValue::Type::Array: {
        const auto& arr = val.as_array();
        if (arr.empty()) {
            out.append("[]");
            break;
        }
        out.push_back('[');
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) {
                out.push_back(',');
            }
            if (pretty) {
                out.push_back('\n');
                out.append(static_cast<size_t>((depth + 1) * indent_step), ' ');
            }
            dump_value(arr[i], out, pretty, indent_step, depth + 1);
        }
        if (pretty) {
            out.push_back('\n');
            out.append(static_cast<size_t>(depth * indent_step), ' ');
        }
        out.push_back(']');
        break;
    }
    case JsonValue::Type::Object: {
        const auto& obj = val.as_object();
        if (obj.empty()) {
            out.append("{}");
            break;
        }
        out.push_back('{');
        size_t idx = 0;
        for (const auto& [k, v] : obj) {
            if (idx++ > 0) {
                out.push_back(',');
            }
            if (pretty) {
                out.push_back('\n');
                out.append(static_cast<size_t>((depth + 1) * indent_step), ' ');
            }
            escape_json_string(out, k);
            out.append(pretty ? ": " : ":");
            dump_value(v, out, pretty, indent_step, depth + 1);
        }
        if (pretty) {
            out.push_back('\n');
            out.append(static_cast<size_t>(depth * indent_step), ' ');
        }
        out.push_back('}');
        break;
    }
    }
}

} // namespace

JsonValue::Type JsonValue::type() const noexcept {
    if (std::holds_alternative<std::monostate>(storage_)) return Type::Null;
    if (std::holds_alternative<bool>(storage_)) return Type::Bool;
    if (std::holds_alternative<double>(storage_)) return Type::Number;
    if (std::holds_alternative<std::string>(storage_)) return Type::String;
    if (std::holds_alternative<Array>(storage_)) return Type::Array;
    return Type::Object;
}

bool JsonValue::as_bool() const {
    if (!is_bool()) {
        throw std::invalid_argument("Expected JSON boolean");
    }
    return std::get<bool>(storage_);
}

double JsonValue::as_number() const {
    if (!is_number()) {
        throw std::invalid_argument("Expected JSON number");
    }
    return std::get<double>(storage_);
}

int64_t JsonValue::as_int64() const {
    const double d = as_number();
    if (!std::isfinite(d) ||
        d < static_cast<double>((std::numeric_limits<int64_t>::min)()) ||
        d > static_cast<double>((std::numeric_limits<int64_t>::max)()) ||
        std::trunc(d) != d) {
        throw std::invalid_argument("Expected exact integer JSON number");
    }
    return static_cast<int64_t>(d);
}

const std::string& JsonValue::as_string() const {
    if (!is_string()) {
        throw std::invalid_argument("Expected JSON string");
    }
    return std::get<std::string>(storage_);
}

const JsonValue::Array& JsonValue::as_array() const {
    if (!is_array()) {
        throw std::invalid_argument("Expected JSON array");
    }
    return std::get<Array>(storage_);
}

JsonValue::Array& JsonValue::as_array() {
    if (!is_array()) {
        throw std::invalid_argument("Expected JSON array");
    }
    return std::get<Array>(storage_);
}

const JsonValue::Object& JsonValue::as_object() const {
    if (!is_object()) {
        throw std::invalid_argument("Expected JSON object");
    }
    return std::get<Object>(storage_);
}

JsonValue::Object& JsonValue::as_object() {
    if (!is_object()) {
        throw std::invalid_argument("Expected JSON object");
    }
    return std::get<Object>(storage_);
}

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    if (!is_object()) {
        return nullptr;
    }
    const auto& obj = std::get<Object>(storage_);
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return nullptr;
    }
    return &it->second;
}

JsonValue JsonValue::parse(std::string_view text) {
    Parser parser(text);
    return parser.parse_root();
}

std::string JsonValue::dump(bool pretty, int indent) const {
    std::string out;
    dump_value(*this, out, pretty, std::max(0, indent), 0);
    return out;
}

} // namespace json

PoolSampling parse_pool_sampling(const std::string& name) {
    if (name == "uniform") {
        return PoolSampling::Uniform;
    }
    if (name == "elo") {
        return PoolSampling::Elo;
    }
    if (name == "latest") {
        return PoolSampling::Latest;
    }
    if (name == "weighted") {
        return PoolSampling::Weighted;
    }
    throw std::invalid_argument(
        "Invalid pool_sampling value '" + name +
        "' (expected uniform|elo|latest|weighted)");
}

const char* pool_sampling_name(PoolSampling sampling) noexcept {
    switch (sampling) {
    case PoolSampling::Uniform:
        return "uniform";
    case PoolSampling::Elo:
        return "elo";
    case PoolSampling::Latest:
        return "latest";
    case PoolSampling::Weighted:
        return "weighted";
    }
    return "uniform";
}

namespace {

template <typename T>
T clamp_finite(T val, T lo, T hi, const char* name) {
    if (!std::isfinite(val)) {
        throw std::invalid_argument(std::string("Non-finite value for config field: ") + name);
    }
    return std::clamp(val, lo, hi);
}

void read_float_field(const json::JsonValue& obj, std::string_view key, float& target) {
    if (const auto* v = obj.find(key)) {
        const double d = v->as_number();
        const float f = static_cast<float>(d);
        if (!std::isfinite(f)) {
            throw std::invalid_argument(
                "Float overflow for config field: " + std::string(key));
        }
        target = f;
    }
}

void read_double_field(const json::JsonValue& obj, std::string_view key, double& target) {
    if (const auto* v = obj.find(key)) {
        const double d = v->as_number();
        if (!std::isfinite(d)) {
            throw std::invalid_argument(
                "Non-finite double for config field: " + std::string(key));
        }
        target = d;
    }
}

void read_int64_field(const json::JsonValue& obj, std::string_view key, int64_t& target) {
    if (const auto* v = obj.find(key)) {
        target = v->as_int64();
    }
}

void read_int_field(const json::JsonValue& obj, std::string_view key, int& target) {
    if (const auto* v = obj.find(key)) {
        const int64_t val = v->as_int64();
        if (val < static_cast<int64_t>((std::numeric_limits<int>::min)()) ||
            val > static_cast<int64_t>((std::numeric_limits<int>::max)())) {
            throw std::invalid_argument("Integer out of range for config field: " + std::string(key));
        }
        target = static_cast<int>(val);
    }
}

void read_bool_field(const json::JsonValue& obj, std::string_view key, bool& target) {
    if (const auto* v = obj.find(key)) {
        target = v->as_bool();
    }
}

const json::JsonValue* require_object_if_present(
    const json::JsonValue& root,
    std::string_view key)
{
    const auto* sub = root.find(key);
    if (sub == nullptr) {
        return nullptr;
    }
    if (!sub->is_object()) {
        throw std::invalid_argument(
            "Expected JSON object for config section: " + std::string(key));
    }
    return sub;
}

double float_for_json(float value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("Cannot serialize non-finite float in DynamicConfig");
    }
    std::array<char, 64> buf{};
    const auto res = std::to_chars(buf.data(), buf.data() + buf.size(), value);
    if (res.ec != std::errc()) {
        return static_cast<double>(value);
    }
    double parsed = 0.0;
    const auto fres = std::from_chars(buf.data(), res.ptr, parsed);
    if (fres.ec == std::errc() && std::isfinite(parsed)) {
        return parsed;
    }
    return static_cast<double>(value);
}

void parse_structural_object(
    const json::JsonValue& obj,
    DynamicStructuralMetadata& out)
{
    if (const auto* v = obj.find("mode")) {
        out.mode = v->as_string();
    }
    if (const auto* v = obj.find("num_envs")) {
        const int64_t n = v->as_int64();
        if (n < 1 || n > static_cast<int64_t>((std::numeric_limits<uint32_t>::max)())) {
            throw std::invalid_argument("Invalid structural field 'num_envs'");
        }
        out.num_envs = static_cast<uint32_t>(n);
    }
    if (const auto* v = obj.find("rollout_steps")) {
        out.rollout_steps = v->as_int64();
    }
    if (const auto* v = obj.find("hidden_dim")) {
        out.hidden_dim = v->as_int64();
    }
    if (const auto* v = obj.find("num_layers")) {
        out.num_layers = v->as_int64();
    } else if (const auto* v_alias = obj.find("layers")) {
        out.num_layers = v_alias->as_int64();
    }
    if (const auto* v = obj.find("layer_norm")) {
        out.layer_norm = v->as_bool();
    }
}

} // namespace

void clamp_dynamic_config(DynamicConfig& cfg) {
    cfg.version = (std::max<int64_t>)(cfg.version, 0);

    auto& mw = cfg.mutator_weights;
    mw.kickoff = clamp_finite(mw.kickoff, 0.0f, 100.0f, "mutator_weights.kickoff");
    mw.fuzzed_kickoff = clamp_finite(mw.fuzzed_kickoff, 0.0f, 100.0f, "mutator_weights.fuzzed_kickoff");
    mw.random = clamp_finite(mw.random, 0.0f, 100.0f, "mutator_weights.random");
    mw.shot_striker = clamp_finite(mw.shot_striker, 0.0f, 100.0f, "mutator_weights.shot_striker");
    mw.save_defense = clamp_finite(mw.save_defense, 0.0f, 100.0f, "mutator_weights.save_defense");
    mw.aerial = clamp_finite(mw.aerial, 0.0f, 100.0f, "mutator_weights.aerial");
    mw.air_dribble = clamp_finite(mw.air_dribble, 0.0f, 100.0f, "mutator_weights.air_dribble");
    mw.double_tap = clamp_finite(mw.double_tap, 0.0f, 100.0f, "mutator_weights.double_tap");
    mw.wall_play = clamp_finite(mw.wall_play, 0.0f, 100.0f, "mutator_weights.wall_play");
    mw.replay = clamp_finite(mw.replay, 0.0f, 100.0f, "mutator_weights.replay");
    mw.wall_air_dribble = clamp_finite(
        mw.wall_air_dribble, 0.0f, 100.0f, "mutator_weights.wall_air_dribble");
    mw.backboard_double_tap = clamp_finite(
        mw.backboard_double_tap, 0.0f, 100.0f, "mutator_weights.backboard_double_tap");
    mw.hood_flick_musty = clamp_finite(
        mw.hood_flick_musty, 0.0f, 100.0f, "mutator_weights.hood_flick_musty");

    const float mutator_sum =
        mw.kickoff + mw.fuzzed_kickoff + mw.random + mw.shot_striker +
        mw.save_defense + mw.aerial + mw.air_dribble + mw.double_tap +
        mw.wall_play + mw.replay + mw.wall_air_dribble +
        mw.backboard_double_tap + mw.hood_flick_musty;
    if (mutator_sum <= 0.0f) {
        mw.kickoff = 1.0f;
    }

    auto& rbw = cfg.replay_bucket_weights;
    rbw.ground = clamp_finite(rbw.ground, 0.0f, 100.0f, "replay_bucket_weights.ground");
    rbw.aerial = clamp_finite(rbw.aerial, 0.0f, 100.0f, "replay_bucket_weights.aerial");
    rbw.wall = clamp_finite(rbw.wall, 0.0f, 100.0f, "replay_bucket_weights.wall");
    rbw.save = clamp_finite(rbw.save, 0.0f, 100.0f, "replay_bucket_weights.save");
    rbw.pre_goal = clamp_finite(rbw.pre_goal, 0.0f, 100.0f, "replay_bucket_weights.pre_goal");

    auto& rw = cfg.reward_weights;
    rw.goal = clamp_finite(rw.goal, 0.0f, 100.0f, "reward_weights.goal");
    rw.concede_scale = clamp_finite(rw.concede_scale, -10.0f, 10.0f, "reward_weights.concede_scale");
    rw.touch = clamp_finite(rw.touch, 0.0f, 100.0f, "reward_weights.touch");
    rw.shot = clamp_finite(rw.shot, 0.0f, 100.0f, "reward_weights.shot");
    rw.save = clamp_finite(rw.save, 0.0f, 100.0f, "reward_weights.save");
    rw.assist = clamp_finite(rw.assist, 0.0f, 100.0f, "reward_weights.assist");
    rw.velocity_ball_to_goal = clamp_finite(
        rw.velocity_ball_to_goal, 0.0f, 100.0f, "reward_weights.velocity_ball_to_goal");
    rw.velocity_player_to_ball = clamp_finite(
        rw.velocity_player_to_ball, 0.0f, 100.0f, "reward_weights.velocity_player_to_ball");
    rw.align_ball_goal = clamp_finite(
        rw.align_ball_goal, 0.0f, 100.0f, "reward_weights.align_ball_goal");
    rw.air_touch = clamp_finite(rw.air_touch, 0.0f, 100.0f, "reward_weights.air_touch");
    rw.air_dribble = clamp_finite(rw.air_dribble, 0.0f, 100.0f, "reward_weights.air_dribble");
    rw.ball_speed = clamp_finite(rw.ball_speed, 0.0f, 100.0f, "reward_weights.ball_speed");
    rw.boost_pickup = clamp_finite(rw.boost_pickup, 0.0f, 100.0f, "reward_weights.boost_pickup");
    rw.save_boost = clamp_finite(rw.save_boost, 0.0f, 100.0f, "reward_weights.save_boost");
    rw.demo = clamp_finite(rw.demo, 0.0f, 100.0f, "reward_weights.demo");
    rw.demoed_scale = clamp_finite(rw.demoed_scale, -10.0f, 10.0f, "reward_weights.demoed_scale");
    rw.team_spirit = clamp_finite(rw.team_spirit, 0.0f, 1.0f, "reward_weights.team_spirit");
    rw.opponent_scale = clamp_finite(rw.opponent_scale, 0.0f, 2.0f, "reward_weights.opponent_scale");
    rw.flip_reset = clamp_finite(rw.flip_reset, 0.0f, 100.0f, "reward_weights.flip_reset");
    rw.double_tap = clamp_finite(rw.double_tap, 0.0f, 100.0f, "reward_weights.double_tap");
    rw.double_tap_goal = clamp_finite(
        rw.double_tap_goal, 0.0f, 100.0f, "reward_weights.double_tap_goal");
    rw.musty_flick = clamp_finite(rw.musty_flick, 0.0f, 100.0f, "reward_weights.musty_flick");
    rw.mechanical_goal = clamp_finite(
        rw.mechanical_goal, 0.0f, 100.0f, "reward_weights.mechanical_goal");
    rw.air_time = clamp_finite(rw.air_time, 0.0f, 100.0f, "reward_weights.air_time");

    cfg.penalty_weights.spin_without_touch = clamp_finite(
        cfg.penalty_weights.spin_without_touch,
        0.0f,
        100.0f,
        "penalty_weights.spin_without_touch");

    auto& ppo = cfg.ppo;
    ppo.lr = clamp_finite(ppo.lr, 1e-6, 1e-2, "ppo.lr");
    auto clamp_optional_lr = [](double& value, const char* name) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(std::string("Non-finite value for config field: ") + name);
        }
        if (value < 0.0) {
            value = -1.0; // negative sentinel => inherit ppo.lr
        } else {
            value = std::clamp(value, 1e-6, 1e-2);
        }
    };
    clamp_optional_lr(ppo.policy_lr, "ppo.policy_lr");
    clamp_optional_lr(ppo.critic_lr, "ppo.critic_lr");
    clamp_optional_lr(ppo.shared_head_lr, "ppo.shared_head_lr");
    ppo.ent_coef = clamp_finite(ppo.ent_coef, 0.0f, 0.2f, "ppo.ent_coef");
    ppo.gamma = clamp_finite(ppo.gamma, 0.80f, 0.9999f, "ppo.gamma");
    ppo.gae_lambda = clamp_finite(ppo.gae_lambda, 0.50f, 1.0f, "ppo.gae_lambda");
    ppo.clip_range = clamp_finite(ppo.clip_range, 0.05f, 0.5f, "ppo.clip_range");
    ppo.epochs = std::clamp(ppo.epochs, 1, 16);
    ppo.minibatch_size = std::clamp<int64_t>(ppo.minibatch_size, 64, 262144);
    ppo.vf_coef = clamp_finite(ppo.vf_coef, 0.0f, 10.0f, "ppo.vf_coef");
    ppo.max_grad_norm = clamp_finite(ppo.max_grad_norm, 0.05f, 20.0f, "ppo.max_grad_norm");

    auto& sp = cfg.self_play;
    sp.chance = clamp_finite(sp.chance, 0.0f, 1.0f, "self_play.chance");
    sp.snapshot_interval = std::clamp<int64_t>(sp.snapshot_interval, 1000, 100000000);
    sp.timeout_seconds = clamp_finite(sp.timeout_seconds, 2.0f, 600.0f, "self_play.timeout_seconds");
    sp.no_touch_timeout = clamp_finite(sp.no_touch_timeout, 0.0f, 120.0f, "self_play.no_touch_timeout");
    sp.pool_fraction = clamp_finite(sp.pool_fraction, 0.0f, 1.0f, "self_play.pool_fraction");
}

DynamicConfig parse_dynamic_config_json(const std::string& json_str) {
    const json::JsonValue root = json::JsonValue::parse(json_str);
    if (!root.is_object()) {
        throw std::invalid_argument("DynamicConfig JSON root must be an object");
    }

    DynamicConfig cfg{};
    read_int64_field(root, "version", cfg.version);

    if (const auto* mw_obj = require_object_if_present(root, "mutator_weights")) {
        auto& mw = cfg.mutator_weights;
        read_float_field(*mw_obj, "kickoff", mw.kickoff);
        read_float_field(*mw_obj, "fuzzed_kickoff", mw.fuzzed_kickoff);
        read_float_field(*mw_obj, "random", mw.random);
        read_float_field(*mw_obj, "shot_striker", mw.shot_striker);
        read_float_field(*mw_obj, "save_defense", mw.save_defense);
        read_float_field(*mw_obj, "aerial", mw.aerial);
        read_float_field(*mw_obj, "air_dribble", mw.air_dribble);
        read_float_field(*mw_obj, "double_tap", mw.double_tap);
        read_float_field(*mw_obj, "wall_play", mw.wall_play);
        read_float_field(*mw_obj, "replay", mw.replay);
        read_float_field(*mw_obj, "wall_air_dribble", mw.wall_air_dribble);
        read_float_field(*mw_obj, "backboard_double_tap", mw.backboard_double_tap);
        read_float_field(*mw_obj, "hood_flick_musty", mw.hood_flick_musty);
    }

    if (const auto* rbw_obj = require_object_if_present(root, "replay_bucket_weights")) {
        auto& rbw = cfg.replay_bucket_weights;
        read_float_field(*rbw_obj, "ground", rbw.ground);
        read_float_field(*rbw_obj, "aerial", rbw.aerial);
        read_float_field(*rbw_obj, "wall", rbw.wall);
        read_float_field(*rbw_obj, "save", rbw.save);
        read_float_field(*rbw_obj, "pre_goal", rbw.pre_goal);
    }

    if (const auto* rw_obj = require_object_if_present(root, "reward_weights")) {
        auto& rw = cfg.reward_weights;
        read_float_field(*rw_obj, "goal", rw.goal);
        read_float_field(*rw_obj, "concede_scale", rw.concede_scale);
        read_float_field(*rw_obj, "touch", rw.touch);
        read_float_field(*rw_obj, "shot", rw.shot);
        read_float_field(*rw_obj, "save", rw.save);
        read_float_field(*rw_obj, "assist", rw.assist);
        read_float_field(*rw_obj, "velocity_ball_to_goal", rw.velocity_ball_to_goal);
        read_float_field(*rw_obj, "velocity_player_to_ball", rw.velocity_player_to_ball);
        read_float_field(*rw_obj, "align_ball_goal", rw.align_ball_goal);
        read_float_field(*rw_obj, "air_touch", rw.air_touch);
        read_float_field(*rw_obj, "air_dribble", rw.air_dribble);
        read_float_field(*rw_obj, "ball_speed", rw.ball_speed);
        read_float_field(*rw_obj, "boost_pickup", rw.boost_pickup);
        read_float_field(*rw_obj, "save_boost", rw.save_boost);
        read_float_field(*rw_obj, "demo", rw.demo);
        read_float_field(*rw_obj, "demoed_scale", rw.demoed_scale);
        read_bool_field(*rw_obj, "zero_sum", rw.zero_sum);
        read_float_field(*rw_obj, "team_spirit", rw.team_spirit);
        read_float_field(*rw_obj, "opponent_scale", rw.opponent_scale);
        read_float_field(*rw_obj, "flip_reset", rw.flip_reset);
        read_float_field(*rw_obj, "double_tap", rw.double_tap);
        read_float_field(*rw_obj, "double_tap_goal", rw.double_tap_goal);
        read_float_field(*rw_obj, "musty_flick", rw.musty_flick);
        read_float_field(*rw_obj, "mechanical_goal", rw.mechanical_goal);
        read_float_field(*rw_obj, "air_time", rw.air_time);
    }

    if (const auto* pw_obj = require_object_if_present(root, "penalty_weights")) {
        auto& pw = cfg.penalty_weights;
        read_float_field(*pw_obj, "spin_without_touch", pw.spin_without_touch);
    }

    if (const auto* ppo_obj = require_object_if_present(root, "ppo")) {
        auto& ppo = cfg.ppo;
        read_double_field(*ppo_obj, "lr", ppo.lr);
        read_double_field(*ppo_obj, "policy_lr", ppo.policy_lr);
        read_double_field(*ppo_obj, "critic_lr", ppo.critic_lr);
        read_double_field(*ppo_obj, "shared_head_lr", ppo.shared_head_lr);
        read_float_field(*ppo_obj, "ent_coef", ppo.ent_coef);
        read_float_field(*ppo_obj, "gamma", ppo.gamma);
        read_float_field(*ppo_obj, "gae_lambda", ppo.gae_lambda);
        read_float_field(*ppo_obj, "clip_range", ppo.clip_range);
        read_int_field(*ppo_obj, "epochs", ppo.epochs);
        read_int64_field(*ppo_obj, "minibatch_size", ppo.minibatch_size);
        read_float_field(*ppo_obj, "vf_coef", ppo.vf_coef);
        read_float_field(*ppo_obj, "max_grad_norm", ppo.max_grad_norm);
    }

    if (const auto* sp_obj = require_object_if_present(root, "self_play")) {
        auto& sp = cfg.self_play;
        read_float_field(*sp_obj, "chance", sp.chance);
        read_int64_field(*sp_obj, "snapshot_interval", sp.snapshot_interval);
        read_float_field(*sp_obj, "timeout_seconds", sp.timeout_seconds);
        read_float_field(*sp_obj, "no_touch_timeout", sp.no_touch_timeout);
        read_float_field(*sp_obj, "pool_fraction", sp.pool_fraction);
        if (const auto* v = sp_obj->find("pool_sampling")) {
            sp.pool_sampling = parse_pool_sampling(v->as_string());
        }
    }

    if (const auto* net_obj = require_object_if_present(root, "network")) {
        parse_structural_object(*net_obj, cfg.structural);
    }
    if (const auto* struct_obj = require_object_if_present(root, "structural")) {
        parse_structural_object(*struct_obj, cfg.structural);
    }
    parse_structural_object(root, cfg.structural);

    clamp_dynamic_config(cfg);
    return cfg;
}

DynamicConfig load_dynamic_config_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error(
            "Failed to open dynamic config file: " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) {
        throw std::runtime_error(
            "Failed while reading dynamic config file: " + path.string());
    }
    return parse_dynamic_config_json(ss.str());
}

std::string serialize_dynamic_config_json(const DynamicConfig& cfg, bool pretty) {
    json::JsonValue::Object root;
    root.emplace("version", json::JsonValue(cfg.version));

    if (cfg.structural.mode.has_value()) {
        root.emplace("mode", json::JsonValue(*cfg.structural.mode));
    }
    if (cfg.structural.num_envs.has_value()) {
        root.emplace("num_envs", json::JsonValue(static_cast<int64_t>(*cfg.structural.num_envs)));
    }
    if (cfg.structural.rollout_steps.has_value()) {
        root.emplace("rollout_steps", json::JsonValue(*cfg.structural.rollout_steps));
    }
    if (cfg.structural.hidden_dim.has_value()) {
        root.emplace("hidden_dim", json::JsonValue(*cfg.structural.hidden_dim));
    }
    if (cfg.structural.num_layers.has_value()) {
        root.emplace("num_layers", json::JsonValue(*cfg.structural.num_layers));
    }
    if (cfg.structural.layer_norm.has_value()) {
        root.emplace("layer_norm", json::JsonValue(*cfg.structural.layer_norm));
    }

    {
        json::JsonValue::Object mw;
        mw.emplace("kickoff", json::JsonValue(float_for_json(cfg.mutator_weights.kickoff)));
        mw.emplace("fuzzed_kickoff", json::JsonValue(float_for_json(cfg.mutator_weights.fuzzed_kickoff)));
        mw.emplace("random", json::JsonValue(float_for_json(cfg.mutator_weights.random)));
        mw.emplace("shot_striker", json::JsonValue(float_for_json(cfg.mutator_weights.shot_striker)));
        mw.emplace("save_defense", json::JsonValue(float_for_json(cfg.mutator_weights.save_defense)));
        mw.emplace("aerial", json::JsonValue(float_for_json(cfg.mutator_weights.aerial)));
        mw.emplace("air_dribble", json::JsonValue(float_for_json(cfg.mutator_weights.air_dribble)));
        mw.emplace("double_tap", json::JsonValue(float_for_json(cfg.mutator_weights.double_tap)));
        mw.emplace("wall_play", json::JsonValue(float_for_json(cfg.mutator_weights.wall_play)));
        mw.emplace("replay", json::JsonValue(float_for_json(cfg.mutator_weights.replay)));
        mw.emplace("wall_air_dribble", json::JsonValue(float_for_json(cfg.mutator_weights.wall_air_dribble)));
        mw.emplace("backboard_double_tap", json::JsonValue(float_for_json(cfg.mutator_weights.backboard_double_tap)));
        mw.emplace("hood_flick_musty", json::JsonValue(float_for_json(cfg.mutator_weights.hood_flick_musty)));
        root.emplace("mutator_weights", json::JsonValue(std::move(mw)));
    }

    {
        json::JsonValue::Object rbw;
        rbw.emplace("ground", json::JsonValue(float_for_json(cfg.replay_bucket_weights.ground)));
        rbw.emplace("aerial", json::JsonValue(float_for_json(cfg.replay_bucket_weights.aerial)));
        rbw.emplace("wall", json::JsonValue(float_for_json(cfg.replay_bucket_weights.wall)));
        rbw.emplace("save", json::JsonValue(float_for_json(cfg.replay_bucket_weights.save)));
        rbw.emplace("pre_goal", json::JsonValue(float_for_json(cfg.replay_bucket_weights.pre_goal)));
        root.emplace("replay_bucket_weights", json::JsonValue(std::move(rbw)));
    }

    {
        json::JsonValue::Object rw;
        rw.emplace("goal", json::JsonValue(float_for_json(cfg.reward_weights.goal)));
        rw.emplace("concede_scale", json::JsonValue(float_for_json(cfg.reward_weights.concede_scale)));
        rw.emplace("touch", json::JsonValue(float_for_json(cfg.reward_weights.touch)));
        rw.emplace("shot", json::JsonValue(float_for_json(cfg.reward_weights.shot)));
        rw.emplace("save", json::JsonValue(float_for_json(cfg.reward_weights.save)));
        rw.emplace("assist", json::JsonValue(float_for_json(cfg.reward_weights.assist)));
        rw.emplace("velocity_ball_to_goal", json::JsonValue(float_for_json(cfg.reward_weights.velocity_ball_to_goal)));
        rw.emplace("velocity_player_to_ball", json::JsonValue(float_for_json(cfg.reward_weights.velocity_player_to_ball)));
        rw.emplace("align_ball_goal", json::JsonValue(float_for_json(cfg.reward_weights.align_ball_goal)));
        rw.emplace("air_touch", json::JsonValue(float_for_json(cfg.reward_weights.air_touch)));
        rw.emplace("air_dribble", json::JsonValue(float_for_json(cfg.reward_weights.air_dribble)));
        rw.emplace("ball_speed", json::JsonValue(float_for_json(cfg.reward_weights.ball_speed)));
        rw.emplace("boost_pickup", json::JsonValue(float_for_json(cfg.reward_weights.boost_pickup)));
        rw.emplace("save_boost", json::JsonValue(float_for_json(cfg.reward_weights.save_boost)));
        rw.emplace("demo", json::JsonValue(float_for_json(cfg.reward_weights.demo)));
        rw.emplace("demoed_scale", json::JsonValue(float_for_json(cfg.reward_weights.demoed_scale)));
        rw.emplace("zero_sum", json::JsonValue(cfg.reward_weights.zero_sum));
        rw.emplace("team_spirit", json::JsonValue(float_for_json(cfg.reward_weights.team_spirit)));
        rw.emplace("opponent_scale", json::JsonValue(float_for_json(cfg.reward_weights.opponent_scale)));
        rw.emplace("flip_reset", json::JsonValue(float_for_json(cfg.reward_weights.flip_reset)));
        rw.emplace("double_tap", json::JsonValue(float_for_json(cfg.reward_weights.double_tap)));
        rw.emplace("double_tap_goal", json::JsonValue(float_for_json(cfg.reward_weights.double_tap_goal)));
        rw.emplace("musty_flick", json::JsonValue(float_for_json(cfg.reward_weights.musty_flick)));
        rw.emplace("mechanical_goal", json::JsonValue(float_for_json(cfg.reward_weights.mechanical_goal)));
        rw.emplace("air_time", json::JsonValue(float_for_json(cfg.reward_weights.air_time)));
        root.emplace("reward_weights", json::JsonValue(std::move(rw)));
    }

    {
        json::JsonValue::Object pw;
        pw.emplace(
            "spin_without_touch",
            json::JsonValue(float_for_json(cfg.penalty_weights.spin_without_touch)));
        root.emplace("penalty_weights", json::JsonValue(std::move(pw)));
    }

    {
        json::JsonValue::Object ppo;
        if (!std::isfinite(cfg.ppo.lr)) {
            throw std::invalid_argument("Cannot serialize non-finite ppo.lr");
        }
        ppo.emplace("lr", json::JsonValue(cfg.ppo.lr));
        for (const auto& [key, value] : {
                 std::pair<const char*, double>{"policy_lr", cfg.ppo.policy_lr},
                 std::pair<const char*, double>{"critic_lr", cfg.ppo.critic_lr},
                 std::pair<const char*, double>{"shared_head_lr", cfg.ppo.shared_head_lr}}) {
            if (value >= 0.0) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument(
                        std::string("Cannot serialize non-finite ppo.") + key);
                }
                ppo.emplace(key, json::JsonValue(value));
            }
        }
        ppo.emplace("ent_coef", json::JsonValue(float_for_json(cfg.ppo.ent_coef)));
        ppo.emplace("gamma", json::JsonValue(float_for_json(cfg.ppo.gamma)));
        ppo.emplace("gae_lambda", json::JsonValue(float_for_json(cfg.ppo.gae_lambda)));
        ppo.emplace("clip_range", json::JsonValue(float_for_json(cfg.ppo.clip_range)));
        ppo.emplace("epochs", json::JsonValue(static_cast<int64_t>(cfg.ppo.epochs)));
        ppo.emplace("minibatch_size", json::JsonValue(cfg.ppo.minibatch_size));
        ppo.emplace("vf_coef", json::JsonValue(float_for_json(cfg.ppo.vf_coef)));
        ppo.emplace("max_grad_norm", json::JsonValue(float_for_json(cfg.ppo.max_grad_norm)));
        root.emplace("ppo", json::JsonValue(std::move(ppo)));
    }

    {
        json::JsonValue::Object sp;
        sp.emplace("chance", json::JsonValue(float_for_json(cfg.self_play.chance)));
        sp.emplace("snapshot_interval", json::JsonValue(cfg.self_play.snapshot_interval));
        sp.emplace("timeout_seconds", json::JsonValue(float_for_json(cfg.self_play.timeout_seconds)));
        sp.emplace("no_touch_timeout", json::JsonValue(float_for_json(cfg.self_play.no_touch_timeout)));
        sp.emplace("pool_fraction", json::JsonValue(float_for_json(cfg.self_play.pool_fraction)));
        sp.emplace(
            "pool_sampling",
            json::JsonValue(pool_sampling_name(cfg.self_play.pool_sampling)));
        root.emplace("self_play", json::JsonValue(std::move(sp)));
    }

    return json::JsonValue(std::move(root)).dump(pretty, 2);
}

std::vector<std::string> detect_structural_mismatches(
    const DynamicConfig& loaded,
    const DynamicStructuralMetadata& active)
{
    std::vector<std::string> warnings;
    const auto& s = loaded.structural;
    if (s.mode.has_value() && active.mode.has_value() && *s.mode != *active.mode) {
        warnings.push_back(
            "Ignoring immutable structural field 'mode' change ('" + *active.mode +
            "' -> '" + *s.mode + "')");
    }
    if (s.num_envs.has_value() && active.num_envs.has_value() &&
        *s.num_envs != *active.num_envs) {
        warnings.push_back(
            "Ignoring immutable structural field 'num_envs' change (" +
            std::to_string(*active.num_envs) + " -> " + std::to_string(*s.num_envs) + ")");
    }
    if (s.rollout_steps.has_value() && active.rollout_steps.has_value() &&
        *s.rollout_steps != *active.rollout_steps) {
        warnings.push_back(
            "Ignoring immutable structural field 'rollout_steps' change (" +
            std::to_string(*active.rollout_steps) + " -> " +
            std::to_string(*s.rollout_steps) + ")");
    }
    if (s.hidden_dim.has_value() && active.hidden_dim.has_value() &&
        *s.hidden_dim != *active.hidden_dim) {
        warnings.push_back(
            "Ignoring immutable structural field 'hidden_dim' change (" +
            std::to_string(*active.hidden_dim) + " -> " +
            std::to_string(*s.hidden_dim) + ")");
    }
    if (s.num_layers.has_value() && active.num_layers.has_value() &&
        *s.num_layers != *active.num_layers) {
        warnings.push_back(
            "Ignoring immutable structural field 'num_layers' change (" +
            std::to_string(*active.num_layers) + " -> " +
            std::to_string(*s.num_layers) + ")");
    }
    if (s.layer_norm.has_value() && active.layer_norm.has_value() &&
        *s.layer_norm != *active.layer_norm) {
        warnings.push_back(
            std::string("Ignoring immutable structural field 'layer_norm' change (") +
            (*active.layer_norm ? "true" : "false") + " -> " +
            (*s.layer_norm ? "true" : "false") + ")");
    }
    return warnings;
}

PackedDynamicConfig pack_dynamic_config(
    const DynamicConfig& cfg,
    bool has_config_update,
    bool has_rollback_request,
    int64_t rollback_request_id) noexcept
{
    PackedDynamicConfig out{};
    out.has_config_update = has_config_update ? 1U : 0U;
    out.has_rollback_request = has_rollback_request ? 1U : 0U;
    out.zero_sum = cfg.reward_weights.zero_sum ? 1U : 0U;
    out.rollback_request_id = rollback_request_id;
    out.active_config_version = cfg.version;

    out.mutator_weights[0] = cfg.mutator_weights.kickoff;
    out.mutator_weights[1] = cfg.mutator_weights.fuzzed_kickoff;
    out.mutator_weights[2] = cfg.mutator_weights.random;
    out.mutator_weights[3] = cfg.mutator_weights.shot_striker;
    out.mutator_weights[4] = cfg.mutator_weights.save_defense;
    out.mutator_weights[5] = cfg.mutator_weights.aerial;
    out.mutator_weights[6] = cfg.mutator_weights.air_dribble;
    out.mutator_weights[7] = cfg.mutator_weights.double_tap;
    out.mutator_weights[8] = cfg.mutator_weights.wall_play;
    out.mutator_weights[9] = cfg.mutator_weights.replay;
    out.mutator_weights[10] = cfg.mutator_weights.wall_air_dribble;
    out.mutator_weights[11] = cfg.mutator_weights.backboard_double_tap;
    out.mutator_weights[12] = cfg.mutator_weights.hood_flick_musty;

    out.replay_bucket_weights[0] = cfg.replay_bucket_weights.ground;
    out.replay_bucket_weights[1] = cfg.replay_bucket_weights.aerial;
    out.replay_bucket_weights[2] = cfg.replay_bucket_weights.wall;
    out.replay_bucket_weights[3] = cfg.replay_bucket_weights.save;
    out.replay_bucket_weights[4] = cfg.replay_bucket_weights.pre_goal;

    out.reward_goal = cfg.reward_weights.goal;
    out.reward_concede_scale = cfg.reward_weights.concede_scale;
    out.reward_touch = cfg.reward_weights.touch;
    out.reward_shot = cfg.reward_weights.shot;
    out.reward_save = cfg.reward_weights.save;
    out.reward_assist = cfg.reward_weights.assist;
    out.reward_velocity_ball_to_goal = cfg.reward_weights.velocity_ball_to_goal;
    out.reward_velocity_player_to_ball = cfg.reward_weights.velocity_player_to_ball;
    out.reward_align_ball_goal = cfg.reward_weights.align_ball_goal;
    out.reward_air_touch = cfg.reward_weights.air_touch;
    out.reward_air_dribble = cfg.reward_weights.air_dribble;
    out.reward_ball_speed = cfg.reward_weights.ball_speed;
    out.reward_boost_pickup = cfg.reward_weights.boost_pickup;
    out.reward_save_boost = cfg.reward_weights.save_boost;
    out.reward_demo = cfg.reward_weights.demo;
    out.reward_demoed_scale = cfg.reward_weights.demoed_scale;
    out.reward_team_spirit = cfg.reward_weights.team_spirit;
    out.reward_opponent_scale = cfg.reward_weights.opponent_scale;
    out.reward_flip_reset = cfg.reward_weights.flip_reset;
    out.reward_double_tap = cfg.reward_weights.double_tap;
    out.reward_double_tap_goal = cfg.reward_weights.double_tap_goal;
    out.reward_musty_flick = cfg.reward_weights.musty_flick;
    out.reward_mechanical_goal = cfg.reward_weights.mechanical_goal;
    out.reward_air_time = cfg.reward_weights.air_time;
    out.penalty_spin_without_touch = cfg.penalty_weights.spin_without_touch;
    out.self_play_pool_fraction = cfg.self_play.pool_fraction;
    out.pool_sampling = static_cast<uint8_t>(cfg.self_play.pool_sampling);

    out.ppo_lr = cfg.ppo.lr;
    out.ppo_policy_lr = cfg.ppo.policy_lr;
    out.ppo_critic_lr = cfg.ppo.critic_lr;
    out.ppo_shared_head_lr = cfg.ppo.shared_head_lr;
    out.ppo_ent_coef = cfg.ppo.ent_coef;
    out.ppo_gamma = cfg.ppo.gamma;
    out.ppo_gae_lambda = cfg.ppo.gae_lambda;
    out.ppo_clip_range = cfg.ppo.clip_range;
    out.ppo_epochs = static_cast<int32_t>(cfg.ppo.epochs);
    out.ppo_minibatch_size = cfg.ppo.minibatch_size;
    out.ppo_vf_coef = cfg.ppo.vf_coef;
    out.ppo_max_grad_norm = cfg.ppo.max_grad_norm;

    out.self_play_chance = cfg.self_play.chance;
    out.self_play_snapshot_interval = cfg.self_play.snapshot_interval;
    out.self_play_timeout_seconds = cfg.self_play.timeout_seconds;
    out.self_play_no_touch_timeout = cfg.self_play.no_touch_timeout;

    return out;
}

DynamicConfig unpack_dynamic_config(const PackedDynamicConfig& packed) {
    DynamicConfig cfg{};
    cfg.version = packed.active_config_version;

    cfg.mutator_weights.kickoff = packed.mutator_weights[0];
    cfg.mutator_weights.fuzzed_kickoff = packed.mutator_weights[1];
    cfg.mutator_weights.random = packed.mutator_weights[2];
    cfg.mutator_weights.shot_striker = packed.mutator_weights[3];
    cfg.mutator_weights.save_defense = packed.mutator_weights[4];
    cfg.mutator_weights.aerial = packed.mutator_weights[5];
    cfg.mutator_weights.air_dribble = packed.mutator_weights[6];
    cfg.mutator_weights.double_tap = packed.mutator_weights[7];
    cfg.mutator_weights.wall_play = packed.mutator_weights[8];
    cfg.mutator_weights.replay = packed.mutator_weights[9];
    cfg.mutator_weights.wall_air_dribble = packed.mutator_weights[10];
    cfg.mutator_weights.backboard_double_tap = packed.mutator_weights[11];
    cfg.mutator_weights.hood_flick_musty = packed.mutator_weights[12];

    cfg.replay_bucket_weights.ground = packed.replay_bucket_weights[0];
    cfg.replay_bucket_weights.aerial = packed.replay_bucket_weights[1];
    cfg.replay_bucket_weights.wall = packed.replay_bucket_weights[2];
    cfg.replay_bucket_weights.save = packed.replay_bucket_weights[3];
    cfg.replay_bucket_weights.pre_goal = packed.replay_bucket_weights[4];

    cfg.reward_weights.goal = packed.reward_goal;
    cfg.reward_weights.concede_scale = packed.reward_concede_scale;
    cfg.reward_weights.touch = packed.reward_touch;
    cfg.reward_weights.shot = packed.reward_shot;
    cfg.reward_weights.save = packed.reward_save;
    cfg.reward_weights.assist = packed.reward_assist;
    cfg.reward_weights.velocity_ball_to_goal = packed.reward_velocity_ball_to_goal;
    cfg.reward_weights.velocity_player_to_ball = packed.reward_velocity_player_to_ball;
    cfg.reward_weights.align_ball_goal = packed.reward_align_ball_goal;
    cfg.reward_weights.air_touch = packed.reward_air_touch;
    cfg.reward_weights.air_dribble = packed.reward_air_dribble;
    cfg.reward_weights.ball_speed = packed.reward_ball_speed;
    cfg.reward_weights.boost_pickup = packed.reward_boost_pickup;
    cfg.reward_weights.save_boost = packed.reward_save_boost;
    cfg.reward_weights.demo = packed.reward_demo;
    cfg.reward_weights.demoed_scale = packed.reward_demoed_scale;
    cfg.reward_weights.zero_sum = (packed.zero_sum != 0);
    cfg.reward_weights.team_spirit = packed.reward_team_spirit;
    cfg.reward_weights.opponent_scale = packed.reward_opponent_scale;
    cfg.reward_weights.flip_reset = packed.reward_flip_reset;
    cfg.reward_weights.double_tap = packed.reward_double_tap;
    cfg.reward_weights.double_tap_goal = packed.reward_double_tap_goal;
    cfg.reward_weights.musty_flick = packed.reward_musty_flick;
    cfg.reward_weights.mechanical_goal = packed.reward_mechanical_goal;
    cfg.reward_weights.air_time = packed.reward_air_time;
    cfg.penalty_weights.spin_without_touch = packed.penalty_spin_without_touch;
    cfg.self_play.pool_fraction = packed.self_play_pool_fraction;
    cfg.self_play.pool_sampling =
        packed.pool_sampling <= static_cast<uint8_t>(PoolSampling::Weighted)
            ? static_cast<PoolSampling>(packed.pool_sampling)
            : PoolSampling::Uniform;

    cfg.ppo.lr = packed.ppo_lr;
    cfg.ppo.policy_lr = packed.ppo_policy_lr;
    cfg.ppo.critic_lr = packed.ppo_critic_lr;
    cfg.ppo.shared_head_lr = packed.ppo_shared_head_lr;
    cfg.ppo.ent_coef = packed.ppo_ent_coef;
    cfg.ppo.gamma = packed.ppo_gamma;
    cfg.ppo.gae_lambda = packed.ppo_gae_lambda;
    cfg.ppo.clip_range = packed.ppo_clip_range;
    cfg.ppo.epochs = static_cast<int>(packed.ppo_epochs);
    cfg.ppo.minibatch_size = packed.ppo_minibatch_size;
    cfg.ppo.vf_coef = packed.ppo_vf_coef;
    cfg.ppo.max_grad_norm = packed.ppo_max_grad_norm;

    cfg.self_play.chance = packed.self_play_chance;
    cfg.self_play.snapshot_interval = packed.self_play_snapshot_interval;
    cfg.self_play.timeout_seconds = packed.self_play_timeout_seconds;
    cfg.self_play.no_touch_timeout = packed.self_play_no_touch_timeout;

    clamp_dynamic_config(cfg);
    return cfg;
}

MutatorWeights to_mutator_weights(const DynamicConfig& cfg) noexcept {
    MutatorWeights out{};
    out.weights[0] = cfg.mutator_weights.kickoff;
    out.weights[1] = cfg.mutator_weights.fuzzed_kickoff;
    out.weights[2] = cfg.mutator_weights.random;
    out.weights[3] = cfg.mutator_weights.shot_striker;
    out.weights[4] = cfg.mutator_weights.save_defense;
    out.weights[5] = cfg.mutator_weights.aerial;
    out.weights[6] = cfg.mutator_weights.air_dribble;
    out.weights[7] = cfg.mutator_weights.double_tap;
    out.weights[8] = cfg.mutator_weights.wall_play;
    out.weights[9] = cfg.mutator_weights.replay;
    out.weights[10] = cfg.mutator_weights.wall_air_dribble;
    out.weights[11] = cfg.mutator_weights.backboard_double_tap;
    out.weights[12] = cfg.mutator_weights.hood_flick_musty;
    return out;
}

ReplayBucketWeights to_replay_bucket_weights(const DynamicConfig& cfg) noexcept {
    ReplayBucketWeights out{};
    out.weights[0] = cfg.replay_bucket_weights.ground;
    out.weights[1] = cfg.replay_bucket_weights.aerial;
    out.weights[2] = cfg.replay_bucket_weights.wall;
    out.weights[3] = cfg.replay_bucket_weights.save;
    out.weights[4] = cfg.replay_bucket_weights.pre_goal;
    return out;
}

RewardConfig to_reward_config(const DynamicConfig& cfg) noexcept {
    RewardConfig out{};
    TerminalConfig unused_term{};
    apply_dynamic_config(cfg, out, unused_term);
    return out;
}

TerminalConfig to_terminal_config(const DynamicConfig& cfg) noexcept {
    RewardConfig unused_rew{};
    TerminalConfig out{};
    apply_dynamic_config(cfg, unused_rew, out);
    return out;
}

void apply_dynamic_config(
    const DynamicConfig& cfg,
    RewardConfig& reward_cfg,
    TerminalConfig& terminal_cfg) noexcept
{
    const auto& rw = cfg.reward_weights;
    reward_cfg.goal.weight = rw.goal;
    reward_cfg.goal.concede_scale = rw.concede_scale;

    reward_cfg.touch.weight = rw.touch;

    reward_cfg.event.shot_w = rw.shot;
    reward_cfg.event.save_w = rw.save;
    reward_cfg.event.assist_w = rw.assist;
    reward_cfg.event.weight =
        (rw.shot != 0.0f || rw.save != 0.0f || rw.assist != 0.0f) ? 1.0f : 0.0f;

    reward_cfg.velocity_ball_to_goal.weight = rw.velocity_ball_to_goal;
    reward_cfg.velocity_player_to_ball.weight = rw.velocity_player_to_ball;
    reward_cfg.align_ball_goal.weight = rw.align_ball_goal;
    reward_cfg.air_touch.weight = rw.air_touch;
    reward_cfg.air_dribble.weight = rw.air_dribble;
    reward_cfg.ball_speed.weight = rw.ball_speed;
    reward_cfg.boost_pickup.weight = rw.boost_pickup;
    reward_cfg.save_boost.weight = rw.save_boost;
    reward_cfg.demo.weight = rw.demo;
    reward_cfg.demo.demoed_scale = rw.demoed_scale;

    reward_cfg.flip_reset.weight = rw.flip_reset;
    reward_cfg.double_tap.weight = rw.double_tap;
    reward_cfg.double_tap_goal.weight = rw.double_tap_goal;
    reward_cfg.musty_flick.weight = rw.musty_flick;
    reward_cfg.mechanical_goal.weight = rw.mechanical_goal;
    reward_cfg.air_time.weight = rw.air_time;
    reward_cfg.penalty_spin_without_touch.weight = cfg.penalty_weights.spin_without_touch;

    const ZeroSumTermConfig zs{rw.zero_sum, rw.team_spirit, rw.opponent_scale};
    reward_cfg.touch.zero_sum = zs;
    reward_cfg.event.zero_sum = zs;
    reward_cfg.velocity_ball_to_goal.zero_sum = zs;
    reward_cfg.velocity_player_to_ball.zero_sum = zs;
    reward_cfg.align_ball_goal.zero_sum = zs;
    reward_cfg.save_boost.zero_sum = zs;
    reward_cfg.air_touch.zero_sum = zs;
    reward_cfg.air_dribble.zero_sum = zs;
    reward_cfg.ball_speed.zero_sum = zs;
    reward_cfg.boost_pickup.zero_sum = zs;
    reward_cfg.demo.zero_sum = zs;
    reward_cfg.flip_reset.zero_sum = zs;
    reward_cfg.double_tap.zero_sum = zs;
    reward_cfg.double_tap_goal.zero_sum = zs;
    reward_cfg.musty_flick.zero_sum = zs;
    reward_cfg.mechanical_goal.zero_sum = zs;
    reward_cfg.air_time.zero_sum = zs;
    reward_cfg.penalty_spin_without_touch.zero_sum = zs;

    terminal_cfg.use_timeout = (cfg.self_play.timeout_seconds > 0.0f);
    terminal_cfg.timeout_seconds = cfg.self_play.timeout_seconds;
    terminal_cfg.use_no_touch = (cfg.self_play.no_touch_timeout > 0.0f);
    terminal_cfg.no_touch_max_time = cfg.self_play.no_touch_timeout;
}

} // namespace gigalearn_cuda
