// Phase 5B W2.1: IDG1 labelled-transition generator.
//
// gigalearn_cuda_id_data generates (s_t, s_{t+1}, a_t) transitions from the
// GPU simulator (GpuEnvSet + the 13 curriculum state setters) and writes them
// as IDG1 shards + manifest.json matching tools/imit/contracts.py exactly.
//
// Offline tool: host<->device copies are intentionally allowed here (this is
// not the RL hot path).  Determinism: the CPU action sampler uses
// std::mt19937_64 seeded from --seed and the simulator uses the same seed for
// its Philox RNG; no wall-clock data is written into shard bytes.

#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/env_set.cuh"

#include <rocketsim_cuda/types/ball_state.cuh>
#include <rocketsim_cuda/types/car_state.cuh>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace ggl = gigalearn_cuda;

// ---------------------------------------------------------------------------
// Constants / shared contract values
// ---------------------------------------------------------------------------
constexpr const char* kGeneratorName = "gigalearn_cuda_id_data";
constexpr const char* kGeneratorVersion = "1.0.0";
constexpr const char* kFormatName = "IDG1-DATASET";
constexpr int kFormatVersion = 1;
constexpr double kTickRate = 120.0;
constexpr uint32_t kNumActions = 90;
constexpr uint32_t kBallFloats = 9;
constexpr uint32_t kCarFloats = 14;
constexpr uint32_t kNumMutators = 13;

struct MutatorSpec {
    const char* name;
    const char* enum_name;
};

// Order matches gigalearn_cuda::MutatorWeights::weights[0..12] and the
// WeightedCurriculum index mapping in src/state_setter.cu.
constexpr std::array<MutatorSpec, kNumMutators> kMutatorSpecs = {{
    {"kickoff", "KickoffState"},
    {"fuzzed_kickoff", "FuzzedKickoffState"},
    {"random", "RandomState"},
    {"shot_striker", "ShotStrikerState"},
    {"save_defense", "SaveDefenseState"},
    {"aerial", "AerialState"},
    {"air_dribble", "AirDribbleSetupState"},
    {"double_tap", "DoubleTapSetupState"},
    {"wall_play", "WallPlayState"},
    {"replay", "ReplayState"},
    {"wall_air_dribble", "WallAirDribbleState"},
    {"backboard_double_tap", "BackboardDoubleTapState"},
    {"hood_flick_musty", "HoodFlickMustyState"},
}};

std::array<float, kNumMutators> default_mutator_weights() {
    // Mixed weights favoring aerial/setup mechanics plus a little kickoff /
    // random / basic play so all mutators contribute variety.
    return {0.5f,  // kickoff
            0.5f,  // fuzzed_kickoff
            0.5f,  // random
            0.5f,  // shot_striker
            0.5f,  // save_defense
            2.0f,  // aerial
            2.0f,  // air_dribble
            1.0f,  // double_tap
            1.0f,  // wall_play
            0.5f,  // replay (masked to 0 by env when no replay file is loaded)
            2.0f,  // wall_air_dribble
            2.0f,  // backboard_double_tap
            2.0f   // hood_flick_musty
    };
}

// ---------------------------------------------------------------------------
// Small JSON / formatting helpers
// ---------------------------------------------------------------------------
std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (const unsigned char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20U) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string format_float(float v) {
    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss << std::setprecision(9) << v;
    return ss.str();
}

std::string format_double(double v) {
    std::ostringstream ss;
    ss.imbue(std::locale::classic());
    ss << std::setprecision(17) << v;
    return ss.str();
}

std::string mutator_weights_json(const std::array<float, kNumMutators>& weights) {
    std::string out = "{";
    for (uint32_t i = 0; i < kNumMutators; ++i) {
        if (i != 0) out += ",";
        out += json_escape(kMutatorSpecs[i].name);
        out += ":";
        out += format_float(weights[i]);
    }
    out += "}";
    return out;
}

std::string utc_timestamp_now() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    if (gmtime_s(&tm, &now) != 0) {
        return "1970-01-01T00:00:00Z";
    }
#else
    if (gmtime_r(&now, &tm) == nullptr) {
        return "1970-01-01T00:00:00Z";
    }
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm) == 0) {
        return "1970-01-01T00:00:00Z";
    }
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// SHA-256 (self-contained; avoids external crypto dependency)
// ---------------------------------------------------------------------------
class Sha256 {
public:
    void update(const void* data, std::size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        bitlen_ += static_cast<uint64_t>(len) * 8ULL;
        while (len > 0) {
            const std::size_t take = std::min<std::size_t>(len, sizeof(buf_) - buflen_);
            std::memcpy(buf_ + buflen_, p, take);
            buflen_ += take;
            p += take;
            len -= take;
            if (buflen_ == 64U) {
                transform(buf_);
                buflen_ = 0;
            }
        }
    }

    std::array<uint8_t, 32> finish() {
        const uint64_t total_bits = bitlen_;
        const uint8_t one = 0x80U;
        update(&one, 1);
        const uint8_t zero = 0;
        while (buflen_ != 56U) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFULL);
        }
        update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<std::size_t>(i) * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFU);
            out[static_cast<std::size_t>(i) * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFU);
            out[static_cast<std::size_t>(i) * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFU);
            out[static_cast<std::size_t>(i) * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFU);
        }
        return out;
    }

    static std::string hex(const std::array<uint8_t, 32>& digest) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.resize(64);
        for (std::size_t i = 0; i < 32; ++i) {
            out[2 * i] = kHex[(digest[i] >> 4) & 0xFU];
            out[2 * i + 1] = kHex[digest[i] & 0xFU];
        }
        return out;
    }

    static std::string sha256_bytes(const void* data, std::size_t len) {
        Sha256 h;
        h.update(data, len);
        return hex(h.finish());
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32U - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
            0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
            0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
            0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
            0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
            0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
            0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
            0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
            0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
            0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
            0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
            0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
            0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    uint64_t bitlen_ = 0;
    uint8_t buf_[64] = {};
    std::size_t buflen_ = 0;
};

void write_bytes_atomic(const fs::path& path, const std::vector<uint8_t>& blob) {
    if (!path.parent_path().empty()) {
        fs::create_directories(path.parent_path());
    }
    fs::path tmp = path;
    tmp += ".tmp";
    try {
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) {
                throw std::runtime_error("cannot open temp file for writing: " + tmp.string());
            }
            if (!blob.empty()) {
                f.write(reinterpret_cast<const char*>(blob.data()),
                        static_cast<std::streamsize>(blob.size()));
            }
            f.flush();
            if (!f) {
                throw std::runtime_error("write failed for temp file: " + tmp.string());
            }
        }
        std::error_code ec;
        fs::rename(tmp, path, ec);
        if (ec) {
            // Windows std::filesystem::rename may refuse to replace an existing target.
            std::error_code rm_ec;
            fs::remove(path, rm_ec);
            ec.clear();
            fs::rename(tmp, path, ec);
            if (ec) {
                throw std::runtime_error(
                    "atomic rename failed for " + path.string() + ": " + ec.message());
            }
        }
    } catch (...) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        throw;
    }
}

void write_text_atomic(const fs::path& path, const std::string& text) {
    std::vector<uint8_t> bytes(text.begin(), text.end());
    write_bytes_atomic(path, bytes);
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
struct CliOptions {
    std::string mode = "1v1";
    uint32_t num_envs = 64;
    uint64_t steps = 20000;   // total recorded per-agent transitions (rows)
    std::string out;
    uint64_t seed = 42;
    uint32_t tick_skip = 8;
    uint64_t shard_size = 200000;
    bool overwrite = false;
    bool show_help = false;
    bool has_mutator_weights = false;
    std::array<float, kNumMutators> mutator_weights = default_mutator_weights();
};

void print_help(std::ostream& os) {
    os << "gigalearn_cuda_id_data - IDG1 labelled-transition generator (Phase 5B W2.1)\n"
          "\n"
          "Generates (s_t, s_{t+1}, a_t) transitions from GpuEnvSet using\n"
          "StateSetterMode::WeightedCurriculum over the 13 mutators and writes\n"
          "IDG1 shards + manifest.json (tools/imit/contracts.py contract).\n"
          "\n"
          "USAGE:\n"
          "  gigalearn_cuda_id_data --out <dir> [options]\n"
          "\n"
          "OPTIONS:\n"
          "  --mode <1v0|1v1|2v2|3v3>   Game mode / cars per env (default: 1v1)\n"
          "  --num-envs <N>             Parallel simulator environments (default: 64)\n"
          "  --steps <S>                TOTAL recorded per-agent transitions (rows) to emit\n"
          "                             (default: 20000). NOTE: this is the total number of\n"
          "                             rows (one per env/car transition), NOT environment\n"
          "                             steps. Manifest records steps_is_total_transitions=true.\n"
          "  --out <dir>                Output directory (required). Resume: if\n"
          "                             <dir>/manifest.json already holds a valid dataset with\n"
          "                             total_transitions >= --steps for the same mode, exits 0;\n"
          "                             otherwise fails unless --overwrite is given.\n"
          "  --seed <u64>               Seed for simulator RNG and CPU action sampler (default: 42)\n"
          "  --tick-skip <K>            Simulator ticks per recorded transition (default: 8; dt=K/120 s)\n"
          "  --shard-size <rows>        Max rows per IDG1 shard (default: 200000)\n"
          "  --mutator-weights <list>   Comma-separated exact mutator weights, e.g.\n"
          "                             \"kickoff=0.5,aerial=2\". Unspecified mutators become 0.\n"
          "                             Names: kickoff, fuzzed_kickoff, random, shot_striker,\n"
          "                             save_defense, aerial, air_dribble, double_tap, wall_play,\n"
          "                             replay, wall_air_dribble, backboard_double_tap,\n"
          "                             hood_flick_musty.\n"
          "                             Default: kickoff=0.5, fuzzed_kickoff=0.5, random=0.5,\n"
          "                             shot_striker=0.5, save_defense=0.5, aerial=2, air_dribble=2,\n"
          "                             double_tap=1, wall_play=1, replay=0.5, wall_air_dribble=2,\n"
          "                             backboard_double_tap=2, hood_flick_musty=2.\n"
          "  --overwrite                Regenerate even if a valid manifest already exists\n"
          "  -h, --help                 Show this help\n"
          "\n"
          "SEMANTICS:\n"
          "  * Actions are sampled uniformly over each car's valid action mask\n"
          "    (GpuEnvSet::action_masks, 90 canonical actions) with std::mt19937_64(seed).\n"
          "  * Rows are emitted per (env step, car agent): states/next_states are the\n"
          "    canonical env state repeated for each car; actions[row] is that car's action;\n"
          "    agent_idx is its canonical car slot; mutator_id is stored as 0 (not tracked by\n"
          "    the GPU weighted sampler).\n"
          "  * Canonical car order: Blue (team 0) cars first, then Orange (team 1). The\n"
          "    simulator's interleaved slots (slot&1 = team) are reordered explicitly.\n"
          "  * State layout F = 9 + 14*C: ball [pos xyz, vel xyz, ang_vel xyz]; each car\n"
          "    [pos xyz, vel xyz, quat wxyz (normalized), ang_vel xyz, boost].\n"
          "  * Transitions where the env reset/terminated/truncated or any state float is\n"
          "    non-finite are skipped (envs are reset with the weighted state setter).\n"
          "  * replay mutator needs a replay dataset; without one it is masked to 0 by GpuEnvSet.\n"
          "  * Same args/seed => identical shard bytes; created_utc only appears in manifest.json.\n";
}

uint64_t parse_u64_strict(const std::string& text, const std::string& flag) {
    if (text.empty() || text[0] == '-') {
        throw std::invalid_argument("invalid unsigned integer for " + flag + ": '" + text + "'");
    }
    std::size_t pos = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &pos, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid unsigned integer for " + flag + ": '" + text + "'");
    }
    if (pos != text.size()) {
        throw std::invalid_argument("invalid unsigned integer for " + flag + ": '" + text + "'");
    }
    return static_cast<uint64_t>(value);
}

uint32_t parse_u32_strict(const std::string& text, const std::string& flag) {
    const uint64_t v = parse_u64_strict(text, flag);
    if (v > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("value out of range for " + flag + ": '" + text + "'");
    }
    return static_cast<uint32_t>(v);
}

std::string trim_copy(std::string_view s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return std::string(s.substr(b, e - b));
}

std::array<float, kNumMutators> parse_mutator_weights(const std::string& text) {
    std::array<float, kNumMutators> weights{};
    weights.fill(0.0f);
    bool any = false;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t comma = text.find(',', start);
        const std::string token = trim_copy(
            std::string_view(text).substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (!token.empty()) {
            const std::size_t eq = token.find('=');
            if (eq == std::string::npos) {
                throw std::invalid_argument("mutator weight entry missing '=': '" + token + "'");
            }
            const std::string name = trim_copy(std::string_view(token).substr(0, eq));
            const std::string val_text = trim_copy(std::string_view(token).substr(eq + 1));
            int found = -1;
            for (uint32_t i = 0; i < kNumMutators; ++i) {
                if (name == kMutatorSpecs[i].name) {
                    found = static_cast<int>(i);
                    break;
                }
            }
            if (found < 0) {
                throw std::invalid_argument("unknown mutator name '" + name + "'");
            }
            std::size_t pos = 0;
            float value = 0.0f;
            try {
                value = std::stof(val_text, &pos);
            } catch (const std::exception&) {
                throw std::invalid_argument("invalid weight for '" + name + "': '" + val_text + "'");
            }
            if (pos != val_text.size() || !std::isfinite(value) || value < 0.0f) {
                throw std::invalid_argument(
                    "weight for '" + name + "' must be a finite value >= 0, got '" + val_text + "'");
            }
            weights[static_cast<std::size_t>(found)] = value;
            any = true;
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (!any) {
        throw std::invalid_argument("--mutator-weights must contain at least one name=value entry");
    }
    float sum = 0.0f;
    for (float w : weights) sum += w;
    if (!(sum > 0.0f)) {
        throw std::invalid_argument("--mutator-weights sum must be > 0");
    }
    return weights;
}

CliOptions parse_cli(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string raw = argv[i];
        std::string key = raw;
        std::string inline_value;
        bool has_inline_value = false;
        if (raw.rfind("--", 0) == 0) {
            const std::size_t eq = raw.find('=');
            if (eq != std::string::npos) {
                key = raw.substr(0, eq);
                inline_value = raw.substr(eq + 1);
                has_inline_value = true;
            }
        }
        const auto take_value = [&]() -> std::string {
            if (has_inline_value) return inline_value;
            if (i + 1 >= argc) {
                throw std::invalid_argument("missing value for " + key);
            }
            return std::string(argv[++i]);
        };

        if (key == "-h" || key == "--help") {
            opts.show_help = true;
            return opts;
        } else if (key == "--mode") {
            opts.mode = take_value();
        } else if (key == "--num-envs") {
            const uint64_t v = parse_u64_strict(take_value(), key);
            if (v < 1 || v > 100000) {
                throw std::invalid_argument("--num-envs must be in [1, 100000]");
            }
            opts.num_envs = static_cast<uint32_t>(v);
        } else if (key == "--steps") {
            opts.steps = parse_u64_strict(take_value(), key);
            if (opts.steps < 1) {
                throw std::invalid_argument("--steps must be >= 1");
            }
        } else if (key == "--out") {
            opts.out = take_value();
            if (opts.out.empty()) {
                throw std::invalid_argument("--out must not be empty");
            }
        } else if (key == "--seed") {
            opts.seed = parse_u64_strict(take_value(), key);
        } else if (key == "--tick-skip") {
            opts.tick_skip = parse_u32_strict(take_value(), key);
            if (opts.tick_skip < 1) {
                throw std::invalid_argument("--tick-skip must be >= 1");
            }
        } else if (key == "--shard-size") {
            opts.shard_size = parse_u64_strict(take_value(), key);
            if (opts.shard_size < 1) {
                throw std::invalid_argument("--shard-size must be >= 1");
            }
        } else if (key == "--mutator-weights") {
            opts.mutator_weights = parse_mutator_weights(take_value());
            opts.has_mutator_weights = true;
        } else if (key == "--overwrite") {
            if (has_inline_value) {
                throw std::invalid_argument("--overwrite does not take a value");
            }
            opts.overwrite = true;
        } else {
            throw std::invalid_argument("unknown option: " + raw);
        }
    }
    if (opts.out.empty()) {
        throw std::invalid_argument("--out <dir> is required");
    }
    return opts;
}

// ---------------------------------------------------------------------------
// State row construction (canonical blue-then-orange order)
// ---------------------------------------------------------------------------
bool build_canonical_state_row(
    const rocketsim_cuda::BallStatePOD& ball,
    const rocketsim_cuda::CarStatePOD* cars,
    uint32_t cars_per_env,
    std::vector<float>& out)
{
    const std::size_t floats = static_cast<std::size_t>(kBallFloats) +
                               static_cast<std::size_t>(kCarFloats) * cars_per_env;
    out.resize(floats);
    float* const dst = out.data();

    const float ball_vals[kBallFloats] = {
        ball.pos.x, ball.pos.y, ball.pos.z,
        ball.vel.x, ball.vel.y, ball.vel.z,
        ball.ang_vel.x, ball.ang_vel.y, ball.ang_vel.z,
    };
    for (uint32_t i = 0; i < kBallFloats; ++i) {
        if (!std::isfinite(ball_vals[i])) return false;
        dst[i] = ball_vals[i];
    }

    if (cars_per_env == 1U) {
        const rocketsim_cuda::CarStatePOD& car = cars[0];
        if (car.team != 0U) return false;
        float* const cdst = dst + kBallFloats;
        const float pre[6] = {
            car.pos.x, car.pos.y, car.pos.z,
            car.vel.x, car.vel.y, car.vel.z,
        };
        for (uint32_t i = 0; i < 6; ++i) {
            if (!std::isfinite(pre[i])) return false;
            cdst[i] = pre[i];
        }
        float qw = car.quat.w;
        float qx = car.quat.x;
        float qy = car.quat.y;
        float qz = car.quat.z;
        if (!std::isfinite(qw) || !std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz)) {
            return false;
        }
        const double qnorm = std::sqrt(
            static_cast<double>(qw) * qw + static_cast<double>(qx) * qx +
            static_cast<double>(qy) * qy + static_cast<double>(qz) * qz);
        if (!std::isfinite(qnorm) || qnorm <= 1e-6) {
            qw = 1.0f;
            qx = 0.0f;
            qy = 0.0f;
            qz = 0.0f;
        } else {
            const double inv = 1.0 / qnorm;
            qw = static_cast<float>(qw * inv);
            qx = static_cast<float>(qx * inv);
            qy = static_cast<float>(qy * inv);
            qz = static_cast<float>(qz * inv);
        }
        const float post[7] = {
            qw, qx, qy, qz,
            car.ang_vel.x, car.ang_vel.y, car.ang_vel.z,
        };
        for (uint32_t i = 0; i < 7; ++i) {
            if (!std::isfinite(post[i])) return false;
            cdst[6 + i] = post[i];
        }
        if (!std::isfinite(car.boost)) return false;
        cdst[13] = car.boost;
        return true;
    }

    // RocketSim/GpuEnvSet assign teams interleaved: slot c has team=c&1 and
    // team_car_idx=c/2. Canonical order is Blue (team 0) cars 0..half-1, then
    // Orange (team 1) cars 0..half-1. Map canonical -> simulator source slot.
    if ((cars_per_env % 2U) != 0U) {
        return false;
    }
    const uint32_t half = cars_per_env / 2U;
    for (uint32_t canon = 0; canon < cars_per_env; ++canon) {
        const uint32_t team = canon / half;
        const uint32_t team_car_idx = canon % half;
        const uint32_t src = team_car_idx * 2U + team;
        if (src >= cars_per_env) return false;
        const rocketsim_cuda::CarStatePOD& car = cars[src];
        if (static_cast<uint32_t>(car.team) != team) return false;

        float* const cdst = dst + kBallFloats + static_cast<std::size_t>(canon) * kCarFloats;
        const float pre[6] = {
            car.pos.x, car.pos.y, car.pos.z,
            car.vel.x, car.vel.y, car.vel.z,
        };
        for (uint32_t i = 0; i < 6; ++i) {
            if (!std::isfinite(pre[i])) return false;
            cdst[i] = pre[i];
        }
        float qw = car.quat.w;
        float qx = car.quat.x;
        float qy = car.quat.y;
        float qz = car.quat.z;
        if (!std::isfinite(qw) || !std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz)) {
            return false;
        }
        const double qnorm = std::sqrt(
            static_cast<double>(qw) * qw + static_cast<double>(qx) * qx +
            static_cast<double>(qy) * qy + static_cast<double>(qz) * qz);
        if (!std::isfinite(qnorm) || qnorm <= 1e-6) {
            qw = 1.0f;
            qx = 0.0f;
            qy = 0.0f;
            qz = 0.0f;
        } else {
            const double inv = 1.0 / qnorm;
            qw = static_cast<float>(qw * inv);
            qx = static_cast<float>(qx * inv);
            qy = static_cast<float>(qy * inv);
            qz = static_cast<float>(qz * inv);
        }
        const float post[7] = {
            qw, qx, qy, qz,
            car.ang_vel.x, car.ang_vel.y, car.ang_vel.z,
        };
        for (uint32_t i = 0; i < 7; ++i) {
            if (!std::isfinite(post[i])) return false;
            cdst[6 + i] = post[i];
        }
        if (!std::isfinite(car.boost)) return false;
        cdst[13] = car.boost;
    }
    return true;
}

// Map canonical car slot -> simulator source slot (for actions).
uint32_t canonical_to_source_slot(uint32_t canon, uint32_t cars_per_env) {
    if (cars_per_env <= 1U) return 0U;
    const uint32_t half = cars_per_env / 2U;
    const uint32_t team = canon / half;
    const uint32_t team_car_idx = canon % half;
    return team_car_idx * 2U + team;
}

// ---------------------------------------------------------------------------
// Shard + manifest writing
// ---------------------------------------------------------------------------
struct DatasetMeta {
    std::string mode;
    uint32_t cars_per_env = 2;
    uint32_t floats_per_state = 37;
    uint32_t tick_skip = 8;
    uint64_t seed = 42;
    uint32_t num_envs = 64;
    uint64_t shard_size = 200000;
    std::array<float, kNumMutators> mutator_weights{};
};

struct ShardBuffers {
    std::vector<float> states;
    std::vector<float> next_states;
    std::vector<uint8_t> actions;
    std::vector<uint8_t> mutator_id;
    std::vector<uint8_t> agent_idx;

    void reserve_rows(uint64_t rows, uint32_t floats_per_state) {
        const std::size_t r = static_cast<std::size_t>(rows);
        const std::size_t f = static_cast<std::size_t>(floats_per_state);
        states.reserve(r * f);
        next_states.reserve(r * f);
        actions.reserve(r);
        mutator_id.reserve(r);
        agent_idx.reserve(r);
    }

    void clear() {
        states.clear();
        next_states.clear();
        actions.clear();
        mutator_id.clear();
        agent_idx.clear();
    }

    [[nodiscard]] std::size_t rows() const noexcept { return actions.size(); }
};

struct ShardRecord {
    std::string file;
    uint64_t num_transitions = 0;
    uint64_t bytes = 0;
    std::string sha256;
};

std::string build_shard_meta_json(const DatasetMeta& meta, uint64_t shard_id, uint64_t num_transitions) {
    const double dt = static_cast<double>(meta.tick_skip) / kTickRate;
    const double resample_hz = kTickRate / static_cast<double>(meta.tick_skip);
    std::string m = "{";
    m += "\"action_sampling\":\"uniform_over_valid_action_mask\",";
    m += "\"car_order\":\"blue_then_orange_canonical\",";
    m += "\"car_order_note\":\"states/next_states cars are ordered Blue (team 0) first then Orange (team 1); agent_idx is the canonical slot in this order (simulator interleaved slot&1 layout reordered)\",";
    m += "\"cars_per_env\":" + std::to_string(meta.cars_per_env) + ",";
    m += "\"dt\":" + format_double(dt) + ",";
    m += "\"floats_per_state\":" + std::to_string(meta.floats_per_state) + ",";
    m += "\"format\":" + json_escape(kFormatName) + ",";
    m += "\"format_version\":" + std::to_string(kFormatVersion) + ",";
    m += "\"generator\":" + json_escape(kGeneratorName) + ",";
    m += "\"generator_version\":" + json_escape(kGeneratorVersion) + ",";
    m += "\"mode\":" + json_escape(meta.mode) + ",";
    m += "\"mutator_id_note\":\"0 = not tracked by GPU weighted sampler\",";
    m += "\"mutator_weights\":" + mutator_weights_json(meta.mutator_weights) + ",";
    m += "\"num_envs\":" + std::to_string(meta.num_envs) + ",";
    m += "\"num_transitions\":" + std::to_string(num_transitions) + ",";
    m += "\"resample_hz\":" + format_double(resample_hz) + ",";
    m += "\"seed\":" + std::to_string(meta.seed) + ",";
    m += "\"shard_id\":" + std::to_string(shard_id) + ",";
    m += "\"state_layout\":\"ball[9]=pos xyz,vel xyz,ang_vel xyz; car[14]=pos xyz,vel xyz,quat wxyz,ang_vel xyz,boost\",";
    m += "\"steps_is_total_transitions\":true,";
    m += "\"tick_rate\":" + format_double(kTickRate) + ",";
    m += "\"tick_skip\":" + std::to_string(meta.tick_skip);
    m += "}";
    return m;
}

ShardRecord write_shard_file(
    const fs::path& out_dir,
    uint64_t shard_id,
    const ShardBuffers& shard,
    const DatasetMeta& meta)
{
    const uint64_t rows = static_cast<uint64_t>(shard.rows());
    const uint64_t f = static_cast<uint64_t>(meta.floats_per_state);
    if (rows == 0) {
        throw std::logic_error("attempted to write an empty IDG1 shard");
    }
    const uint64_t states_nbytes = rows * f * sizeof(float);
    const uint64_t next_nbytes = states_nbytes;
    const uint64_t actions_nbytes = rows * sizeof(uint8_t);
    const uint64_t mutator_nbytes = rows * sizeof(uint8_t);
    const uint64_t agent_nbytes = rows * sizeof(uint8_t);
    const uint64_t payload_bytes = states_nbytes + next_nbytes + actions_nbytes +
                                   mutator_nbytes + agent_nbytes;

    const std::string meta_json = build_shard_meta_json(meta, shard_id, rows);

    std::string header = "{";
    header += "\"fields\":[";
    header += "{\"name\":\"states\",\"dtype\":\"<f4\",\"shape\":[" + std::to_string(rows) + "," +
              std::to_string(f) + "],\"offset\":0,\"nbytes\":" + std::to_string(states_nbytes) + "},";
    header += "{\"name\":\"next_states\",\"dtype\":\"<f4\",\"shape\":[" + std::to_string(rows) + "," +
              std::to_string(f) + "],\"offset\":" + std::to_string(states_nbytes) +
              ",\"nbytes\":" + std::to_string(next_nbytes) + "},";
    header += "{\"name\":\"actions\",\"dtype\":\"<u1\",\"shape\":[" + std::to_string(rows) +
              "],\"offset\":" + std::to_string(states_nbytes + next_nbytes) +
              ",\"nbytes\":" + std::to_string(actions_nbytes) + "},";
    header += "{\"name\":\"mutator_id\",\"dtype\":\"<u1\",\"shape\":[" + std::to_string(rows) +
              "],\"offset\":" + std::to_string(states_nbytes + next_nbytes + actions_nbytes) +
              ",\"nbytes\":" + std::to_string(mutator_nbytes) + "},";
    header += "{\"name\":\"agent_idx\",\"dtype\":\"<u1\",\"shape\":[" + std::to_string(rows) +
              "],\"offset\":" + std::to_string(states_nbytes + next_nbytes + actions_nbytes + mutator_nbytes) +
              ",\"nbytes\":" + std::to_string(agent_nbytes) + "}";
    header += "],";
    header += "\"format\":\"IDG1\",";
    header += "\"meta\":" + meta_json + ",";
    header += "\"payload_bytes\":" + std::to_string(payload_bytes) + ",";
    header += "\"version\":" + std::to_string(kFormatVersion);
    header += "}";

    const uint64_t prefix_size = 12;  // <4sII
    const uint64_t header_len = static_cast<uint64_t>(header.size());
    const uint64_t header_end = prefix_size + header_len;
    const uint64_t pad_len = (16ULL - (header_end % 16ULL)) % 16ULL;
    const uint64_t payload_start = header_end + pad_len;

    std::vector<uint8_t> blob(static_cast<std::size_t>(payload_start + payload_bytes), 0);
    uint8_t* p = blob.data();
    std::memcpy(p, "IDG1", 4);
    const uint32_t version = static_cast<uint32_t>(kFormatVersion);
    const uint32_t header_len_u32 = static_cast<uint32_t>(header_len);
    for (int i = 0; i < 4; ++i) {
        p[4 + i] = static_cast<uint8_t>((version >> (8 * i)) & 0xFFU);
        p[8 + i] = static_cast<uint8_t>((header_len_u32 >> (8 * i)) & 0xFFU);
    }
    std::memcpy(p + prefix_size, header.data(), header_len);
    // zero padding already present
    uint8_t* payload = p + payload_start;
    std::size_t off = 0;
    if (states_nbytes > 0) {
        std::memcpy(payload + off, shard.states.data(), static_cast<std::size_t>(states_nbytes));
        off += static_cast<std::size_t>(states_nbytes);
    }
    if (next_nbytes > 0) {
        std::memcpy(payload + off, shard.next_states.data(), static_cast<std::size_t>(next_nbytes));
        off += static_cast<std::size_t>(next_nbytes);
    }
    if (actions_nbytes > 0) {
        std::memcpy(payload + off, shard.actions.data(), static_cast<std::size_t>(actions_nbytes));
        off += static_cast<std::size_t>(actions_nbytes);
    }
    if (mutator_nbytes > 0) {
        std::memcpy(payload + off, shard.mutator_id.data(), static_cast<std::size_t>(mutator_nbytes));
        off += static_cast<std::size_t>(mutator_nbytes);
    }
    if (agent_nbytes > 0) {
        std::memcpy(payload + off, shard.agent_idx.data(), static_cast<std::size_t>(agent_nbytes));
        off += static_cast<std::size_t>(agent_nbytes);
    }
    if (off != payload_bytes) {
        throw std::logic_error("IDG1 payload size accounting mismatch");
    }

    char fname_buf[64];
    std::snprintf(fname_buf, sizeof(fname_buf), "idg1_%05llu.bin",
                  static_cast<unsigned long long>(shard_id));
    const std::string rel_file = std::string("shards/") + fname_buf;
    write_bytes_atomic(out_dir / rel_file, blob);

    ShardRecord rec;
    rec.file = rel_file;
    rec.num_transitions = rows;
    rec.bytes = static_cast<uint64_t>(blob.size());
    rec.sha256 = Sha256::sha256_bytes(blob.data(), blob.size());
    return rec;
}

void write_manifest_file(
    const fs::path& out_dir,
    const DatasetMeta& meta,
    const std::vector<ShardRecord>& shards,
    uint64_t total_transitions)
{
    const double dt = static_cast<double>(meta.tick_skip) / kTickRate;
    const double resample_hz = kTickRate / static_cast<double>(meta.tick_skip);

    std::string hash_concat;
    hash_concat.reserve(shards.size() * 64);
    for (const auto& s : shards) {
        hash_concat += s.sha256;
    }
    const std::string content_sha256 =
        Sha256::sha256_bytes(hash_concat.data(), hash_concat.size());
    const std::string created_utc = utc_timestamp_now();

    std::ostringstream m;
    m.imbue(std::locale::classic());
    m << "{\n";
    m << "  \"format\": " << json_escape(kFormatName) << ",\n";
    m << "  \"version\": " << kFormatVersion << ",\n";
    m << "  \"format_version\": " << kFormatVersion << ",\n";
    m << "  \"generator\": " << json_escape(kGeneratorName) << ",\n";
    m << "  \"generator_version\": " << json_escape(kGeneratorVersion) << ",\n";
    m << "  \"mode\": " << json_escape(meta.mode) << ",\n";
    m << "  \"cars_per_env\": " << meta.cars_per_env << ",\n";
    m << "  \"floats_per_state\": " << meta.floats_per_state << ",\n";
    m << "  \"tick_skip\": " << meta.tick_skip << ",\n";
    m << "  \"tick_rate\": " << format_double(kTickRate) << ",\n";
    m << "  \"dt\": " << format_double(dt) << ",\n";
    m << "  \"resample_hz\": " << format_double(resample_hz) << ",\n";
    m << "  \"steps\": " << total_transitions << ",\n";
    m << "  \"steps_is_total_transitions\": true,\n";
    m << "  \"total_transitions\": " << total_transitions << ",\n";
    m << "  \"num_envs\": " << meta.num_envs << ",\n";
    m << "  \"seed\": " << meta.seed << ",\n";
    m << "  \"shard_size\": " << meta.shard_size << ",\n";
    m << "  \"mutator_weights\": " << mutator_weights_json(meta.mutator_weights) << ",\n";
    m << "  \"mutator_id_note\": \"0 = not tracked by GPU weighted sampler\",\n";
    m << "  \"replay_note\": \"replay mutator requires a replay dataset; without one GpuEnvSet masks its weight to 0\",\n";
    m << "  \"action_sampling\": \"uniform_over_valid_action_mask\",\n";
    m << "  \"car_order\": \"blue_then_orange_canonical\",\n";
    m << "  \"car_order_note\": \"states/next_states cars are ordered Blue (team 0) first then Orange (team 1); agent_idx is the canonical slot in this order (simulator interleaved slot&1 layout reordered)\",\n";
    m << "  \"state_layout\": \"ball[9]=pos xyz,vel xyz,ang_vel xyz; car[14]=pos xyz,vel xyz,quat wxyz,ang_vel xyz,boost\",\n";
    m << "  \"shards\": [";
    for (std::size_t i = 0; i < shards.size(); ++i) {
        if (i != 0) m << ",";
        m << "\n    {\"file\": " << json_escape(shards[i].file)
          << ", \"num_transitions\": " << shards[i].num_transitions
          << ", \"bytes\": " << shards[i].bytes
          << ", \"sha256\": " << json_escape(shards[i].sha256) << "}";
    }
    if (!shards.empty()) m << "\n  ";
    m << "],\n";
    m << "  \"content_sha256\": " << json_escape(content_sha256) << ",\n";
    m << "  \"content_sha256_note\": \"sha256 of concatenated lowercase shard sha256 hex strings in shard order\",\n";
    m << "  \"created_utc\": " << json_escape(created_utc) << "\n";
    m << "}\n";

    write_text_atomic(out_dir / "manifest.json", m.str());
}

// ---------------------------------------------------------------------------
// Resume helper
// ---------------------------------------------------------------------------
bool manifest_satisfies_request(
    const fs::path& manifest_path,
    const CliOptions& opts,
    std::string& reason_out)
{
    try {
        std::ifstream f(manifest_path, std::ios::binary);
        if (!f) {
            reason_out = "cannot open manifest";
            return false;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        const ggl::json::JsonValue root = ggl::json::JsonValue::parse(text);
        if (!root.is_object()) {
            reason_out = "manifest root is not an object";
            return false;
        }
        const auto* format = root.find("format");
        if (format == nullptr || !format->is_string() || format->as_string() != kFormatName) {
            reason_out = "format is not " + std::string(kFormatName);
            return false;
        }
        const auto* mode = root.find("mode");
        if (mode == nullptr || !mode->is_string() || mode->as_string() != opts.mode) {
            reason_out = "mode mismatch";
            return false;
        }
        const auto* total = root.find("total_transitions");
        if (total == nullptr || !total->is_number()) {
            reason_out = "missing/invalid total_transitions";
            return false;
        }
        const int64_t total_transitions = total->as_int64();
        if (total_transitions < 0 || static_cast<uint64_t>(total_transitions) < opts.steps) {
            reason_out = "total_transitions=" + std::to_string(total_transitions) +
                         " < requested steps=" + std::to_string(opts.steps);
            return false;
        }
        const auto* shards = root.find("shards");
        if (shards == nullptr || !shards->is_array() || shards->as_array().empty()) {
            reason_out = "missing/empty shards array";
            return false;
        }
        const fs::path root_dir = manifest_path.parent_path();
        for (const auto& entry : shards->as_array()) {
            if (!entry.is_object()) {
                reason_out = "invalid shard entry";
                return false;
            }
            const auto* file = entry.find("file");
            if (file == nullptr || !file->is_string()) {
                reason_out = "shard entry missing file";
                return false;
            }
            if (!fs::exists(root_dir / file->as_string())) {
                reason_out = "missing shard file " + file->as_string();
                return false;
            }
        }
        return true;
    } catch (const std::exception& e) {
        reason_out = std::string("unable to parse manifest: ") + e.what();
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        CliOptions opts = parse_cli(argc, argv);
        if (opts.show_help) {
            print_help(std::cout);
            return 0;
        }

        // Resolve mode -> cars_per_env.
        static constexpr std::array<std::pair<const char*, uint32_t>, 4> kModes = {{
            {"1v0", 1U},
            {"1v1", 2U},
            {"2v2", 4U},
            {"3v3", 6U},
        }};
        uint32_t cars_per_env = 0;
        for (const auto& [name, cars] : kModes) {
            if (opts.mode == name) {
                cars_per_env = cars;
                break;
            }
        }
        if (cars_per_env == 0) {
            throw std::invalid_argument(
                "unsupported --mode '" + opts.mode + "' (expected 1v0, 1v1, 2v2 or 3v3)");
        }

        std::array<float, kNumMutators> weights = opts.mutator_weights;
        {
            float sum = 0.0f;
            for (float w : weights) {
                if (!std::isfinite(w) || w < 0.0f) {
                    throw std::invalid_argument("mutator weights must be finite and >= 0");
                }
                sum += w;
            }
            if (!(sum > 0.0f)) {
                throw std::invalid_argument("mutator weights sum must be > 0");
            }
        }

        DatasetMeta meta;
        meta.mode = opts.mode;
        meta.cars_per_env = cars_per_env;
        meta.floats_per_state = kBallFloats + kCarFloats * cars_per_env;
        meta.tick_skip = opts.tick_skip;
        meta.seed = opts.seed;
        meta.num_envs = opts.num_envs;
        meta.shard_size = opts.shard_size;
        meta.mutator_weights = weights;

        const fs::path out_dir(opts.out);
        const fs::path manifest_path = out_dir / "manifest.json";

        // Resume / overwrite semantics.
        if (fs::exists(manifest_path)) {
            if (!opts.overwrite) {
                std::string reason;
                if (manifest_satisfies_request(manifest_path, opts, reason)) {
                    std::cout << "Existing valid IDG1 dataset at " << manifest_path.string()
                              << " already satisfies requested mode=" << opts.mode
                              << " steps=" << opts.steps
                              << " (use --overwrite to regenerate). Nothing to do.\n";
                    return 0;
                }
                std::cerr << "Error: " << manifest_path.string()
                          << " exists but does not satisfy the requested dataset (" << reason
                          << "). Pass --overwrite to regenerate or choose a different --out.\n";
                return 2;
            }
            // --overwrite: remove previous idg1_* shard files/temp files.
            const fs::path shards_dir = out_dir / "shards";
            std::error_code ec;
            if (fs::exists(shards_dir, ec) && fs::is_directory(shards_dir, ec)) {
                for (const auto& entry : fs::directory_iterator(shards_dir, ec)) {
                    if (ec) break;
                    const std::string name = entry.path().filename().string();
                    if (name.rfind("idg1_", 0) == 0) {
                        std::error_code rm_ec;
                        fs::remove(entry.path(), rm_ec);
                    }
                }
            }
        }
        fs::create_directories(out_dir / "shards");

        const uint32_t C = cars_per_env;
        const uint32_t F = meta.floats_per_state;
        const uint32_t num_envs = opts.num_envs;
        const uint64_t total_cars = static_cast<uint64_t>(num_envs) * static_cast<uint64_t>(C);
        if (total_cars == 0 || total_cars > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("num_envs * cars_per_env out of range");
        }
        if (total_cars > std::numeric_limits<uint32_t>::max() / kNumActions) {
            throw std::invalid_argument("num_envs * cars_per_env too large for action masks");
        }

        const auto t_start = std::chrono::steady_clock::now();

        ggl::GpuEnvSetConfig env_cfg;
        env_cfg.num_envs = num_envs;
        env_cfg.cars_per_env = C;
        env_cfg.default_tick_skip = opts.tick_skip;
        env_cfg.seed = opts.seed;
        env_cfg.device_id = 0;
        env_cfg.state_setter_mode = ggl::StateSetterMode::WeightedCurriculum;
        env_cfg.mutator_weights.weights[0] = weights[0];
        env_cfg.mutator_weights.weights[1] = weights[1];
        env_cfg.mutator_weights.weights[2] = weights[2];
        env_cfg.mutator_weights.weights[3] = weights[3];
        env_cfg.mutator_weights.weights[4] = weights[4];
        env_cfg.mutator_weights.weights[5] = weights[5];
        env_cfg.mutator_weights.weights[6] = weights[6];
        env_cfg.mutator_weights.weights[7] = weights[7];
        env_cfg.mutator_weights.weights[8] = weights[8];
        env_cfg.mutator_weights.weights[9] = weights[9];
        env_cfg.mutator_weights.weights[10] = weights[10];
        env_cfg.mutator_weights.weights[11] = weights[11];
        env_cfg.mutator_weights.weights[12] = weights[12];

        ggl::GpuEnvSet env(env_cfg);
        const cudaStream_t stream = env.stream();
        const uint32_t total_cars_u32 = static_cast<uint32_t>(total_cars);

        ggl::DeviceBuffer<int32_t> d_actions(total_cars);

        std::vector<rocketsim_cuda::BallStatePOD> ball_host(num_envs);
        std::vector<rocketsim_cuda::BallStatePOD> ball_next(num_envs);
        std::vector<rocketsim_cuda::CarStatePOD> car_host(total_cars);
        std::vector<rocketsim_cuda::CarStatePOD> car_next(total_cars);
        std::vector<uint8_t> reset_mask_host(num_envs, 0);
        std::vector<uint8_t> action_masks_host(total_cars * kNumActions, 0);
        std::vector<int32_t> action_host(total_cars, 0);
        std::vector<float> pre_row(F, 0.0f);
        std::vector<float> post_row(F, 0.0f);
        std::vector<uint8_t> canonical_action(C, 0);

        const auto read_state_to = [&](std::vector<rocketsim_cuda::BallStatePOD>& ball,
                                       std::vector<rocketsim_cuda::CarStatePOD>& cars) {
            env.sim_context().CopyBallStateToHost(ball.data(), 0U, num_envs);
            env.sim_context().CopyCarStateToHost(cars.data(), 0U, total_cars_u32);
        };

        // GpuEnvSet constructor already called reset() (state setters applied
        // and obs/action masks built) on the configured stream.
        read_state_to(ball_host, car_host);

        std::mt19937_64 action_rng(opts.seed);

        ShardBuffers shard;
        shard.reserve_rows(opts.shard_size, F);
        std::vector<ShardRecord> shard_records;

        uint64_t rows_emitted = 0;
        uint64_t iterations = 0;
        uint64_t reset_env_transitions_skipped = 0;
        uint64_t nonfinite_env_transitions_skipped = 0;

        const uint64_t rows_per_iter_est =
            std::max<uint64_t>(1ULL, static_cast<uint64_t>(num_envs) * C);
        const uint64_t needed_iters_est =
            (opts.steps + rows_per_iter_est - 1ULL) / rows_per_iter_est;
        const uint64_t max_iters = needed_iters_est * 100ULL + 10000ULL;

        while (rows_emitted < opts.steps && iterations < max_iters) {
            ++iterations;

            // Copy valid-action masks for the current state (device-built).
            GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
                action_masks_host.data(),
                env.action_masks(),
                action_masks_host.size() * sizeof(uint8_t),
                cudaMemcpyDeviceToHost,
                stream));
            GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));

            // Deterministic CPU action sampling: uniform over each car's valid mask.
            for (uint64_t car = 0; car < total_cars; ++car) {
                const uint8_t* const mask_row =
                    action_masks_host.data() + car * static_cast<std::size_t>(kNumActions);
                uint32_t valid[kNumActions];
                uint32_t count = 0;
                for (uint32_t a = 0; a < kNumActions; ++a) {
                    if (mask_row[a] != 0U) {
                        valid[count++] = a;
                    }
                }
                int32_t chosen = 0;
                if (count > 0U) {
                    const uint64_t r = static_cast<uint64_t>(action_rng());
                    chosen = static_cast<int32_t>(valid[r % count]);
                }
                action_host[static_cast<std::size_t>(car)] = chosen;
            }

            GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
                d_actions.data(),
                action_host.data(),
                action_host.size() * sizeof(int32_t),
                cudaMemcpyHostToDevice,
                stream));
            env.step_core(d_actions.data(), opts.tick_skip, /*build_post_obs=*/true);

            GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
                reset_mask_host.data(),
                env.reset_mask(),
                num_envs * sizeof(uint8_t),
                cudaMemcpyDeviceToHost,
                stream));
            GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));

            read_state_to(ball_next, car_next);

            bool any_reset = false;
            for (uint32_t e = 0; e < num_envs; ++e) {
                if (reset_mask_host[e] != 0U) {
                    any_reset = true;
                    ++reset_env_transitions_skipped;
                    continue;
                }
                if (rows_emitted >= opts.steps) {
                    break;
                }
                const std::size_t car_base = static_cast<std::size_t>(e) * C;
                // Map and validate canonical car order for pre-state.
                bool ok = build_canonical_state_row(
                    ball_host[e], car_host.data() + car_base, C, pre_row);
                if (ok) {
                    ok = build_canonical_state_row(
                        ball_next[e], car_next.data() + car_base, C, post_row);
                }
                if (!ok) {
                    ++nonfinite_env_transitions_skipped;
                    continue;
                }
                for (uint32_t canon = 0; canon < C && rows_emitted < opts.steps; ++canon) {
                    const uint32_t src = canonical_to_source_slot(canon, C);
                    canonical_action[canon] =
                        static_cast<uint8_t>(action_host[car_base + src]);
                }

                // Team validation is done inside build_canonical_state_row; if a
                // team mismatch happened it returned false. (Counted separately
                // for diagnostics is not possible without a flag, so non-finite
                // and team failures share the skip counter.)
                for (uint32_t canon = 0; canon < C && rows_emitted < opts.steps; ++canon) {
                    shard.states.insert(shard.states.end(), pre_row.begin(), pre_row.end());
                    shard.next_states.insert(shard.next_states.end(), post_row.begin(), post_row.end());
                    shard.actions.push_back(canonical_action[canon]);
                    shard.mutator_id.push_back(0U);
                    shard.agent_idx.push_back(static_cast<uint8_t>(canon));
                    ++rows_emitted;

                    if (static_cast<uint64_t>(shard.rows()) >= opts.shard_size) {
                        shard_records.push_back(write_shard_file(
                            out_dir, static_cast<uint64_t>(shard_records.size()), shard, meta));
                        shard.clear();
                    }
                }
            }

            if (rows_emitted >= opts.steps) {
                break;
            }

            if (any_reset) {
                env.reset_masked(nullptr);
                // Next iteration starts from the freshly state-setter-seeded state.
                read_state_to(ball_host, car_host);
            } else {
                ball_host.swap(ball_next);
                car_host.swap(car_next);
            }
        }

        if (rows_emitted < opts.steps) {
            throw std::runtime_error(
                "safety iteration cap reached before collecting requested transitions: collected " +
                std::to_string(rows_emitted) + " of " + std::to_string(opts.steps) + " rows after " +
                std::to_string(iterations) + " iterations");
        }

        if (shard.rows() > 0) {
            shard_records.push_back(write_shard_file(
                out_dir, static_cast<uint64_t>(shard_records.size()), shard, meta));
            shard.clear();
        }

        write_manifest_file(out_dir, meta, shard_records, rows_emitted);

        const auto t_end = std::chrono::steady_clock::now();
        const double elapsed_s =
            std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count();

        uint64_t total_bytes = 0;
        for (const auto& rec : shard_records) total_bytes += rec.bytes;

        std::string hash_concat;
        for (const auto& rec : shard_records) hash_concat += rec.sha256;
        const std::string content_sha256 =
            Sha256::sha256_bytes(hash_concat.data(), hash_concat.size());

        std::cout << "IDG1 dataset written: " << out_dir.string() << "\n"
                  << "  mode=" << opts.mode << " cars_per_env=" << C
                  << " floats_per_state=" << F << " num_envs=" << num_envs
                  << " tick_skip=" << opts.tick_skip << " seed=" << opts.seed << "\n"
                  << "  steps(total rows)=" << rows_emitted
                  << " shards=" << shard_records.size()
                  << " shard_bytes=" << total_bytes << "\n"
                  << "  iterations=" << iterations
                  << " skipped_reset_env_steps=" << reset_env_transitions_skipped
                  << " skipped_nonfinite_or_team_env_steps=" << nonfinite_env_transitions_skipped
                  << "\n"
                  << "  elapsed_s=" << std::fixed << std::setprecision(3) << elapsed_s << "\n"
                  << "  content_sha256=" << content_sha256 << "\n"
                  << "  manifest=" << manifest_path.string() << "\n";
        return 0;
    } catch (const std::invalid_argument& e) {
        std::cerr << "Error: " << e.what() << "\nRun with --help for usage.\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
