// Phase 5C W5 torch tests: external opponent pool manifest loader (directory
// POLICY.pt / SHARED_HEAD.pt / TRAIN_STATE.json + BC .npz bundle), validation
// and skip/max-entries behavior, legacy vs pool selection (fraction 0/0.5/1,
// sampling modes, RNG equivalence), pool skill/ELO matches, POOL_STATE.json /
// SKILL_RATINGS persistence, and CUDA-Graph in-place pool weight switch parity.
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/models.hpp"
#include "gigalearn_cuda/obs_builder.cuh"
#include "gigalearn_cuda/policy_version_manager.hpp"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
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

void write_bytes(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("failed to open " + path.string());
    }
    if (!data.empty()) {
        ofs.write(
            reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
    }
    if (!ofs.good()) {
        throw std::runtime_error("failed to write " + path.string());
    }
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::vector<uint8_t> data(text.begin(), text.end());
    write_bytes(path, data);
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("failed to open " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ---------------------------------------------------------------------------
// Minimal stored-ZIP + NPY writer (mirrors tests/test_phase5b_torch.cpp)
// ---------------------------------------------------------------------------

void put_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
}

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
}

void put_bytes(std::vector<uint8_t>& out, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + n);
}

void put_str(std::vector<uint8_t>& out, const std::string& s) {
    put_bytes(out, s.data(), s.size());
}

uint32_t crc32_ref(const uint8_t* data, size_t size) {
    static const std::vector<uint32_t> table = [] {
        std::vector<uint32_t> t(256);
        for (uint32_t i = 0; i < 256U; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) != 0U ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < size; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8U);
    }
    return crc ^ 0xFFFFFFFFU;
}

std::string shape_tuple_str(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << shape[i];
    }
    if (shape.size() == 1) {
        oss << ",";
    }
    oss << ")";
    return oss.str();
}

std::vector<uint8_t> make_npy_bytes(
    const std::string& descr,
    const std::vector<int64_t>& shape,
    const std::vector<uint8_t>& payload)
{
    std::ostringstream dict;
    dict << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': "
         << shape_tuple_str(shape) << ", }";
    const std::string base = dict.str();
    // NPY v1 header: 6 magic + 2 version + 2 header_len = 10 bytes prefix.
    size_t total = 10 + base.size() + 1;
    total = ((total + 63) / 64) * 64;
    const size_t header_len = total - 10;
    std::string header = base;
    header.append(header_len - base.size() - 1, ' ');
    header.push_back('\n');

    std::vector<uint8_t> out;
    out.reserve(total + payload.size());
    const uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    put_bytes(out, magic, sizeof(magic));
    put_u16(out, static_cast<uint16_t>(header_len));
    put_str(out, header);
    if (!payload.empty()) {
        put_bytes(out, payload.data(), payload.size());
    }
    return out;
}

std::vector<uint8_t> make_npy_f32(
    const std::vector<int64_t>& shape,
    const std::vector<float>& vals)
{
    std::vector<uint8_t> payload(vals.size() * sizeof(float));
    if (!vals.empty()) {
        std::memcpy(payload.data(), vals.data(), payload.size());
    }
    return make_npy_bytes("<f4", shape, payload);
}

struct ZipEntrySpec {
    std::string name;
    std::vector<uint8_t> data;
    uint16_t method = 0;
};

std::vector<uint8_t> make_zip(const std::vector<ZipEntrySpec>& entries) {
    struct CentralRecord {
        std::string name;
        uint16_t method = 0;
        uint32_t crc = 0;
        uint32_t size = 0;
        uint32_t local_offset = 0;
    };
    std::vector<uint8_t> out;
    std::vector<CentralRecord> central;
    for (const auto& e : entries) {
        const uint32_t size = static_cast<uint32_t>(e.data.size());
        const uint32_t crc = crc32_ref(e.data.data(), e.data.size());
        const uint32_t local_offset = static_cast<uint32_t>(out.size());
        put_u32(out, 0x04034b50U);
        put_u16(out, 20);
        put_u16(out, 0);
        put_u16(out, e.method);
        put_u16(out, 0);
        put_u16(out, 0);
        put_u32(out, crc);
        put_u32(out, size);
        put_u32(out, size);
        put_u16(out, static_cast<uint16_t>(e.name.size()));
        put_u16(out, 0);
        put_str(out, e.name);
        if (!e.data.empty()) {
            put_bytes(out, e.data.data(), e.data.size());
        }
        central.push_back(CentralRecord{e.name, e.method, crc, size, local_offset});
    }
    const uint32_t cd_offset = static_cast<uint32_t>(out.size());
    for (const auto& c : central) {
        put_u32(out, 0x02014b50U);
        put_u16(out, 20);
        put_u16(out, 20);
        put_u16(out, 0);
        put_u16(out, c.method);
        put_u16(out, 0);
        put_u16(out, 0);
        put_u32(out, c.crc);
        put_u32(out, c.size);
        put_u32(out, c.size);
        put_u16(out, static_cast<uint16_t>(c.name.size()));
        put_u16(out, 0);
        put_u16(out, 0);
        put_u16(out, 0);
        put_u16(out, 0);
        put_u32(out, 0);
        put_u32(out, c.local_offset);
        put_str(out, c.name);
    }
    const uint32_t cd_size = static_cast<uint32_t>(out.size()) - cd_offset;
    put_u32(out, 0x06054b50U);
    put_u16(out, 0);
    put_u16(out, 0);
    put_u16(out, static_cast<uint16_t>(central.size()));
    put_u16(out, static_cast<uint16_t>(central.size()));
    put_u32(out, cd_size);
    put_u32(out, cd_offset);
    put_u16(out, 0);
    return out;
}

// ---------------------------------------------------------------------------
// Policy bundle generation helpers
// ---------------------------------------------------------------------------

struct ArrayData {
    std::string key;
    std::vector<int64_t> shape;
    std::vector<float> values;
};

struct PolicyBundleSpec {
    int64_t obs_dim = 89;
    int64_t num_actions = 90;
    std::vector<int64_t> policy_layer_sizes{32, 32};
    std::vector<int64_t> critic_layer_sizes;
    std::vector<int64_t> shared_head_layers;
    std::string activation = "tanh";
    bool layer_norm = false;
    bool residual = false;
    bool shared_head = false;
    bool add_output_layer = true;
    std::string mode = "1v1";
    bool normalize_obs = false;
    std::string format = "gigalearn-cuda-policy-npz";
    int64_t version = 1;
};

std::string make_metadata_json(const PolicyBundleSpec& s) {
    std::ostringstream oss;
    auto arr = [&](const char* key, const std::vector<int64_t>& v) {
        oss << "\"" << key << "\":[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) {
                oss << ",";
            }
            oss << v[i];
        }
        oss << "],";
    };
    oss << "{";
    oss << "\"format\":\"" << s.format << "\",";
    oss << "\"version\":" << s.version << ",";
    oss << "\"obs_dim\":" << s.obs_dim << ",";
    oss << "\"num_actions\":" << s.num_actions << ",";
    arr("policy_layer_sizes", s.policy_layer_sizes);
    if (!s.critic_layer_sizes.empty()) {
        arr("critic_layer_sizes", s.critic_layer_sizes);
    }
    if (!s.shared_head_layers.empty()) {
        arr("shared_head_layers", s.shared_head_layers);
    }
    oss << "\"activation\":\"" << s.activation << "\",";
    oss << "\"layer_norm\":" << (s.layer_norm ? "true" : "false") << ",";
    oss << "\"residual\":" << (s.residual ? "true" : "false") << ",";
    oss << "\"shared_head\":" << (s.shared_head ? "true" : "false") << ",";
    oss << "\"add_output_layer\":" << (s.add_output_layer ? "true" : "false") << ",";
    oss << "\"mode\":\"" << s.mode << "\",";
    oss << "\"normalize_obs\":" << (s.normalize_obs ? "true" : "false");
    oss << "}";
    return oss.str();
}

std::vector<uint8_t> build_bundle_bytes(
    const std::vector<ArrayData>& arrays,
    const std::string& metadata_json,
    bool with_metadata = true)
{
    std::vector<ZipEntrySpec> entries;
    entries.reserve(arrays.size() + (with_metadata ? 1U : 0U));
    for (const auto& a : arrays) {
        ZipEntrySpec e;
        e.name = a.key + ".npy";
        e.data = make_npy_f32(a.shape, a.values);
        entries.push_back(std::move(e));
    }
    if (with_metadata) {
        ZipEntrySpec meta;
        meta.name = "metadata.npy";
        const std::vector<uint8_t> meta_bytes(metadata_json.begin(), metadata_json.end());
        meta.data = make_npy_bytes(
            "|u1", {static_cast<int64_t>(meta_bytes.size())}, meta_bytes);
        entries.push_back(std::move(meta));
    }
    return make_zip(entries);
}

// ---------------------------------------------------------------------------
// Model / topology / manifest helpers
// ---------------------------------------------------------------------------

struct Topology {
    int64_t obs_dim = 89;
    int64_t num_actions = 90;
    std::vector<int64_t> policy_layers{32, 32};
    ModelActivationType activation = ModelActivationType::Tanh;
    bool layer_norm = false;
    bool residual = false;
    std::vector<int64_t> shared_layers{}; // empty = no shared head
};

const char* activation_name(ModelActivationType type) {
    switch (type) {
    case ModelActivationType::ReLU:
        return "relu";
    case ModelActivationType::LeakyReLU:
        return "leaky_relu";
    case ModelActivationType::Sigmoid:
        return "sigmoid";
    case ModelActivationType::Tanh:
        return "tanh";
    case ModelActivationType::SiLU:
        return "silu";
    case ModelActivationType::GELU:
        return "gelu";
    }
    return "unknown";
}

ModelConfig make_model_cfg(
    std::vector<int64_t> layers,
    int64_t num_inputs,
    int64_t num_outputs,
    ModelActivationType act,
    bool layer_norm,
    bool residual,
    bool add_output_layer = true)
{
    ModelConfig cfg;
    cfg.layer_sizes = std::move(layers);
    cfg.num_inputs = num_inputs;
    cfg.num_outputs = num_outputs;
    cfg.activation_type = act;
    cfg.add_layer_norm = layer_norm;
    cfg.residual = residual;
    cfg.add_output_layer = add_output_layer;
    cfg.init_type = ModelInitType::Orthogonal;
    return cfg;
}

ModelSet build_models(
    const torch::Device& dev,
    const Topology& topo,
    uint64_t seed,
    bool with_critic)
{
    torch::manual_seed(seed);
    ModelSet ms;
    int64_t policy_inputs = topo.obs_dim;
    if (!topo.shared_layers.empty()) {
        ms.add(std::make_unique<Model>(
            "shared_head",
            make_model_cfg(
                topo.shared_layers,
                topo.obs_dim,
                -1,
                topo.activation,
                topo.layer_norm,
                topo.residual,
                /*add_output_layer=*/false),
            dev));
        policy_inputs = topo.shared_layers.back();
    }
    ms.add(std::make_unique<Model>(
        "policy",
        make_model_cfg(
            topo.policy_layers,
            policy_inputs,
            topo.num_actions,
            topo.activation,
            topo.layer_norm,
            topo.residual,
            /*add_output_layer=*/true),
        dev));
    if (with_critic) {
        ms.add(std::make_unique<Model>(
            "critic",
            make_model_cfg(
                topo.policy_layers,
                topo.obs_dim,
                1,
                topo.activation,
                topo.layer_norm,
                topo.residual,
                /*add_output_layer=*/true),
            dev));
    }
    return ms;
}

GpuEnvSetConfig make_base_env_cfg(uint64_t seed, uint32_t num_envs = 4) {
    GpuEnvSetConfig cfg{};
    cfg.num_envs = num_envs;
    cfg.cars_per_env = 2;
    cfg.default_tick_skip = 8;
    cfg.seed = seed;
    cfg.device_id = 0;
    return cfg;
}

PolicyVersionConfig make_pool_cfg(
    const std::filesystem::path& pool_path,
    float fraction,
    PoolSampling sampling)
{
    PolicyVersionConfig cfg{};
    cfg.opponent_pool = pool_path;
    cfg.pool_fraction = fraction;
    cfg.pool_sampling = sampling;
    return cfg;
}

std::vector<torch::Tensor> clone_model_params(const Model* model) {
    std::vector<torch::Tensor> out;
    for (const torch::Tensor& p : model->parameters(/*recurse=*/true)) {
        out.push_back(p.detach().clone());
    }
    return out;
}

float max_abs_diff_t(const torch::Tensor& a, const torch::Tensor& b) {
    if (a.sizes() != b.sizes()) {
        return std::numeric_limits<float>::infinity();
    }
    const torch::Tensor diff =
        (a.detach().to(torch::kCPU).to(torch::kFloat32) -
         b.detach().to(torch::kCPU).to(torch::kFloat32))
            .abs();
    return diff.max().item<float>();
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
        const float d = max_abs_diff_t(a[i], b[i]);
        if (!std::isfinite(d)) {
            return d;
        }
        worst = std::max(worst, d);
    }
    return worst;
}

float model_param_diff(const Model* a, const Model* b) {
    if (a == nullptr || b == nullptr) {
        return std::numeric_limits<float>::infinity();
    }
    const auto ap = a->parameters(/*recurse=*/true);
    const auto bp = b->parameters(/*recurse=*/true);
    if (ap.size() != bp.size()) {
        return std::numeric_limits<float>::infinity();
    }
    float worst = 0.0f;
    for (size_t i = 0; i < ap.size(); ++i) {
        const float d = max_abs_diff_t(ap[i], bp[i]);
        if (!std::isfinite(d)) {
            return d;
        }
        worst = std::max(worst, d);
    }
    return worst;
}

bool modelset_policy_match(const ModelSet& dst, const ModelSet& src) {
    for (const char* name : {"policy", "shared_head"}) {
        const Model* dm = dst.get(name);
        const Model* sm = src.get(name);
        if (dm == nullptr && sm == nullptr) {
            continue;
        }
        if (dm == nullptr || sm == nullptr) {
            return false;
        }
        if (model_param_diff(dm, sm) != 0.0f) {
            return false;
        }
    }
    return true;
}

std::vector<const void*> param_data_ptrs(const ModelSet& ms) {
    std::vector<const void*> out;
    for (const auto& p : ms.all_parameters()) {
        out.push_back(p.data_ptr());
    }
    return out;
}

std::vector<ArrayData> make_model_arrays(const Model& model, const std::string& prefix) {
    std::vector<ArrayData> out;
    for (const auto& [name, param] : model.seq_named_parameters()) {
        ArrayData a;
        a.key = prefix + name;
        a.shape.assign(param.sizes().begin(), param.sizes().end());
        const torch::Tensor cpu =
            param.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
        const size_t n = static_cast<size_t>(cpu.numel());
        a.values.resize(n);
        if (n > 0) {
            std::memcpy(a.values.data(), cpu.data_ptr<float>(), n * sizeof(float));
        }
        out.push_back(std::move(a));
    }
    return out;
}

PolicyBundleSpec make_bundle_spec(const Topology& topo, const std::string& mode) {
    PolicyBundleSpec spec;
    spec.obs_dim = topo.obs_dim;
    spec.num_actions = topo.num_actions;
    spec.policy_layer_sizes = topo.policy_layers;
    spec.critic_layer_sizes = topo.policy_layers;
    spec.shared_head_layers = topo.shared_layers;
    spec.activation = activation_name(topo.activation);
    spec.layer_norm = topo.layer_norm;
    spec.residual = topo.residual;
    spec.shared_head = !topo.shared_layers.empty();
    spec.add_output_layer = true;
    spec.mode = mode;
    spec.normalize_obs = false;
    spec.format = "gigalearn-cuda-policy-npz";
    spec.version = 1;
    return spec;
}

void write_model_bundle_npz(
    const std::filesystem::path& path,
    const ModelSet& source_models,
    const PolicyBundleSpec& spec)
{
    std::vector<ArrayData> arrays;
    if (const Model* shared = source_models.get("shared_head")) {
        auto sa = make_model_arrays(*shared, "shared_head.");
        arrays.insert(arrays.end(), sa.begin(), sa.end());
    }
    const Model* policy = source_models.get("policy");
    if (policy == nullptr) {
        throw std::runtime_error("write_model_bundle_npz: source ModelSet missing policy");
    }
    auto pa = make_model_arrays(*policy, "policy.");
    arrays.insert(arrays.end(), pa.begin(), pa.end());
    write_bytes(path, build_bundle_bytes(arrays, make_metadata_json(spec)));
}

std::string train_state_json(const Topology& topo, const std::string& mode) {
    auto vec = [](const std::vector<int64_t>& v) {
        std::ostringstream o;
        o << "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) {
                o << ", ";
            }
            o << v[i];
        }
        o << "]";
        return o.str();
    };
    std::ostringstream o;
    o << "{\n";
    o << "  \"obs_dim\": " << topo.obs_dim << ",\n";
    o << "  \"num_actions\": " << topo.num_actions << ",\n";
    o << "  \"mode\": \"" << mode << "\",\n";
    o << "  \"policy_layer_sizes\": " << vec(topo.policy_layers) << ",\n";
    o << "  \"activation\": \"" << activation_name(topo.activation) << "\",\n";
    o << "  \"add_layer_norm\": " << (topo.layer_norm ? "true" : "false") << ",\n";
    o << "  \"residual\": " << (topo.residual ? "true" : "false") << ",\n";
    o << "  \"has_shared_head\": " << (!topo.shared_layers.empty() ? "true" : "false") << ",\n";
    o << "  \"shared_head_layers\": " << vec(topo.shared_layers) << "\n";
    o << "}\n";
    return o.str();
}

std::string json_escape_test(std::string_view sv) {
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

struct ManifestEntry {
    std::string id;
    std::string path;
    bool has_weight = false;
    double weight = 1.0;
    bool has_elo = false;
    double elo = 1000.0;
    bool has_tag = false;
    std::string tag;
    bool has_source = false;
    std::string source;
    bool has_global_steps = false;
    int64_t global_steps = -1;
};

ManifestEntry make_entry(const std::string& id, const std::string& path) {
    ManifestEntry e;
    e.id = id;
    e.path = path;
    return e;
}

std::string manifest_entry_json(const ManifestEntry& e) {
    std::ostringstream o;
    o << "{";
    o << "\"id\":\"" << json_escape_test(e.id) << "\",";
    o << "\"path\":\"" << json_escape_test(e.path) << "\"";
    if (e.has_weight) {
        o << ",\"weight\":" << e.weight;
    }
    if (e.has_elo) {
        o << ",\"elo\":" << e.elo;
    }
    if (e.has_tag) {
        o << ",\"tag\":\"" << json_escape_test(e.tag) << "\"";
    }
    if (e.has_source) {
        o << ",\"source\":\"" << json_escape_test(e.source) << "\"";
    }
    if (e.has_global_steps) {
        o << ",\"global_steps\":" << e.global_steps;
    }
    o << "}";
    return o.str();
}

std::string manifest_json_from_entry_jsons(
    const std::string& mode,
    const std::vector<std::string>& entry_jsons,
    int64_t version = 1)
{
    std::ostringstream o;
    o << "{\n  \"version\": " << version << ",\n  \"mode\": \"" << mode
      << "\",\n  \"entries\": [";
    for (size_t i = 0; i < entry_jsons.size(); ++i) {
        if (i > 0) {
            o << ",";
        }
        o << "\n    " << entry_jsons[i];
    }
    if (!entry_jsons.empty()) {
        o << "\n  ";
    }
    o << "]\n}\n";
    return o.str();
}

void write_manifest(
    const std::filesystem::path& path,
    const std::string& mode,
    const std::vector<ManifestEntry>& entries,
    int64_t version = 1)
{
    std::vector<std::string> encoded;
    encoded.reserve(entries.size());
    for (const auto& e : entries) {
        encoded.push_back(manifest_entry_json(e));
    }
    write_text(path, manifest_json_from_entry_jsons(mode, encoded, version));
}

const PoolEntry* find_pool_entry(const PolicyVersionManager& mgr, const std::string& id) {
    for (const auto& e : mgr.pool_entries()) {
        if (e.id == id) {
            return &e;
        }
    }
    return nullptr;
}

float pool_entry_elo_or_nan(const PolicyVersionManager& mgr, const std::string& id) {
    const PoolEntry* e = find_pool_entry(mgr, id);
    return e != nullptr ? e->elo : std::numeric_limits<float>::quiet_NaN();
}

int find_matching_version(const PolicyVersionManager& mgr, const ModelSet& dst) {
    const auto& versions = mgr.versions();
    for (size_t i = 0; i < versions.size(); ++i) {
        if (versions[i].models && modelset_policy_match(dst, *versions[i].models)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

int find_matching_entry(const PolicyVersionManager& mgr, const ModelSet& dst) {
    const auto& entries = mgr.pool_entries();
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].models && modelset_policy_match(dst, *entries[i].models)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// ---------------------------------------------------------------------------
// Pool load test helpers
// ---------------------------------------------------------------------------

void expect_pool_load_throws(
    const torch::Device& dev,
    const GpuEnvSetConfig& base,
    const ModelSet& template_models,
    const std::filesystem::path& pool_path,
    const std::string& active_mode,
    bool skip_incompatible,
    int max_entries,
    const std::string& substr_a,
    const std::string& substr_b,
    const std::string& label)
{
    PolicyVersionConfig cfg = make_pool_cfg(pool_path, 1.0f, PoolSampling::Uniform);
    cfg.pool_skip_incompatible = skip_incompatible;
    cfg.max_pool_entries = max_entries;
    bool threw = false;
    std::string msg;
    try {
        PolicyVersionManager mgr(cfg, base, dev);
        (void)mgr.load_opponent_pool(template_models, active_mode);
    } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
    }
    T_CHECK_MSG(threw, label << ": did not throw");
    if (threw) {
        if (!substr_a.empty()) {
            T_CHECK_MSG(
                msg.find(substr_a) != std::string::npos,
                label << ": error missing '" << substr_a << "': " << msg);
        }
        if (!substr_b.empty()) {
            T_CHECK_MSG(
                msg.find(substr_b) != std::string::npos,
                label << ": error missing '" << substr_b << "': " << msg);
        }
    }
}

std::vector<std::string> load_pool_ids(
    const torch::Device& dev,
    const GpuEnvSetConfig& base,
    const ModelSet& template_models,
    const std::filesystem::path& pool_path,
    const std::string& active_mode,
    bool skip_incompatible,
    int max_entries,
    const std::string& label)
{
    PolicyVersionConfig cfg = make_pool_cfg(pool_path, 1.0f, PoolSampling::Uniform);
    cfg.pool_skip_incompatible = skip_incompatible;
    cfg.max_pool_entries = max_entries;
    PolicyVersionManager mgr(cfg, base, dev);
    const std::size_t n = mgr.load_opponent_pool(template_models, active_mode);
    T_CHECK_MSG(n == mgr.pool_size(), label << ": load return count mismatch");
    std::vector<std::string> ids;
    ids.reserve(mgr.pool_entries().size());
    for (const auto& e : mgr.pool_entries()) {
        ids.push_back(e.id);
    }
    return ids;
}

std::vector<std::string> sample_pool_ids(
    const torch::Device& dev,
    const GpuEnvSetConfig& base,
    const ModelSet& template_models,
    PolicyVersionConfig cfg,
    int draws,
    bool use_set_pool_params,
    float override_fraction,
    PoolSampling override_sampling,
    const std::string& label)
{
    PolicyVersionManager mgr(cfg, base, dev);
    const std::size_t n = mgr.load_opponent_pool(template_models, "1v1");
    T_CHECK_MSG(n > 0U, label << ": pool failed to load");
    if (use_set_pool_params) {
        mgr.set_pool_params(override_fraction, override_sampling);
    }
    auto dst = PolicyVersionManager::clone_policy_models(template_models, dev);
    std::vector<std::string> ids;
    ids.reserve(static_cast<size_t>(draws));
    for (int i = 0; i < draws; ++i) {
        const bool ok = mgr.select_opponent_and_copy(*dst);
        const std::string id = mgr.last_selected_opponent_id();
        T_CHECK_MSG(ok, label << ": select returned false at draw " << i);
        T_CHECK_MSG(!id.empty(), label << ": empty id at draw " << i);
        T_CHECK_MSG(
            id == "a" || id == "b" || id == "c",
            label << ": unexpected id '" << id << "' at draw " << i);
        ids.push_back(id);
    }
    return ids;
}

std::map<std::string, int> count_ids(const std::vector<std::string>& ids) {
    std::map<std::string, int> counts;
    for (const auto& id : ids) {
        ++counts[id];
    }
    return counts;
}

// =============================================================================
// 1. Manifest loader: .pt directory entry (+TRAIN_STATE.json) and .npz bundle
// =============================================================================
void test_pool_loader_dir_and_npz(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_loader");
    Topology topo;
    const int64_t kObsDim = 89;
    const int64_t kNumActions = 90;
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/4242ULL);
    T_CHECK(base.cars_per_env == 2U);
    T_CHECK(static_cast<int64_t>(compute_obs_dim(base.cars_per_env, base.obs_config)) == kObsDim);
    T_CHECK(static_cast<int64_t>(constants::NUM_DISCRETE_ACTIONS) == kNumActions);

    ModelSet template_models = build_models(dev, topo, 11, /*with_critic=*/true);
    T_CHECK(template_models.get("policy") != nullptr);
    T_CHECK(template_models.get("critic") != nullptr);

    const auto entries_dir = tmp.path() / "entries";
    std::filesystem::create_directories(entries_dir);

    // 1a) Directory entry with POLICY.pt only (no TRAIN_STATE.json).
    ModelSet dir_src = build_models(dev, topo, 101, false);
    const auto dir_src_params = clone_model_params(dir_src.get("policy"));
    const auto dir_v1 = entries_dir / "dir_v1";
    dir_src.save(dir_v1, /*save_optims=*/false);
    T_CHECK(std::filesystem::exists(dir_v1 / "POLICY.pt"));
    T_CHECK(!std::filesystem::exists(dir_v1 / "TRAIN_STATE.json"));
    T_CHECK(!std::filesystem::exists(dir_v1 / "SHARED_HEAD.pt"));

    // 1b) Directory entry with TRAIN_STATE.json.
    ModelSet state_src = build_models(dev, topo, 102, false);
    const auto state_src_params = clone_model_params(state_src.get("policy"));
    const auto dir_v2 = entries_dir / "dir_state_v2";
    state_src.save(dir_v2, false);
    write_text(dir_v2 / "TRAIN_STATE.json", train_state_json(topo, "1v1"));

    // 1c) .npz BC bundle exporting the template policy weights.
    const auto npz_path = entries_dir / "policy_template.npz";
    write_model_bundle_npz(npz_path, template_models, make_bundle_spec(topo, "1v1"));

    ManifestEntry e0 = make_entry("dir_v1", "dir_v1");
    e0.has_weight = true;
    e0.weight = 2.0;
    e0.has_elo = true;
    e0.elo = 1100.0;
    e0.has_tag = true;
    e0.tag = "bc";
    e0.has_source = true;
    e0.source = "stage1_bc";
    ManifestEntry e1 = make_entry("dir_state_v2", "dir_state_v2");
    e1.has_weight = true;
    e1.weight = 0.5;
    e1.has_elo = true;
    e1.elo = 900.0;
    ManifestEntry e2 = make_entry("npz_v3", "policy_template.npz");
    e2.has_weight = true;
    e2.weight = 1.25;
    e2.has_elo = true;
    e2.elo = 1050.0;
    write_manifest(entries_dir / "pool.json", "1v1", {e0, e1, e2});

    // 1d) Load via directory path containing pool.json.
    {
        PolicyVersionManager mgr(
            make_pool_cfg(entries_dir, 1.0f, PoolSampling::Uniform), base, dev);
        T_CHECK(mgr.pool_size() == 0U);
        T_CHECK(!mgr.has_opponents());
        T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 3U);
        T_CHECK(mgr.pool_size() == 3U);
        T_CHECK(mgr.has_opponents());
        const auto& pool = mgr.pool_entries();
        T_CHECK(pool.size() == 3U);
        if (pool.size() == 3U) {
            T_CHECK(pool[0].id == "dir_v1");
            T_CHECK(pool[1].id == "dir_state_v2");
            T_CHECK(pool[2].id == "npz_v3");
            T_CHECK(std::fabs(pool[0].weight - 2.0f) < 1e-6f);
            T_CHECK(std::fabs(pool[0].elo - 1100.0f) < 1e-6f);
            T_CHECK(pool[0].tag == "bc");
            T_CHECK(pool[0].source == "stage1_bc");
            T_CHECK(pool[1].tag.empty());
            T_CHECK(pool[1].source.empty());
            T_CHECK(std::fabs(pool[1].weight - 0.5f) < 1e-6f);
            T_CHECK(std::fabs(pool[1].elo - 900.0f) < 1e-6f);
            T_CHECK(std::fabs(pool[2].weight - 1.25f) < 1e-6f);
            T_CHECK(std::fabs(pool[2].elo - 1050.0f) < 1e-6f);
            T_CHECK(pool[0].global_steps == -1);
            T_CHECK(pool[1].global_steps == -1);
            T_CHECK(pool[2].global_steps == -1);
            T_CHECK(pool[0].path == dir_v1.lexically_normal());
            T_CHECK(pool[1].path == dir_v2.lexically_normal());
            T_CHECK(pool[2].path == npz_path.lexically_normal());
            for (const auto& entry : pool) {
                T_CHECK(entry.models != nullptr);
                T_CHECK(entry.models->get("policy") != nullptr);
                T_CHECK(entry.models->get("shared_head") == nullptr);
                T_CHECK(entry.models->get("critic") == nullptr);
                T_CHECK(!entry.models->get("policy")->is_training());
                for (const auto& p : entry.models->all_parameters()) {
                    T_CHECK(!p.requires_grad());
                }
            }
            T_CHECK_MSG(
                max_param_diff(dir_src_params, clone_model_params(pool[0].models->get("policy"))) == 0.0f,
                "dir_v1 weights differ from saved POLICY.pt");
            T_CHECK_MSG(
                max_param_diff(state_src_params, clone_model_params(pool[1].models->get("policy"))) == 0.0f,
                "dir_state_v2 weights differ from saved POLICY.pt");
            T_CHECK_MSG(
                max_param_diff(
                    clone_model_params(template_models.get("policy")),
                    clone_model_params(pool[2].models->get("policy"))) == 0.0f,
                "npz_v3 weights differ from exported policy");
            T_CHECK(model_param_diff(pool[0].models->get("policy"), pool[1].models->get("policy")) > 0.0f);
            T_CHECK(model_param_diff(pool[0].models->get("policy"), pool[2].models->get("policy")) > 0.0f);
        }
    }

    // 1e) Load via direct pool.json file path.
    {
        PolicyVersionManager mgr(
            make_pool_cfg(entries_dir / "pool.json", 0.5f, PoolSampling::Weighted), base, dev);
        T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 3U);
        T_CHECK(mgr.pool_size() == 3U);
        T_CHECK(mgr.pool_fraction() == 0.5f);
        T_CHECK(mgr.pool_sampling() == PoolSampling::Weighted);
        if (mgr.pool_size() == 3U) {
            T_CHECK(mgr.pool_entries()[2].id == "npz_v3");
            T_CHECK(model_param_diff(
                mgr.pool_entries()[0].models->get("policy"), dir_src.get("policy")) == 0.0f);
        }
    }

    // 1f) Empty opponent_pool path -> 0 entries and cleared selection state.
    {
        PolicyVersionConfig cfg{};
        PolicyVersionManager mgr(cfg, base, dev);
        T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 0U);
        T_CHECK(mgr.pool_size() == 0U);
        T_CHECK(!mgr.has_opponents());
        T_CHECK(mgr.last_selected_opponent_id().empty());
    }

    // 1g) Manifest with an empty entries array -> 0 entries.
    {
        const auto empty_manifest = entries_dir / "empty_pool.json";
        write_manifest(empty_manifest, "1v1", {});
        PolicyVersionManager mgr(
            make_pool_cfg(empty_manifest, 1.0f, PoolSampling::Uniform), base, dev);
        T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 0U);
        T_CHECK(mgr.pool_size() == 0U);
        T_CHECK(mgr.pool_entries().empty());
        T_CHECK(!mgr.has_opponents());
    }
}

// =============================================================================
// 1b. Shared-head template pool loading (SHARED_HEAD.pt present / missing)
// =============================================================================
void test_pool_loader_shared_head(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_shared");
    Topology shared_topo;
    shared_topo.shared_layers = {32}; // policy consumes 32 features
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/4242ULL);
    ModelSet template_shared = build_models(dev, shared_topo, 21, true);
    T_CHECK(template_shared.get("shared_head") != nullptr);
    T_CHECK(template_shared.get("policy") != nullptr);
    T_CHECK(template_shared.get("critic") != nullptr);
    T_CHECK(template_shared.get("policy")->config().num_inputs == 32);

    const auto root = tmp.path() / "shared_pool";
    std::filesystem::create_directories(root);

    ModelSet shared_src = build_models(dev, shared_topo, 301, false);
    shared_src.save(root / "shared_dir", false);
    T_CHECK(std::filesystem::exists(root / "shared_dir" / "POLICY.pt"));
    T_CHECK(std::filesystem::exists(root / "shared_dir" / "SHARED_HEAD.pt"));

    const auto npz_path = root / "shared_policy.npz";
    write_model_bundle_npz(npz_path, shared_src, make_bundle_spec(shared_topo, "1v1"));

    // 1) Shared template loads both directory and .npz entries.
    {
        const auto manifest = root / "pool.json";
        write_manifest(
            manifest, "1v1",
            {make_entry("shared_dir", "shared_dir"),
             make_entry("shared_npz", "shared_policy.npz")});
        PolicyVersionManager mgr(
            make_pool_cfg(manifest, 1.0f, PoolSampling::Uniform), base, dev);
        T_CHECK(mgr.load_opponent_pool(template_shared, "1v1") == 2U);
        T_CHECK(mgr.pool_size() == 2U);
        if (mgr.pool_size() == 2U) {
            T_CHECK(mgr.pool_entries()[0].id == "shared_dir");
            T_CHECK(mgr.pool_entries()[1].id == "shared_npz");
        }
        for (const auto& entry : mgr.pool_entries()) {
            T_CHECK(entry.models != nullptr);
            T_CHECK(entry.models->get("shared_head") != nullptr);
            T_CHECK(entry.models->get("policy") != nullptr);
            T_CHECK(entry.models->get("critic") == nullptr);
            T_CHECK(!entry.models->get("shared_head")->is_training());
            T_CHECK(!entry.models->get("policy")->is_training());
            for (const auto& p : entry.models->all_parameters()) {
                T_CHECK(!p.requires_grad());
            }
            T_CHECK(model_param_diff(
                entry.models->get("shared_head"), shared_src.get("shared_head")) == 0.0f);
            T_CHECK(model_param_diff(
                entry.models->get("policy"), shared_src.get("policy")) == 0.0f);
        }
    }

    // 2) Shared template + directory missing SHARED_HEAD.pt rejects; skip skips.
    ModelSet plain_src = build_models(dev, Topology{}, 302, false);
    plain_src.save(root / "missing_shared", false);
    T_CHECK(!std::filesystem::exists(root / "missing_shared" / "SHARED_HEAD.pt"));
    {
        const auto bad_manifest = root / "missing_shared_pool.json";
        write_manifest(bad_manifest, "1v1", {make_entry("missing_shared", "missing_shared")});
        expect_pool_load_throws(
            dev, base, template_shared, bad_manifest, "1v1", false, 0,
            "missing_shared", "SHARED_HEAD.pt",
            "shared template missing SHARED_HEAD.pt");
        const auto skipped = load_pool_ids(
            dev, base, template_shared, bad_manifest, "1v1", true, 0,
            "shared template skip missing SHARED_HEAD.pt");
        T_CHECK(skipped.empty());

        const auto mixed = root / "missing_shared_mixed.json";
        write_manifest(
            mixed, "1v1",
            {make_entry("missing_shared", "missing_shared"),
             make_entry("shared_dir", "shared_dir")});
        const auto ids = load_pool_ids(
            dev, base, template_shared, mixed, "1v1", true, 0, "shared mixed skip");
        T_CHECK(ids.size() == 1U && ids[0] == "shared_dir");
    }

    // 3) Non-shared template + directory containing SHARED_HEAD.pt rejects.
    {
        ModelSet plain_template = build_models(dev, Topology{}, 22, true);
        const auto manifest = root / "unexpected_shared.json";
        write_manifest(manifest, "1v1", {make_entry("shared_dir", "shared_dir")});
        expect_pool_load_throws(
            dev, base, plain_template, manifest, "1v1", false, 0,
            "shared_dir", "unexpected SHARED_HEAD.pt",
            "non-shared template rejects SHARED_HEAD.pt");
    }

    // 4) Shared template + TRAIN_STATE has_shared_head=false rejects.
    {
        shared_src.save(root / "shared_bad_state", false);
        write_text(root / "shared_bad_state" / "TRAIN_STATE.json",
            "{\"has_shared_head\": false}");
        const auto manifest = root / "shared_bad_state.json";
        write_manifest(manifest, "1v1", {make_entry("shared_bad_state", "shared_bad_state")});
        expect_pool_load_throws(
            dev, base, template_shared, manifest, "1v1", false, 0,
            "shared_bad_state", "has_shared_head mismatch",
            "shared TRAIN_STATE has_shared_head mismatch");
    }

    // 5) Shared template + .npz metadata mismatches.
    {
        // Metadata says shared_head=false (arrays built from non-shared policy).
        ModelSet plain_for_meta = build_models(dev, Topology{}, 23, false);
        auto plain_arrays = make_model_arrays(*plain_for_meta.get("policy"), "policy.");
        PolicyBundleSpec no_shared_spec = make_bundle_spec(Topology{}, "1v1");
        no_shared_spec.shared_head = false;
        no_shared_spec.shared_head_layers.clear();
        const auto no_shared_npz = root / "no_shared.npz";
        write_bytes(no_shared_npz, build_bundle_bytes(plain_arrays, make_metadata_json(no_shared_spec)));
        const auto m1 = root / "no_shared_manifest.json";
        write_manifest(m1, "1v1", {make_entry("no_shared_npz", "no_shared.npz")});
        expect_pool_load_throws(
            dev, base, template_shared, m1, "1v1", false, 0,
            "no_shared_npz", "shared_head",
            "shared template rejects npz shared_head=false");

        // Metadata says shared_head=true but shared_head_layers mismatch.
        auto shared_arrays = make_model_arrays(*shared_src.get("shared_head"), "shared_head.");
        auto policy_arrays = make_model_arrays(*shared_src.get("policy"), "policy.");
        shared_arrays.insert(shared_arrays.end(), policy_arrays.begin(), policy_arrays.end());
        PolicyBundleSpec bad_layers_spec = make_bundle_spec(shared_topo, "1v1");
        bad_layers_spec.shared_head_layers = {16};
        const auto bad_layers_npz = root / "shared_bad_layers.npz";
        write_bytes(
            bad_layers_npz,
            build_bundle_bytes(shared_arrays, make_metadata_json(bad_layers_spec)));
        const auto m2 = root / "shared_bad_layers_manifest.json";
        write_manifest(m2, "1v1", {make_entry("shared_bad_layers", "shared_bad_layers.npz")});
        expect_pool_load_throws(
            dev, base, template_shared, m2, "1v1", false, 0,
            "shared_bad_layers", "shared_head_layers mismatch",
            "shared template rejects npz shared_head_layers mismatch");
    }
}

// =============================================================================
// 2. Loader rejections, skip-incompatible, max_pool_entries
// =============================================================================
void test_pool_loader_rejections(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_reject");
    Topology topo;
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/4242ULL);
    ModelSet template_models = build_models(dev, topo, 11, true);

    const auto root = tmp.path() / "reject";
    std::filesystem::create_directories(root);

    ModelSet good_src = build_models(dev, topo, 101, false);
    good_src.save(root / "good_dir", false);
    const auto good_npz = root / "good.npz";
    write_model_bundle_npz(good_npz, template_models, make_bundle_spec(topo, "1v1"));
    const auto base_arrays = make_model_arrays(*template_models.get("policy"), "policy.");

    // --- Manifest-level errors ---------------------------------------------
    expect_pool_load_throws(
        dev, base, template_models, root / "does_not_exist", "1v1", false, 0,
        "does not exist", "", "nonexistent pool path");
    {
        const auto no_manifest_dir = root / "empty_dir";
        std::filesystem::create_directories(no_manifest_dir);
        expect_pool_load_throws(
            dev, base, template_models, no_manifest_dir, "1v1", false, 0,
            "pool.json", "", "directory without pool.json");
    }

    const auto manifest_path = root / "manifest.json";
    auto expect_manifest_throws = [&](const std::string& manifest_content,
                                      const std::string& a,
                                      const std::string& b,
                                      const std::string& label) {
        write_text(manifest_path, manifest_content);
        expect_pool_load_throws(
            dev, base, template_models, manifest_path, "1v1", false, 0, a, b, label);
    };

    expect_manifest_throws("{not valid json", "", "parse", "invalid manifest JSON");
    expect_manifest_throws("[]", "", "root must be an object", "manifest root array");
    expect_manifest_throws(
        "{\"mode\":\"1v1\",\"entries\":[]}", "", "version", "manifest missing version");
    expect_manifest_throws(
        "{\"version\":\"1\",\"mode\":\"1v1\",\"entries\":[]}", "", "version",
        "manifest string version");
    expect_manifest_throws(
        "{\"version\":2,\"mode\":\"1v1\",\"entries\":[]}", "", "version", "manifest version 2");
    expect_manifest_throws(
        "{\"version\":1.5,\"mode\":\"1v1\",\"entries\":[]}", "", "version",
        "manifest fractional version");
    expect_manifest_throws(
        "{\"version\":1,\"entries\":[]}", "", "mode", "manifest missing mode");
    expect_manifest_throws(
        "{\"version\":1,\"mode\":5,\"entries\":[]}", "", "mode", "manifest non-string mode");
    expect_manifest_throws(
        "{\"version\":1,\"mode\":\"2v2\",\"entries\":[]}", "mode", "2v2",
        "manifest mode mismatch");
    expect_manifest_throws(
        "{\"version\":1,\"mode\":\"1v1\"}", "", "entries", "manifest missing entries");
    expect_manifest_throws(
        "{\"version\":1,\"mode\":\"1v1\",\"entries\":42}", "", "entries",
        "manifest entries not array");
    expect_manifest_throws(
        "{\"version\":1,\"mode\":\"1v1\",\"entries\":[42]}", "", "must be an object",
        "manifest entry not object");

    // --- Entry metadata errors ---------------------------------------------
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1", {"{\"path\":\"good_dir\"}"}),
        "", "id", "entry missing id");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1", {"{\"id\":\"\",\"path\":\"good_dir\"}"}),
        "", "id", "entry empty id");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1", {"{\"id\":5,\"path\":\"good_dir\"}"}),
        "", "id", "entry non-string id");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1", {"{\"id\":\"e\",\"path\":\"\"}"}),
        "", "path", "entry empty path");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1", {"{\"id\":\"e\"}"}),
        "", "path", "entry missing path");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1", {
            "{\"id\":\"dup\",\"path\":\"good_dir\"}",
            "{\"id\":\"dup\",\"path\":\"good.npz\"}"}),
        "duplicate", "dup", "duplicate entry id");

    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"bad_w\",\"path\":\"good_dir\",\"weight\":-1.0}"}),
        "bad_w", "weight", "negative weight");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"bad_w2\",\"path\":\"good_dir\",\"weight\":\"x\"}"}),
        "bad_w2", "weight", "non-number weight");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"bad_w3\",\"path\":\"good_dir\",\"weight\":1e39}"}),
        "bad_w3", "weight", "overflowing weight");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"bad_e\",\"path\":\"good_dir\",\"elo\":\"x\"}"}),
        "bad_e", "elo", "non-number elo");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"bad_e2\",\"path\":\"good_dir\",\"elo\":1e39}"}),
        "bad_e2", "elo", "overflowing elo");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"bad_tag\",\"path\":\"good_dir\",\"tag\":5}"}),
        "bad_tag", "tag", "non-string tag");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"bad_src\",\"path\":\"good_dir\",\"source\":5}"}),
        "bad_src", "source", "non-string source");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"missing_path\",\"path\":\"nope\"}"}),
        "missing_path", "does not exist", "entry path missing");

    write_text(root / "weights.bin", "not a checkpoint");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"bad_ext\",\"path\":\"weights.bin\"}"}),
        "bad_ext", "unsupported file type", "unsupported entry extension");

    std::filesystem::create_directories(root / "empty_entry_dir");
    expect_manifest_throws(
        manifest_json_from_entry_jsons("1v1",
            {"{\"id\":\"no_policy\",\"path\":\"empty_entry_dir\"}"}),
        "no_policy", "missing POLICY.pt", "directory entry missing POLICY.pt");

    // Template missing policy.
    {
        write_text(manifest_path, manifest_json_from_entry_jsons("1v1", {
            "{\"id\":\"g\",\"path\":\"good_dir\"}"}));
        ModelSet no_policy;
        PolicyVersionManager mgr(
            make_pool_cfg(manifest_path, 1.0f, PoolSampling::Uniform), base, dev);
        bool threw = false;
        std::string msg;
        try {
            (void)mgr.load_opponent_pool(no_policy, "1v1");
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        T_CHECK(threw);
        T_CHECK_MSG(msg.find("policy") != std::string::npos,
            "template missing policy error: " << msg);
    }

    // --- TRAIN_STATE.json validation errors --------------------------------
    {
        const auto state_dir = root / "state_entry";
        good_src.save(state_dir, false);
        const auto state_manifest = root / "state_manifest.json";
        write_manifest(state_manifest, "1v1", {make_entry("state_entry", "state_entry")});
        const auto state_json_path = state_dir / "TRAIN_STATE.json";
        auto state_case = [&](const std::string& content,
                              const std::string& substr,
                              const std::string& label) {
            write_text(state_json_path, content);
            expect_pool_load_throws(
                dev, base, template_models, state_manifest, "1v1", false, 0,
                "state_entry", substr, label);
        };

        // Valid TRAIN_STATE.json loads.
        write_text(state_json_path, train_state_json(topo, "1v1"));
        {
            const auto ids = load_pool_ids(
                dev, base, template_models, state_manifest, "1v1", false, 0,
                "valid TRAIN_STATE");
            T_CHECK(ids.size() == 1U && ids[0] == "state_entry");
        }
        // Subset of optional fields is also accepted.
        write_text(state_json_path, "{\"mode\":\"1v1\"}");
        {
            const auto ids = load_pool_ids(
                dev, base, template_models, state_manifest, "1v1", false, 0,
                "subset TRAIN_STATE");
            T_CHECK(ids.size() == 1U && ids[0] == "state_entry");
        }

        state_case("{oops", "TRAIN_STATE.json invalid JSON", "TRAIN_STATE invalid JSON");
        state_case("[]", "root must be an object", "TRAIN_STATE root not object");
        state_case("{\"obs_dim\": 88}", "obs_dim mismatch", "TRAIN_STATE obs_dim mismatch");
        state_case("{\"num_actions\": 89}", "num_actions mismatch",
            "TRAIN_STATE num_actions mismatch");
        state_case("{\"mode\": \"2v2\"}", "mode mismatch", "TRAIN_STATE mode mismatch");
        state_case("{\"policy_layer_sizes\": [16, 16]}", "policy_layer_sizes mismatch",
            "TRAIN_STATE layers mismatch");
        state_case("{\"policy_layer_sizes\": \"bad\"}", "must be an array",
            "TRAIN_STATE layers not array");
        state_case("{\"policy_layer_sizes\": [32, \"x\"]}", "must contain only integers",
            "TRAIN_STATE layers non-number");
        state_case("{\"policy_layer_sizes\": [32, 32.5]}", "must contain only exact integers",
            "TRAIN_STATE layers non-integer");
        state_case("{\"activation\": \"relu\"}", "activation mismatch",
            "TRAIN_STATE activation mismatch");
        state_case("{\"activation\": 5}", "must be a string",
            "TRAIN_STATE activation non-string");
        state_case("{\"add_layer_norm\": true}", "add_layer_norm mismatch",
            "TRAIN_STATE layer_norm mismatch");
        state_case("{\"residual\": true}", "residual mismatch",
            "TRAIN_STATE residual mismatch");
        state_case("{\"has_shared_head\": true}", "has_shared_head mismatch",
            "TRAIN_STATE has_shared_head mismatch");
        state_case("{\"shared_head_layers\": [32]}", "shared_head_layers mismatch",
            "TRAIN_STATE shared_head_layers mismatch");
        state_case("{\"obs_dim\": \"89\"}", "'obs_dim' must be an integer",
            "TRAIN_STATE obs_dim non-number");
        state_case("{\"add_layer_norm\": \"true\"}", "must be a boolean",
            "TRAIN_STATE layer_norm non-bool");
        state_case("{\"obs_dim\": 89.5}", "must be an exact integer",
            "TRAIN_STATE obs_dim non-integer");
    }

    // --- .pt shape mismatch without TRAIN_STATE.json -----------------------
    {
        Topology small = topo;
        small.policy_layers = {16, 16};
        ModelSet small_src = build_models(dev, small, 103, false);
        small_src.save(root / "shape_bad_dir", false);
        const auto m = root / "shape_manifest.json";
        write_manifest(m, "1v1", {make_entry("shape_bad", "shape_bad_dir")});
        expect_pool_load_throws(
            dev, base, template_models, m, "1v1", false, 0,
            "shape_bad", "failed to load policy weights",
            "shape mismatch without TRAIN_STATE");
    }

    // --- .npz metadata / tensor validation errors --------------------------
    {
        const auto case_manifest = root / "npz_case_manifest.json";
        auto npz_case = [&](const PolicyBundleSpec& spec,
                            const std::vector<ArrayData>& arrays,
                            const std::string& substr,
                            const std::string& label,
                            bool invalid_metadata_json = false) {
            const auto p = root / "case.npz";
            write_bytes(
                p,
                build_bundle_bytes(
                    arrays, invalid_metadata_json ? "{bad json" : make_metadata_json(spec)));
            write_manifest(case_manifest, "1v1", {make_entry("npz_bad", "case.npz")});
            expect_pool_load_throws(
                dev, base, template_models, case_manifest, "1v1", false, 0,
                "npz_bad", substr, label);
        };

        const PolicyBundleSpec base_spec = make_bundle_spec(topo, "1v1");

        {
            auto s = base_spec;
            s.obs_dim = 88;
            npz_case(s, base_arrays, "obs_dim mismatch", "npz obs_dim mismatch");
        }
        {
            auto s = base_spec;
            s.num_actions = 89;
            npz_case(s, base_arrays, "num_actions mismatch", "npz num_actions mismatch");
        }
        {
            auto s = base_spec;
            s.policy_layer_sizes = {16, 16};
            npz_case(s, base_arrays, "policy_layer_sizes mismatch", "npz layers mismatch");
        }
        {
            auto s = base_spec;
            s.activation = "relu";
            npz_case(s, base_arrays, "activation mismatch", "npz activation mismatch");
        }
        {
            auto s = base_spec;
            s.layer_norm = true;
            npz_case(s, base_arrays, "layer_norm mismatch", "npz layer_norm mismatch");
        }
        {
            auto s = base_spec;
            s.residual = true;
            npz_case(s, base_arrays, "residual mismatch", "npz residual mismatch");
        }
        {
            auto s = base_spec;
            s.mode = "2v2";
            npz_case(s, base_arrays, "mode mismatch", "npz mode mismatch");
        }
        {
            auto s = base_spec;
            s.shared_head = true;
            npz_case(s, base_arrays, "shared_head", "npz shared_head mismatch");
        }
        {
            auto s = base_spec;
            s.normalize_obs = true;
            npz_case(s, base_arrays, "normalize_obs", "npz normalize_obs reject");
        }
        {
            auto s = base_spec;
            s.add_output_layer = false;
            npz_case(s, base_arrays, "add_output_layer", "npz add_output_layer reject");
        }
        {
            auto s = base_spec;
            s.format = "wrong-format";
            npz_case(s, base_arrays, "format", "npz format mismatch");
        }
        {
            auto s = base_spec;
            s.version = 2;
            npz_case(s, base_arrays, "version", "npz version mismatch");
        }
        npz_case(base_spec, base_arrays, "metadata JSON",
            "npz invalid metadata JSON", /*invalid_metadata_json=*/true);
        {
            auto arrays = base_arrays;
            arrays.erase(
                std::remove_if(
                    arrays.begin(), arrays.end(),
                    [](const ArrayData& a) { return a.key == "policy.0.bias"; }),
                arrays.end());
            npz_case(base_spec, arrays, "missing parameter tensor", "npz missing key");
        }
        {
            auto arrays = base_arrays;
            for (auto& a : arrays) {
                if (a.key == "policy.0.weight") {
                    a.shape = {32, 88};
                    a.values.assign(32 * 88, 0.01f);
                }
            }
            npz_case(base_spec, arrays, "shape mismatch", "npz shape mismatch");
        }
        {
            auto arrays = base_arrays;
            arrays[0].values[0] = std::numeric_limits<float>::quiet_NaN();
            npz_case(base_spec, arrays, "non-finite", "npz non-finite weight");
        }
        {
            auto arrays = base_arrays;
            ArrayData extra;
            extra.key = "policy.99.weight";
            extra.shape = {1};
            extra.values = {0.0f};
            arrays.push_back(extra);
            npz_case(base_spec, arrays, "unexpected extra", "npz extra key");
        }
    }

    // --- Skip-incompatible mixed manifest ----------------------------------
    {
        PolicyBundleSpec bad_spec = make_bundle_spec(topo, "1v1");
        bad_spec.obs_dim = 88;
        write_bytes(
            root / "npz_bad_obs.npz",
            build_bundle_bytes(base_arrays, make_metadata_json(bad_spec)));

        const auto mixed_manifest = root / "mixed_manifest.json";
        write_text(mixed_manifest, manifest_json_from_entry_jsons("1v1", {
            "{\"id\":\"bad_shape\",\"path\":\"shape_bad_dir\"}",
            "{\"id\":\"good_dir\",\"path\":\"good_dir\"}",
            "{\"id\":\"bad_npz\",\"path\":\"npz_bad_obs.npz\"}",
            "{\"id\":\"missing_path\",\"path\":\"nope\"}",
            "{\"id\":\"good_npz\",\"path\":\"good.npz\"}"}));

        expect_pool_load_throws(
            dev, base, template_models, mixed_manifest, "1v1", false, 0,
            "bad_shape", "", "mixed manifest fails without skip");

        const auto ids = load_pool_ids(
            dev, base, template_models, mixed_manifest, "1v1", true, 0, "mixed skip");
        T_CHECK(ids.size() == 2U);
        if (ids.size() == 2U) {
            T_CHECK(ids[0] == "good_dir");
            T_CHECK(ids[1] == "good_npz");
        }

        PolicyVersionConfig scfg = make_pool_cfg(mixed_manifest, 1.0f, PoolSampling::Uniform);
        scfg.pool_skip_incompatible = true;
        PolicyVersionManager smgr(scfg, base, dev);
        T_CHECK(smgr.load_opponent_pool(template_models, "1v1") == 2U);
        T_CHECK(smgr.pool_size() == 2U);
        if (smgr.pool_size() == 2U) {
            T_CHECK(model_param_diff(
                smgr.pool_entries()[0].models->get("policy"), good_src.get("policy")) == 0.0f);
            T_CHECK(model_param_diff(
                smgr.pool_entries()[1].models->get("policy"),
                template_models.get("policy")) == 0.0f);
        }
    }

    // --- All entries incompatible skipped -> empty pool --------------------
    {
        const auto all_bad = root / "all_bad_manifest.json";
        write_text(all_bad, manifest_json_from_entry_jsons("1v1", {
            "{\"id\":\"bad_shape\",\"path\":\"shape_bad_dir\"}",
            "{\"id\":\"bad_npz\",\"path\":\"npz_bad_obs.npz\"}",
            "{\"id\":\"missing_path\",\"path\":\"nope\"}"}));
        PolicyVersionConfig bcfg = make_pool_cfg(all_bad, 1.0f, PoolSampling::Uniform);
        bcfg.pool_skip_incompatible = true;
        PolicyVersionManager bmgr(bcfg, base, dev);
        T_CHECK(bmgr.load_opponent_pool(template_models, "1v1") == 0U);
        T_CHECK(bmgr.pool_size() == 0U);
        T_CHECK(bmgr.pool_entries().empty());
        T_CHECK(!bmgr.has_opponents());
        T_CHECK(std::fabs(bmgr.pool_elo() - bcfg.skill.initial_rating) < 1e-6f);
        T_CHECK(bmgr.last_selected_opponent_id().empty());
    }

    // --- max_pool_entries limit --------------------------------------------
    {
        const auto lim_manifest = root / "limit_manifest.json";
        write_text(lim_manifest, manifest_json_from_entry_jsons("1v1", {
            "{\"id\":\"g1\",\"path\":\"good_dir\"}",
            "{\"id\":\"g2\",\"path\":\"good.npz\"}",
            "{\"id\":\"g3\",\"path\":\"good_dir\"}"}));

        auto ids = load_pool_ids(
            dev, base, template_models, lim_manifest, "1v1", false, 2, "max 2");
        T_CHECK(ids.size() == 2U);
        if (ids.size() == 2U) {
            T_CHECK(ids[0] == "g1");
            T_CHECK(ids[1] == "g2");
        }
        ids = load_pool_ids(
            dev, base, template_models, lim_manifest, "1v1", false, 1, "max 1");
        T_CHECK(ids.size() == 1U && ids[0] == "g1");
        ids = load_pool_ids(
            dev, base, template_models, lim_manifest, "1v1", false, 0, "max 0 unlimited");
        T_CHECK(ids.size() == 3U);
        if (ids.size() == 3U) {
            T_CHECK(ids[2] == "g3");
        }

        // Skipped entries do not count against the loaded-entry cap.
        const auto lim_skip_manifest = root / "limit_skip_manifest.json";
        write_text(lim_skip_manifest, manifest_json_from_entry_jsons("1v1", {
            "{\"id\":\"bad\",\"path\":\"nope\"}",
            "{\"id\":\"g1\",\"path\":\"good_dir\"}",
            "{\"id\":\"g2\",\"path\":\"good.npz\"}"}));
        ids = load_pool_ids(
            dev, base, template_models, lim_skip_manifest, "1v1", true, 1,
            "max 1 with skip");
        T_CHECK(ids.size() == 1U && ids[0] == "g1");

        // Negative max_pool_entries rejected by constructor.
        PolicyVersionConfig ncfg = make_pool_cfg(lim_manifest, 1.0f, PoolSampling::Uniform);
        ncfg.max_pool_entries = -1;
        bool threw = false;
        try {
            PolicyVersionManager m(ncfg, base, dev);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "max_pool_entries=-1 accepted");
    }
}

// =============================================================================
// 3a. Empty pool -> legacy snapshot selection identical to baseline
// =============================================================================
void test_pool_selection_empty_pool_legacy(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_sel_empty");
    Topology topo;
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/987654321ULL);
    ModelSet template_models = build_models(dev, topo, 11, true);
    ModelSet v1_src = build_models(dev, topo, 101, true);
    ModelSet v2_src = build_models(dev, topo, 102, true);
    T_CHECK(model_param_diff(v1_src.get("policy"), v2_src.get("policy")) > 0.0f);

    const auto empty_manifest = tmp.path() / "empty_pool.json";
    write_manifest(empty_manifest, "1v1", {});

    PolicyVersionConfig baseline_cfg{};
    PolicyVersionManager baseline(baseline_cfg, base, dev);
    baseline.add_version(v1_src, 1000, 1);
    baseline.add_version(v2_src, 2000, 2);

    PolicyVersionConfig pool_cfg = make_pool_cfg(empty_manifest, 1.0f, PoolSampling::Uniform);
    PolicyVersionManager pooled(pool_cfg, base, dev);
    T_CHECK(pooled.load_opponent_pool(template_models, "1v1") == 0U);
    T_CHECK(pooled.pool_size() == 0U);
    T_CHECK(pooled.pool_fraction() == 1.0f);
    pooled.add_version(v1_src, 1000, 1);
    pooled.add_version(v2_src, 2000, 2);
    T_CHECK(baseline.num_versions() == 2U);
    T_CHECK(pooled.num_versions() == 2U);

    auto dst_base = PolicyVersionManager::clone_policy_models(template_models, dev);
    auto dst_pool = PolicyVersionManager::clone_policy_models(template_models, dev);

    // Explicit seed overload.
    for (uint64_t seed = 1; seed <= 12; ++seed) {
        const bool ok_base = baseline.select_opponent_and_copy(*dst_base, seed);
        const bool ok_pool = pooled.select_opponent_and_copy(*dst_pool, seed);
        T_CHECK(ok_base);
        T_CHECK(ok_pool);
        T_CHECK(baseline.last_selected_opponent_id().empty());
        T_CHECK(pooled.last_selected_opponent_id().empty());
        T_CHECK_MSG(
            modelset_policy_match(*dst_base, *dst_pool),
            "empty-pool selection diverged from baseline for seed " << seed);
        T_CHECK_MSG(
            find_matching_version(pooled, *dst_pool) >= 0,
            "empty-pool selection did not copy a snapshot version for seed " << seed);
    }

    // Member RNG path: identical seed sequence -> identical version picks.
    PolicyVersionManager baseline_seq(baseline_cfg, base, dev);
    baseline_seq.add_version(v1_src, 1000, 1);
    baseline_seq.add_version(v2_src, 2000, 2);
    PolicyVersionManager pooled_seq(pool_cfg, base, dev);
    T_CHECK(pooled_seq.load_opponent_pool(template_models, "1v1") == 0U);
    pooled_seq.add_version(v1_src, 1000, 1);
    pooled_seq.add_version(v2_src, 2000, 2);
    auto dst_seq_base = PolicyVersionManager::clone_policy_models(template_models, dev);
    auto dst_seq_pool = PolicyVersionManager::clone_policy_models(template_models, dev);
    std::vector<int> seq_base;
    std::vector<int> seq_pool;
    for (int i = 0; i < 10; ++i) {
        T_CHECK(baseline_seq.select_opponent_and_copy(*dst_seq_base));
        T_CHECK(pooled_seq.select_opponent_and_copy(*dst_seq_pool));
        T_CHECK(baseline_seq.last_selected_opponent_id().empty());
        T_CHECK(pooled_seq.last_selected_opponent_id().empty());
        T_CHECK(modelset_policy_match(*dst_seq_base, *dst_seq_pool));
        seq_base.push_back(find_matching_version(baseline_seq, *dst_seq_base));
        seq_pool.push_back(find_matching_version(pooled_seq, *dst_seq_pool));
    }
    T_CHECK(seq_base == seq_pool);
    T_CHECK(static_cast<int>(seq_base.size()) == 10);

    // Empty pool + no versions -> select returns false, no id, select_opponent null.
    {
        PolicyVersionManager empty_pool(pool_cfg, base, dev);
        T_CHECK(empty_pool.load_opponent_pool(template_models, "1v1") == 0U);
        T_CHECK(!empty_pool.has_opponents());
        T_CHECK(!empty_pool.select_opponent_and_copy(*dst_pool, 123));
        T_CHECK(empty_pool.last_selected_opponent_id().empty());
        T_CHECK(empty_pool.select_opponent() == nullptr);
    }
}

// =============================================================================
// 3b. pool_fraction=0 with versions + non-empty pool -> legacy RNG stream
// =============================================================================
void test_pool_selection_fraction_zero_no_rng_drift(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_sel_zero");
    Topology topo;
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/0xC0FFEE123ULL);
    ModelSet template_models = build_models(dev, topo, 11, true);
    ModelSet v1_src = build_models(dev, topo, 101, true);
    ModelSet v2_src = build_models(dev, topo, 102, true);
    ModelSet p1_src = build_models(dev, topo, 201, false);
    ModelSet p2_src = build_models(dev, topo, 202, false);
    p1_src.save(tmp.path() / "p1", false);
    p2_src.save(tmp.path() / "p2", false);
    write_manifest(
        tmp.path() / "pool.json", "1v1",
        {make_entry("p1", "p1"), make_entry("p2", "p2")});

    PolicyVersionConfig pool_cfg =
        make_pool_cfg(tmp.path() / "pool.json", 0.0f, PoolSampling::Weighted);
    PolicyVersionManager pooled(pool_cfg, base, dev);
    T_CHECK(pooled.load_opponent_pool(template_models, "1v1") == 2U);
    T_CHECK(pooled.pool_size() == 2U);
    pooled.add_version(v1_src, 1000, 1);
    pooled.add_version(v2_src, 2000, 2);
    T_CHECK(pooled.pool_fraction() == 0.0f);
    T_CHECK(pooled.has_opponents()); // versions non-empty

    PolicyVersionConfig baseline_cfg{};
    PolicyVersionManager baseline(baseline_cfg, base, dev);
    baseline.add_version(v1_src, 1000, 1);
    baseline.add_version(v2_src, 2000, 2);

    auto dst_base = PolicyVersionManager::clone_policy_models(template_models, dev);
    auto dst_pool = PolicyVersionManager::clone_policy_models(template_models, dev);

    for (uint64_t seed = 1; seed <= 16; ++seed) {
        T_CHECK(baseline.select_opponent_and_copy(*dst_base, seed));
        T_CHECK(pooled.select_opponent_and_copy(*dst_pool, seed));
        T_CHECK(baseline.last_selected_opponent_id().empty());
        T_CHECK(pooled.last_selected_opponent_id().empty());
        T_CHECK_MSG(
            modelset_policy_match(*dst_base, *dst_pool),
            "fraction=0 pool selection diverged from baseline for seed " << seed);
        T_CHECK(find_matching_version(pooled, *dst_pool) >= 0);
    }

    // Member RNG sequence equivalence.
    PolicyVersionManager baseline_seq(baseline_cfg, base, dev);
    baseline_seq.add_version(v1_src, 1000, 1);
    baseline_seq.add_version(v2_src, 2000, 2);
    PolicyVersionManager pooled_seq(pool_cfg, base, dev);
    T_CHECK(pooled_seq.load_opponent_pool(template_models, "1v1") == 2U);
    pooled_seq.add_version(v1_src, 1000, 1);
    pooled_seq.add_version(v2_src, 2000, 2);
    auto dst_seq_base = PolicyVersionManager::clone_policy_models(template_models, dev);
    auto dst_seq_pool = PolicyVersionManager::clone_policy_models(template_models, dev);
    for (int i = 0; i < 12; ++i) {
        T_CHECK(baseline_seq.select_opponent_and_copy(*dst_seq_base));
        T_CHECK(pooled_seq.select_opponent_and_copy(*dst_seq_pool));
        T_CHECK(pooled_seq.last_selected_opponent_id().empty());
        T_CHECK(modelset_policy_match(*dst_seq_base, *dst_seq_pool));
        T_CHECK(find_matching_version(baseline_seq, *dst_seq_base) ==
                find_matching_version(pooled_seq, *dst_seq_pool));
    }

    // Hot reload: enabling the pool selects pool entries; disabling returns to legacy.
    pooled.set_pool_params(1.0f, PoolSampling::Uniform);
    T_CHECK(pooled.pool_fraction() == 1.0f);
    T_CHECK(pooled.select_opponent_and_copy(*dst_pool, 5));
    const std::string pool_id = pooled.last_selected_opponent_id();
    T_CHECK(pool_id == "p1" || pool_id == "p2");
    const PoolEntry* entry = find_pool_entry(pooled, pool_id);
    T_CHECK(entry != nullptr && entry->models != nullptr);
    if (entry != nullptr && entry->models != nullptr) {
        T_CHECK(modelset_policy_match(*dst_pool, *entry->models));
    }
    T_CHECK(find_matching_version(pooled, *dst_pool) == -1);

    pooled.set_pool_params(0.0f, PoolSampling::Uniform);
    T_CHECK(pooled.pool_fraction() == 0.0f);
    T_CHECK(pooled.select_opponent_and_copy(*dst_pool, 5));
    T_CHECK(pooled.last_selected_opponent_id().empty());
    T_CHECK(find_matching_version(pooled, *dst_pool) >= 0);
    T_CHECK(modelset_policy_match(*dst_pool, *dst_base) == false ||
            find_matching_version(baseline, *dst_base) == find_matching_version(pooled, *dst_pool));
}

// =============================================================================
// 3c. pool_fraction=1 (versions empty/non-empty) + fraction=0.5 statistics
// =============================================================================
void test_pool_selection_fraction_one_and_half(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_sel_frac");
    Topology topo;
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/0xABCDEF1234567ULL);
    ModelSet template_models = build_models(dev, topo, 11, true);
    ModelSet p1_src = build_models(dev, topo, 201, false);
    ModelSet p2_src = build_models(dev, topo, 202, false);
    p1_src.save(tmp.path() / "p1", false);
    p2_src.save(tmp.path() / "p2", false);
    write_manifest(
        tmp.path() / "pool.json", "1v1",
        {make_entry("p1", "p1"), make_entry("p2", "p2")});

    // --- fraction=1, versions empty ----------------------------------------
    {
        PolicyVersionConfig cfg =
            make_pool_cfg(tmp.path() / "pool.json", 1.0f, PoolSampling::Uniform);
        PolicyVersionManager mgr(cfg, base, dev);
        T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 2U);
        T_CHECK(mgr.has_opponents());
        auto dst = PolicyVersionManager::clone_policy_models(template_models, dev);
        const auto ptrs_before = param_data_ptrs(*dst);
        mgr.clear_last_selection();
        T_CHECK(mgr.last_selected_opponent_id().empty());

        std::string first_id;
        bool saw_p1 = false;
        bool saw_p2 = false;
        for (uint64_t seed = 20; seed < 40; ++seed) {
            T_CHECK(mgr.select_opponent_and_copy(*dst, seed));
            const std::string id = mgr.last_selected_opponent_id();
            T_CHECK(id == "p1" || id == "p2");
            if (seed == 20) {
                first_id = id;
            }
            saw_p1 = saw_p1 || id == "p1";
            saw_p2 = saw_p2 || id == "p2";
            const PoolEntry* entry = find_pool_entry(mgr, id);
            T_CHECK(entry != nullptr && entry->models != nullptr);
            if (entry != nullptr && entry->models != nullptr) {
                T_CHECK_MSG(
                    modelset_policy_match(*dst, *entry->models),
                    "fraction=1 dst weights mismatch for entry " << id);
            }
            T_CHECK_MSG(
                param_data_ptrs(*dst) == ptrs_before,
                "fraction=1 selection reallocated dst parameter storage");
        }
        T_CHECK_MSG(saw_p1 && saw_p2, "uniform pool selection missed an entry");
        // Deterministic with the same seed.
        T_CHECK(mgr.select_opponent_and_copy(*dst, 20));
        T_CHECK(mgr.last_selected_opponent_id() == first_id);
        // clear_last_selection resets.
        mgr.clear_last_selection();
        T_CHECK(mgr.last_selected_opponent_id().empty());
        // Member rng path sets id and preserves addresses.
        T_CHECK(mgr.select_opponent_and_copy(*dst));
        T_CHECK(!mgr.last_selected_opponent_id().empty());
        T_CHECK(param_data_ptrs(*dst) == ptrs_before);
    }

    // --- fraction=1, versions non-empty -> pool always wins ----------------
    ModelSet v1_src = build_models(dev, topo, 101, true);
    ModelSet v2_src = build_models(dev, topo, 102, true);
    {
        PolicyVersionConfig cfg =
            make_pool_cfg(tmp.path() / "pool.json", 1.0f, PoolSampling::Uniform);
        PolicyVersionManager mgr(cfg, base, dev);
        T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 2U);
        mgr.add_version(v1_src, 1000, 1);
        mgr.add_version(v2_src, 2000, 2);
        auto dst = PolicyVersionManager::clone_policy_models(template_models, dev);
        const auto ptrs_before = param_data_ptrs(*dst);
        for (uint64_t seed = 40; seed < 60; ++seed) {
            T_CHECK(mgr.select_opponent_and_copy(*dst, seed));
            const std::string id = mgr.last_selected_opponent_id();
            T_CHECK(id == "p1" || id == "p2");
            const int entry_idx = find_matching_entry(mgr, *dst);
            T_CHECK_MSG(
                entry_idx >= 0,
                "fraction=1 with versions did not copy a pool entry for seed " << seed);
            if (entry_idx >= 0) {
                T_CHECK(mgr.pool_entries()[static_cast<size_t>(entry_idx)].id == id);
            }
            T_CHECK_MSG(
                find_matching_version(mgr, *dst) == -1,
                "fraction=1 with versions copied a snapshot for seed " << seed);
            T_CHECK(param_data_ptrs(*dst) == ptrs_before);
        }
    }

    // --- fraction=0.5 statistical balance + reproducibility ----------------
    constexpr int kDraws = 400;
    PolicyVersionConfig cfg_half =
        make_pool_cfg(tmp.path() / "pool.json", 0.5f, PoolSampling::Uniform);

    auto run_half = [&](PolicyVersionManager& mgr,
                        std::vector<int>& flags,
                        std::vector<std::string>& selected_ids) {
        T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 2U);
        mgr.add_version(v1_src, 1000, 1);
        mgr.add_version(v2_src, 2000, 2);
        auto dst = PolicyVersionManager::clone_policy_models(template_models, dev);
        flags.clear();
        selected_ids.clear();
        flags.reserve(kDraws);
        selected_ids.reserve(kDraws);
        for (int i = 0; i < kDraws; ++i) {
            T_CHECK(mgr.select_opponent_and_copy(*dst));
            const std::string id = mgr.last_selected_opponent_id();
            if (!id.empty()) {
                flags.push_back(1);
                selected_ids.push_back(id);
                T_CHECK(id == "p1" || id == "p2");
            } else {
                flags.push_back(0);
                selected_ids.push_back("");
            }
        }
        // Spot-check final copied weights.
        const std::string final_id = mgr.last_selected_opponent_id();
        if (!final_id.empty()) {
            const PoolEntry* e = find_pool_entry(mgr, final_id);
            T_CHECK(e != nullptr && e->models != nullptr);
            if (e != nullptr && e->models != nullptr) {
                T_CHECK(modelset_policy_match(*dst, *e->models));
            }
        } else {
            T_CHECK_MSG(
                find_matching_version(mgr, *dst) >= 0,
                "fraction=0.5 snapshot selection did not copy a version");
        }
    };

    PolicyVersionManager m1(cfg_half, base, dev);
    std::vector<int> flags1;
    std::vector<std::string> ids1;
    run_half(m1, flags1, ids1);
    const int pool_count1 = static_cast<int>(
        std::count(flags1.begin(), flags1.end(), 1));
    const int snap_count1 = static_cast<int>(
        std::count(flags1.begin(), flags1.end(), 0));
    T_CHECK(pool_count1 + snap_count1 == kDraws);
    T_CHECK_MSG(pool_count1 >= 140 && pool_count1 <= 260, "pool_count=" << pool_count1);
    T_CHECK_MSG(snap_count1 >= 140 && snap_count1 <= 260, "snap_count=" << snap_count1);

    PolicyVersionManager m2(cfg_half, base, dev);
    std::vector<int> flags2;
    std::vector<std::string> ids2;
    run_half(m2, flags2, ids2);
    T_CHECK(flags1 == flags2);
    T_CHECK(ids1 == ids2);
    T_CHECK(
        static_cast<int>(std::count(flags2.begin(), flags2.end(), 1)) == pool_count1);
}

// =============================================================================
// 3d. Sampling modes (uniform/weighted/elo/latest) + validation
// =============================================================================
void test_pool_sampling_modes_and_validation(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_sampling");
    Topology topo;
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/0x5EED1234ULL, 2);
    ModelSet template_models = build_models(dev, topo, 11, true);

    for (const char* id : {"a", "b", "c"}) {
        ModelSet src = build_models(
            dev, topo, id[0] == 'a' ? 201 : (id[0] == 'b' ? 202 : 203), false);
        src.save(tmp.path() / id, false);
    }

    ManifestEntry ea = make_entry("a", "a");
    ea.has_weight = true;
    ea.weight = 1.0;
    ea.has_elo = true;
    ea.elo = 1000.0;
    ea.has_global_steps = true;
    ea.global_steps = 100;
    ManifestEntry eb = make_entry("b", "b");
    eb.has_weight = true;
    eb.weight = 0.0;
    eb.has_elo = true;
    eb.elo = 1400.0;
    eb.has_global_steps = true;
    eb.global_steps = 300;
    ManifestEntry ec = make_entry("c", "c");
    ec.has_weight = true;
    ec.weight = 9.0;
    ec.has_elo = true;
    ec.elo = 1200.0;
    ec.has_global_steps = true;
    ec.global_steps = 200;
    const std::vector<ManifestEntry> entries{ea, eb, ec};
    write_manifest(tmp.path() / "pool.json", "1v1", entries);

    // --- Uniform ------------------------------------------------------------
    {
        PolicyVersionConfig cfg =
            make_pool_cfg(tmp.path() / "pool.json", 1.0f, PoolSampling::Uniform);
        const auto ids1 = sample_pool_ids(
            dev, base, template_models, cfg, 300, false, 0.0f,
            PoolSampling::Uniform, "uniform1");
        const auto counts = count_ids(ids1);
        T_CHECK_MSG(counts.size() == 3U, "uniform selected " << counts.size() << " ids");
        for (const char* id : {"a", "b", "c"}) {
            const int c = counts.count(id) != 0 ? counts.at(id) : 0;
            T_CHECK_MSG(c >= 40 && c <= 160, "uniform count for " << id << "=" << c);
        }
        const auto ids2 = sample_pool_ids(
            dev, base, template_models, cfg, 300, false, 0.0f,
            PoolSampling::Uniform, "uniform2");
        T_CHECK(ids1 == ids2);

        // Hot reload via set_pool_params -> Latest.
        const auto ids_latest = sample_pool_ids(
            dev, base, template_models, cfg, 5, true, 1.0f, PoolSampling::Latest,
            "uniform_to_latest");
        for (const auto& id : ids_latest) {
            T_CHECK_MSG(id == "b", "set_pool_params Latest picked " << id);
        }
        // Hot reload via set_pool_params -> Weighted.
        const auto ids_weighted = sample_pool_ids(
            dev, base, template_models, cfg, 100, true, 1.0f, PoolSampling::Weighted,
            "uniform_to_weighted");
        const auto wcounts = count_ids(ids_weighted);
        const int wc = wcounts.count("c") != 0 ? wcounts.at("c") : 0;
        T_CHECK_MSG(wc > 60, "set_pool_params Weighted picked c " << wc << "/100");
    }

    // --- Latest -------------------------------------------------------------
    {
        PolicyVersionConfig cfg =
            make_pool_cfg(tmp.path() / "pool.json", 1.0f, PoolSampling::Latest);
        const auto ids = sample_pool_ids(
            dev, base, template_models, cfg, 12, false, 0.0f,
            PoolSampling::Uniform, "latest");
        for (const auto& id : ids) {
            T_CHECK_MSG(id == "b", "latest picked " << id);
        }

        // Without global_steps on any entry -> last manifest entry ("c").
        std::vector<ManifestEntry> no_steps;
        for (auto e : entries) {
            e.has_global_steps = false;
            e.global_steps = -1;
            no_steps.push_back(e);
        }
        write_manifest(tmp.path() / "pool_no_steps.json", "1v1", no_steps);
        PolicyVersionConfig cfg2 =
            make_pool_cfg(tmp.path() / "pool_no_steps.json", 1.0f, PoolSampling::Latest);
        const auto ids2 = sample_pool_ids(
            dev, base, template_models, cfg2, 8, false, 0.0f,
            PoolSampling::Uniform, "latest_no_steps");
        for (const auto& id : ids2) {
            T_CHECK_MSG(id == "c", "latest without steps picked " << id);
        }
    }

    // --- Weighted -----------------------------------------------------------
    {
        PolicyVersionConfig cfg =
            make_pool_cfg(tmp.path() / "pool.json", 1.0f, PoolSampling::Weighted);
        const auto ids1 = sample_pool_ids(
            dev, base, template_models, cfg, 400, false, 0.0f,
            PoolSampling::Uniform, "weighted1");
        const auto counts = count_ids(ids1);
        const int ca = counts.count("a") != 0 ? counts.at("a") : 0;
        const int cb = counts.count("b") != 0 ? counts.at("b") : 0;
        const int cc = counts.count("c") != 0 ? counts.at("c") : 0;
        T_CHECK_MSG(ca + cb + cc == 400, "weighted counts sum=" << (ca + cb + cc));
        T_CHECK_MSG(cc > 300, "weighted heavy count=" << cc);
        T_CHECK_MSG(cb == 0, "weighted zero-weight entry selected " << cb << " times");
        T_CHECK_MSG(ca >= 5, "weighted light count=" << ca);
        const auto ids2 = sample_pool_ids(
            dev, base, template_models, cfg, 400, false, 0.0f,
            PoolSampling::Uniform, "weighted2");
        T_CHECK(ids1 == ids2);
        T_CHECK(count_ids(ids2) == counts);

        // All weights zero -> uniform fallback.
        std::vector<ManifestEntry> zero_entries;
        for (auto e : entries) {
            e.has_weight = true;
            e.weight = 0.0;
            zero_entries.push_back(e);
        }
        write_manifest(tmp.path() / "pool_zero_weights.json", "1v1", zero_entries);
        PolicyVersionConfig zcfg = make_pool_cfg(
            tmp.path() / "pool_zero_weights.json", 1.0f, PoolSampling::Weighted);
        const auto zids = sample_pool_ids(
            dev, base, template_models, zcfg, 200, false, 0.0f,
            PoolSampling::Uniform, "weighted_zero_fallback");
        const auto zcounts = count_ids(zids);
        T_CHECK(zcounts.size() == 3U);
        for (const char* id : {"a", "b", "c"}) {
            const int c = zcounts.count(id) != 0 ? zcounts.at(id) : 0;
            T_CHECK_MSG(c >= 20 && c <= 120, "zero-weight fallback count for "
                << id << "=" << c);
        }
    }

    // --- Elo ----------------------------------------------------------------
    {
        PolicyVersionConfig cfg =
            make_pool_cfg(tmp.path() / "pool.json", 1.0f, PoolSampling::Elo);
        const auto ids1 = sample_pool_ids(
            dev, base, template_models, cfg, 400, false, 0.0f,
            PoolSampling::Uniform, "elo1");
        const auto counts = count_ids(ids1);
        const int ca = counts.count("a") != 0 ? counts.at("a") : 0;
        const int cb = counts.count("b") != 0 ? counts.at("b") : 0;
        const int cc = counts.count("c") != 0 ? counts.at("c") : 0;
        T_CHECK_MSG(ca + cb + cc == 400, "elo counts sum=" << (ca + cb + cc));
        T_CHECK_MSG(cb > 220, "elo highest count=" << cb);
        T_CHECK_MSG(
            cb > ca + cc,
            "elo did not favor highest elo: b=" << cb << " a=" << ca << " c=" << cc);
        T_CHECK_MSG(
            cc > ca,
            "elo should favor mid elo over low elo: c=" << cc << " a=" << ca);
        const auto ids2 = sample_pool_ids(
            dev, base, template_models, cfg, 400, false, 0.0f,
            PoolSampling::Uniform, "elo2");
        T_CHECK(ids1 == ids2);
        T_CHECK(count_ids(ids2) == counts);
    }

    // --- Constructor / set_pool_params validation ---------------------------
    {
        auto expect_ctor_throws = [&](PolicyVersionConfig cfg,
                                      const std::string& substr,
                                      const std::string& label) {
            bool threw = false;
            std::string msg;
            try {
                PolicyVersionManager m(cfg, base, dev);
            } catch (const std::exception& e) {
                threw = true;
                msg = e.what();
            }
            T_CHECK_MSG(threw, label << ": did not throw");
            if (threw && !substr.empty()) {
                T_CHECK_MSG(msg.find(substr) != std::string::npos,
                    label << ": missing '" << substr << "' in: " << msg);
            }
        };

        PolicyVersionConfig c =
            make_pool_cfg(tmp.path() / "pool.json", 0.5f, PoolSampling::Uniform);
        c.pool_fraction = std::numeric_limits<float>::quiet_NaN();
        expect_ctor_throws(c, "pool_fraction", "NaN pool_fraction");

        c = make_pool_cfg(tmp.path() / "pool.json", 0.5f, PoolSampling::Uniform);
        c.pool_fraction = std::numeric_limits<float>::infinity();
        expect_ctor_throws(c, "pool_fraction", "Inf pool_fraction");

        c = make_pool_cfg(tmp.path() / "pool.json", 0.5f, PoolSampling::Uniform);
        c.pool_sampling = static_cast<PoolSampling>(99);
        expect_ctor_throws(c, "pool_sampling", "invalid pool_sampling");

        c = make_pool_cfg(tmp.path() / "pool.json", 0.5f, PoolSampling::Uniform);
        c.max_pool_entries = -1;
        expect_ctor_throws(c, "max_pool_entries", "negative max_pool_entries");

        // Clamping on construction.
        c = make_pool_cfg(tmp.path() / "pool.json", 2.5f, PoolSampling::Elo);
        {
            PolicyVersionManager m(c, base, dev);
            T_CHECK(m.pool_fraction() == 1.0f);
            T_CHECK(m.pool_sampling() == PoolSampling::Elo);
        }
        c.pool_fraction = -0.25f;
        {
            PolicyVersionManager m(c, base, dev);
            T_CHECK(m.pool_fraction() == 0.0f);
        }

        // set_pool_params validation and clamping.
        PolicyVersionManager m(
            make_pool_cfg(tmp.path() / "pool.json", 0.0f, PoolSampling::Uniform), base, dev);
        m.set_pool_params(0.75f, PoolSampling::Weighted);
        T_CHECK(m.pool_fraction() == 0.75f);
        T_CHECK(m.pool_sampling() == PoolSampling::Weighted);
        m.set_pool_params(2.0f, PoolSampling::Latest);
        T_CHECK(m.pool_fraction() == 1.0f);
        T_CHECK(m.pool_sampling() == PoolSampling::Latest);
        m.set_pool_params(-1.0f, PoolSampling::Elo);
        T_CHECK(m.pool_fraction() == 0.0f);
        T_CHECK(m.pool_sampling() == PoolSampling::Elo);

        bool threw = false;
        try {
            m.set_pool_params(std::numeric_limits<float>::quiet_NaN(), PoolSampling::Uniform);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "set_pool_params accepted NaN fraction");
        threw = false;
        try {
            m.set_pool_params(0.5f, static_cast<PoolSampling>(42));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "set_pool_params accepted invalid sampling");
        // Failed calls must not modify state.
        T_CHECK(m.pool_fraction() == 0.0f);
        T_CHECK(m.pool_sampling() == PoolSampling::Elo);
    }
}

// =============================================================================
// 4. Pool ELO / skill matches
// =============================================================================
void test_pool_skill_matches(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_skill");
    Topology topo;
    ModelSet template_models = build_models(dev, topo, 11, true);
    const auto pool_dir = tmp.path() / "pool";
    std::filesystem::create_directories(pool_dir);
    ModelSet e1 = build_models(dev, topo, 201, false);
    ModelSet e2 = build_models(dev, topo, 202, false);
    e1.save(pool_dir / "e1", false);
    e2.save(pool_dir / "e2", false);
    write_manifest(
        pool_dir / "pool.json", "1v1",
        {make_entry("e1", "e1"), make_entry("e2", "e2")});

    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/4242ULL, /*num_envs=*/4);
    PolicyVersionConfig cfg =
        make_pool_cfg(pool_dir / "pool.json", 1.0f, PoolSampling::Uniform);
    cfg.skill.enabled = true;
    cfg.skill.num_envs = 8;
    cfg.skill.eval_steps = 8;
    cfg.skill.update_interval = 1;
    cfg.skill.rating_inc = 16.0f;
    cfg.skill.initial_rating = 1000.0f;

    ModelSet current_models = build_models(dev, topo, 55, true);

    auto check_common_result = [&](const SkillMatchResult& r, const char* tag) {
        T_CHECK_MSG(std::isfinite(r.elo_rating), tag << " elo_rating non-finite");
        T_CHECK_MSG(std::isfinite(r.win_rate), tag << " win_rate non-finite");
        T_CHECK_MSG(r.win_rate == -1.0f || (r.win_rate >= 0.0f && r.win_rate <= 1.0f),
            tag << " win_rate out of range: " << r.win_rate);
        T_CHECK_MSG(std::isfinite(r.elo_delta), tag << " elo_delta non-finite");
        T_CHECK_MSG(std::isfinite(r.pool_elo) && r.pool_elo >= 0.0f,
            tag << " pool_elo invalid: " << r.pool_elo);
        T_CHECK_MSG(std::isfinite(r.pool_win_rate),
            tag << " pool_win_rate non-finite");
        T_CHECK_MSG(r.pool_win_rate >= -1.0f && r.pool_win_rate <= 1.0f,
            tag << " pool_win_rate out of range: " << r.pool_win_rate);
        T_CHECK_MSG(r.pool_win_rate == -1.0f ||
                (r.pool_win_rate >= 0.0f && r.pool_win_rate <= 1.0f),
            tag << " pool_win_rate not -1 or in [0,1]: " << r.pool_win_rate);
        T_CHECK_MSG(std::isfinite(r.pool_elo_delta),
            tag << " pool_elo_delta non-finite");
    };

    // Pool-only (versions empty) with skill enabled.
    {
        PolicyVersionManager mgr(cfg, base, dev);
        T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 2U);
        T_CHECK(mgr.pool_size() == 2U);
        T_CHECK(mgr.versions().empty());
        T_CHECK(mgr.has_opponents());
        T_CHECK(mgr.last_pool_win_rate() == -1.0f);
        T_CHECK(std::fabs(mgr.pool_elo() - 1000.0f) < 1e-4f);
        T_CHECK(mgr.current_ratings().data.empty());
        T_CHECK(mgr.ratings_to_json() == "{}");

        current_models.set_train(true);
        T_CHECK(current_models.get("policy")->is_training());
        T_CHECK(current_models.get("critic")->is_training());

        const SkillMatchResult r1 = mgr.run_skill_matches(current_models);
        T_CHECK(r1.pool_ran);
        T_CHECK(r1.pool_opponent_id == "e1" || r1.pool_opponent_id == "e2");
        T_CHECK(!r1.ran); // no snapshot versions
        T_CHECK(r1.opponent_version_steps == -1);
        check_common_result(r1, "r1");
        T_CHECK(std::fabs(r1.pool_elo - mgr.pool_elo()) < 1e-6f);
        T_CHECK(std::fabs(mgr.last_pool_win_rate() - r1.pool_win_rate) < 1e-6f);
        T_CHECK(mgr.current_ratings().data.count("pool") == 1U);
        T_CHECK(std::isfinite(mgr.current_ratings().get_rating_or("pool", -1.0f)));
        T_CHECK(std::fabs(
            mgr.current_ratings().get_rating_or("pool", -1.0f) - mgr.pool_elo()) < 1e-6f);
        T_CHECK(mgr.last_skill_result().pool_ran);
        T_CHECK(mgr.last_skill_result().pool_opponent_id == r1.pool_opponent_id);
        T_CHECK(current_models.get("policy")->is_training());
        T_CHECK(current_models.get("critic")->is_training());
        for (const auto& e : mgr.pool_entries()) {
            T_CHECK(std::isfinite(e.elo));
        }

        // Repeated matches: finite ELO updates, entry ELO consistency, train state.
        float prev_elo = mgr.pool_elo();
        const std::string first_opponent = r1.pool_opponent_id;
        SkillMatchResult r_last = r1;
        for (int i = 0; i < 3; ++i) {
            std::vector<float> elos_before;
            for (const auto& e : mgr.pool_entries()) {
                elos_before.push_back(e.elo);
            }
            r_last = mgr.run_skill_matches(current_models);
            T_CHECK(r_last.pool_ran);
            T_CHECK(r_last.pool_opponent_id == "e1" || r_last.pool_opponent_id == "e2");
            T_CHECK(!r_last.ran);
            check_common_result(r_last, "repeat");
            T_CHECK(std::fabs(mgr.pool_elo() - r_last.pool_elo) < 1e-6f);
            T_CHECK(std::fabs(mgr.last_pool_win_rate() - r_last.pool_win_rate) < 1e-6f);
            T_CHECK_MSG(
                std::fabs((r_last.pool_elo - prev_elo) - r_last.pool_elo_delta) < 1e-4f,
                "pool_elo delta mismatch: before=" << prev_elo
                    << " after=" << r_last.pool_elo
                    << " delta=" << r_last.pool_elo_delta);
            prev_elo = r_last.pool_elo;
            for (size_t j = 0; j < mgr.pool_entries().size(); ++j) {
                const PoolEntry& e = mgr.pool_entries()[j];
                T_CHECK(std::isfinite(e.elo));
                if (e.id == r_last.pool_opponent_id) {
                    T_CHECK_MSG(
                        std::fabs((elos_before[j] - r_last.pool_elo_delta) - e.elo) < 1e-3f,
                        "selected entry elo not updated by -delta: id=" << e.id);
                } else {
                    T_CHECK_MSG(
                        std::fabs(elos_before[j] - e.elo) < 1e-6f,
                        "non-selected entry elo changed: id=" << e.id);
                }
            }
            T_CHECK(current_models.get("policy")->is_training());
            T_CHECK(std::isfinite(mgr.pool_elo()));
            T_CHECK(mgr.pool_elo() > -100000.0f && mgr.pool_elo() < 100000.0f);
        }
        T_CHECK(std::fabs(mgr.last_pool_win_rate() - r_last.pool_win_rate) < 1e-6f);

        // Fixed-seed determinism: an identical manager reproduces the first match.
        {
            PolicyVersionManager mgr_det(cfg, base, dev);
            T_CHECK(mgr_det.load_opponent_pool(template_models, "1v1") == 2U);
            ModelSet current_det = build_models(dev, topo, 55, true);
            const SkillMatchResult rd = mgr_det.run_skill_matches(current_det);
            T_CHECK(rd.pool_ran);
            T_CHECK(rd.pool_opponent_id == first_opponent);
            T_CHECK(rd.ran == r1.ran);
            T_CHECK_MSG(rd.new_goals == r1.new_goals && rd.old_goals == r1.old_goals,
                "fixed-seed skill match goals differ: (" << rd.new_goals << ","
                    << rd.old_goals << ") vs (" << r1.new_goals << "," << r1.old_goals << ")");
            T_CHECK(rd.pool_win_rate == r1.pool_win_rate);
            T_CHECK(std::fabs(rd.pool_elo - r1.pool_elo) < 1e-6f);
            T_CHECK(std::fabs(rd.pool_elo_delta - r1.pool_elo_delta) < 1e-6f);
        }

        // With versions populated, existing snapshot skill behavior is preserved.
        mgr.add_version(current_models, /*global_steps=*/1000, /*update=*/1);
        T_CHECK(mgr.num_versions() == 1U);
        current_models.set_train(true);
        const SkillMatchResult r_snap = mgr.run_skill_matches(current_models);
        check_common_result(r_snap, "snapshot+pool");
        T_CHECK(r_snap.ran);
        T_CHECK(r_snap.opponent_version_steps == 1000);
        T_CHECK(std::fabs(mgr.last_win_rate() - r_snap.win_rate) < 1e-6f);
        T_CHECK(r_snap.pool_ran);
        T_CHECK(r_snap.pool_opponent_id == "e1" || r_snap.pool_opponent_id == "e2");
        T_CHECK(std::fabs(mgr.last_pool_win_rate() - r_snap.pool_win_rate) < 1e-6f);
        T_CHECK(std::fabs(mgr.pool_elo() - r_snap.pool_elo) < 1e-6f);
        T_CHECK(std::isfinite(mgr.current_elo()));
        T_CHECK(std::isfinite(mgr.current_elo("1v1")));
        T_CHECK(mgr.current_ratings().data.count("1v1") == 1U);
        T_CHECK(mgr.current_ratings().data.count("pool") == 1U);
        for (const auto& e : mgr.pool_entries()) {
            T_CHECK(std::isfinite(e.elo));
        }
        T_CHECK(current_models.get("policy")->is_training());
        T_CHECK(mgr.last_skill_result().ran);
        T_CHECK(mgr.last_skill_result().pool_ran);
    }

    // Skill disabled: pool present but matches do not run.
    {
        PolicyVersionConfig off =
            make_pool_cfg(pool_dir / "pool.json", 1.0f, PoolSampling::Uniform);
        T_CHECK(!off.skill.enabled);
        PolicyVersionManager mgr_off(off, base, dev);
        T_CHECK(mgr_off.load_opponent_pool(template_models, "1v1") == 2U);
        ModelSet models_off = build_models(dev, topo, 55, true);
        const SkillMatchResult r = mgr_off.run_skill_matches(models_off);
        T_CHECK(!r.ran);
        T_CHECK(!r.pool_ran);
        T_CHECK(r.pool_win_rate == -1.0f);
        T_CHECK(r.pool_opponent_id.empty());
        T_CHECK(std::fabs(r.pool_elo - 1000.0f) < 1e-4f);
        T_CHECK(std::fabs(mgr_off.last_pool_win_rate() + 1.0f) < 1e-6f);
        T_CHECK(std::fabs(mgr_off.pool_elo() - 1000.0f) < 1e-4f);
        T_CHECK(mgr_off.current_ratings().data.empty());
    }
}

// =============================================================================
// 5. POOL_STATE.json persistence + SKILL_RATINGS JSON
// =============================================================================
void test_pool_persistence_and_ratings(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_persist");
    Topology topo;
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/13579ULL, 2);
    ModelSet template_models = build_models(dev, topo, 11, true);
    ModelSet e1 = build_models(dev, topo, 201, false);
    ModelSet e2 = build_models(dev, topo, 202, false);
    e1.save(tmp.path() / "e1", false);
    e2.save(tmp.path() / "e2", false);
    ManifestEntry me1 = make_entry("e1", "e1");
    me1.has_elo = true;
    me1.elo = 1000.0;
    ManifestEntry me2 = make_entry("e2", "e2");
    me2.has_elo = true;
    me2.elo = 1100.5;
    write_manifest(tmp.path() / "pool.json", "1v1", {me1, me2});

    PolicyVersionConfig cfg =
        make_pool_cfg(tmp.path() / "pool.json", 1.0f, PoolSampling::Uniform);
    PolicyVersionManager mgr(cfg, base, dev);
    T_CHECK(mgr.load_opponent_pool(template_models, "1v1") == 2U);
    T_CHECK(mgr.ratings_to_json() == "{}");

    // save_pool_state writes the frozen schema and current ELOs.
    const auto save1 = tmp.path() / "state_save1";
    mgr.save_pool_state(save1);
    T_CHECK(std::filesystem::exists(save1 / "POOL_STATE.json"));
    {
        const auto root = json::JsonValue::parse(read_text(save1 / "POOL_STATE.json"));
        T_CHECK(root.is_object());
        const auto* ver = root.find("version");
        T_CHECK(ver != nullptr && ver->is_number() && ver->as_int64() == 1);
        const auto* ents = root.find("entries");
        T_CHECK(ents != nullptr && ents->is_object());
        if (ents != nullptr && ents->is_object()) {
            const auto& obj = ents->as_object();
            T_CHECK(obj.size() == 2U);
            for (const auto& [id, val] : obj) {
                T_CHECK(id == "e1" || id == "e2");
                T_CHECK(val.is_object());
                const auto* elo = val.find("elo");
                T_CHECK(elo != nullptr && elo->is_number());
                if (elo != nullptr && elo->is_number()) {
                    const double expected = (id == "e1") ? 1000.0 : 1100.5;
                    T_CHECK_MSG(
                        std::fabs(elo->as_number() - expected) < 1e-3,
                        "saved POOL_STATE elo mismatch for " << id << ": "
                            << elo->as_number() << " expected " << expected);
                }
            }
        }
    }

    // Load custom POOL_STATE.json: matching id updated, unknown id ignored.
    const auto custom_dir = tmp.path() / "state_custom";
    write_text(
        custom_dir / "POOL_STATE.json",
        "{\n  \"version\": 1,\n  \"entries\": {\n"
        "    \"e1\": {\"elo\": 1234.5},\n"
        "    \"unknown_id\": {\"elo\": 777.0}\n  }\n}\n");
    T_CHECK(mgr.load_pool_state(custom_dir));
    T_CHECK(mgr.pool_size() == 2U);
    T_CHECK(std::fabs(pool_entry_elo_or_nan(mgr, "e1") - 1234.5f) < 1e-3f);
    T_CHECK(std::fabs(pool_entry_elo_or_nan(mgr, "e2") - 1100.5f) < 1e-3f);
    T_CHECK(find_pool_entry(mgr, "unknown_id") == nullptr);

    // Round-trip save/load into a fresh manager.
    const auto save2 = tmp.path() / "state_save2";
    mgr.save_pool_state(save2);
    {
        const auto root = json::JsonValue::parse(read_text(save2 / "POOL_STATE.json"));
        const auto* ents = root.find("entries");
        T_CHECK(ents != nullptr && ents->is_object());
        if (ents != nullptr && ents->is_object()) {
            const auto* e1v = ents->find("e1");
            T_CHECK(e1v != nullptr && e1v->is_object());
            if (e1v != nullptr && e1v->is_object()) {
                const auto* elo = e1v->find("elo");
                T_CHECK(elo != nullptr && elo->is_number());
                if (elo != nullptr && elo->is_number()) {
                    T_CHECK(std::fabs(elo->as_number() - 1234.5) < 1e-3);
                }
            }
        }
    }
    PolicyVersionManager mgr_reload(cfg, base, dev);
    T_CHECK(mgr_reload.load_opponent_pool(template_models, "1v1") == 2U);
    T_CHECK(mgr_reload.load_pool_state(save2));
    T_CHECK(std::fabs(pool_entry_elo_or_nan(mgr_reload, "e1") - 1234.5f) < 1e-3f);
    T_CHECK(std::fabs(pool_entry_elo_or_nan(mgr_reload, "e2") - 1100.5f) < 1e-3f);

    // Missing / empty folder returns false and leaves entries untouched.
    T_CHECK(!mgr_reload.load_pool_state(tmp.path() / "no_such_state_dir"));
    T_CHECK(!mgr_reload.load_pool_state(std::filesystem::path{}));
    T_CHECK(std::fabs(pool_entry_elo_or_nan(mgr_reload, "e1") - 1234.5f) < 1e-3f);

    // Empty folder on save rejects.
    {
        bool threw = false;
        try {
            mgr.save_pool_state(std::filesystem::path{});
        } catch (const std::exception&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "save_pool_state accepted empty folder");
    }

    // Error cases for POOL_STATE.json.
    int case_idx = 0;
    auto expect_state_throws = [&](const std::string& content,
                                   const std::string& substr,
                                   const std::string& label) {
        const auto dir = tmp.path() / ("state_bad_" + std::to_string(++case_idx));
        write_text(dir / "POOL_STATE.json", content);
        bool threw = false;
        std::string msg;
        try {
            (void)mgr.load_pool_state(dir);
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        T_CHECK_MSG(threw, label << ": did not throw");
        if (threw && !substr.empty()) {
            T_CHECK_MSG(msg.find(substr) != std::string::npos,
                label << ": missing '" << substr << "' in: " << msg);
        }
    };
    expect_state_throws("{not json", "failed to parse", "invalid state JSON");
    expect_state_throws("[]", "root must be an object", "state root array");
    expect_state_throws("{\"entries\":{}}", "version", "state missing version");
    expect_state_throws("{\"version\":2,\"entries\":{}}", "unsupported version",
        "state unsupported version");
    expect_state_throws("{\"version\":1.5,\"entries\":{}}", "version",
        "state fractional version");
    expect_state_throws("{\"version\":1}", "entries", "state missing entries");
    expect_state_throws("{\"version\":1,\"entries\":[]}", "entries",
        "state entries array");
    expect_state_throws("{\"version\":1,\"entries\":{\"e1\":5}}", "must be an object",
        "state entry non-object");
    expect_state_throws("{\"version\":1,\"entries\":{\"e1\":{}}}",
        "missing numeric 'elo'", "state entry missing elo");
    expect_state_throws("{\"version\":1,\"entries\":{\"e1\":{\"elo\":\"x\"}}}",
        "missing numeric 'elo'", "state entry string elo");
    expect_state_throws("{\"version\":1,\"entries\":{\"e1\":{\"elo\":1e999}}}",
        "failed to parse", "state non-finite elo exponent");
    expect_state_throws("{\"version\":1,\"entries\":{\"e1\":{\"elo\":NaN}}}",
        "failed to parse", "state NaN elo literal");
    expect_state_throws("{\"version\":1,\"entries\":{\"e1\":{\"elo\":1e39}}}",
        "overflows float", "state float overflow elo");

    // Failed load must not partially apply valid entries.
    {
        const float e1_before = pool_entry_elo_or_nan(mgr, "e1");
        const auto dir = tmp.path() / "state_partial";
        write_text(
            dir / "POOL_STATE.json",
            "{\"version\":1,\"entries\":{\"e1\":{\"elo\":555.0},"
            "\"e2\":{\"elo\":\"bad\"}}}");
        bool threw = false;
        try {
            (void)mgr.load_pool_state(dir);
        } catch (const std::exception&) {
            threw = true;
        }
        T_CHECK(threw);
        T_CHECK_MSG(
            std::fabs(pool_entry_elo_or_nan(mgr, "e1") - e1_before) < 1e-6f,
            "failed state load partially updated entry elo");
    }

    // SKILL_RATINGS / SkillRating JSON round-trip.
    {
        SkillRating sr;
        sr.get_rating("1v1", 1000.0f) = 1111.5f;
        sr.get_rating("pool", 1000.0f) = 999.25f;
        const std::string j = sr.to_json();
        SkillRating sr2;
        sr2.from_json(j);
        T_CHECK(std::fabs(sr2.get_rating_or("1v1", 0.0f) - 1111.5f) < 1e-4f);
        T_CHECK(std::fabs(sr2.get_rating_or("pool", 0.0f) - 999.25f) < 1e-4f);
        T_CHECK(std::fabs(sr2.get_rating_or("2v2", 777.0f) - 777.0f) < 1e-4f);
    }
    {
        mgr.ratings_from_json("{\"1v1\": 1234.5, \"pool\": 888.25}");
        T_CHECK(std::fabs(mgr.current_elo() - 1234.5f) < 1e-3f);
        T_CHECK(std::fabs(mgr.current_elo("1v1") - 1234.5f) < 1e-3f);
        T_CHECK(std::fabs(mgr.pool_elo() - 888.25f) < 1e-3f);
        T_CHECK(std::fabs(mgr.last_skill_result().elo_rating - 1234.5f) < 1e-3f);
        const std::string j = mgr.ratings_to_json();
        SkillRating parsed;
        parsed.from_json(j);
        T_CHECK(std::fabs(parsed.get_rating_or("1v1", 0.0f) - 1234.5f) < 1e-3f);
        T_CHECK(std::fabs(parsed.get_rating_or("pool", 0.0f) - 888.25f) < 1e-3f);

        PolicyVersionManager mgr_r(cfg, base, dev);
        mgr_r.ratings_from_json(j);
        T_CHECK(std::fabs(mgr_r.current_elo() - 1234.5f) < 1e-3f);
        T_CHECK(std::fabs(mgr_r.pool_elo() - 888.25f) < 1e-3f);

        bool threw = false;
        try {
            mgr_r.ratings_from_json("{bad");
        } catch (const std::exception&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "ratings_from_json accepted malformed JSON");
        threw = false;
        try {
            mgr_r.ratings_from_json("{\"1v1\": NaN}");
        } catch (const std::exception&) {
            threw = true;
        }
        T_CHECK_MSG(threw, "ratings_from_json accepted NaN rating");
    }
}

// =============================================================================
// 6. CUDA Graph + in-place pool weight switch parity
// =============================================================================
void verify_pool_cuda_graph_parity(
    const torch::Device& dev,
    const GpuEnvSetConfig& base,
    const ModelSet& template_models,
    PolicyVersionConfig cfg,
    int64_t obs_dim,
    int64_t num_actions,
    const std::string& expected_latest_id,
    const std::string& label)
{
    constexpr int64_t kBatch = 8;
    PolicyVersionManager mgr(cfg, base, dev);
    T_CHECK_MSG(mgr.load_opponent_pool(template_models, "1v1") >= 2U,
        label << ": pool size < 2");
    T_CHECK_MSG(mgr.pool_size() >= 2U, label << ": pool size < 2");
    if (mgr.pool_size() < 2U) {
        return;
    }
    T_CHECK_MSG(mgr.pool_fraction() == 1.0f, label << ": fraction != 1");
    T_CHECK_MSG(mgr.pool_sampling() == PoolSampling::Latest, label << ": sampling != Latest");

    auto dst = PolicyVersionManager::clone_policy_models(template_models, dev);
    T_CHECK(dst->get("policy") != nullptr);
    const auto ptrs_before = param_data_ptrs(*dst);

    T_CHECK_MSG(mgr.select_opponent_and_copy(*dst, /*seed=*/7), label << ": select failed");
    T_CHECK_MSG(mgr.last_selected_opponent_id() == expected_latest_id,
        label << ": selected id=" << mgr.last_selected_opponent_id()
              << " expected=" << expected_latest_id);
    T_CHECK_MSG(param_data_ptrs(*dst) == ptrs_before,
        label << ": select reallocated dst parameter storage");
    const PoolEntry* first_entry = find_pool_entry(mgr, mgr.last_selected_opponent_id());
    T_CHECK(first_entry != nullptr && first_entry->models != nullptr);
    if (first_entry == nullptr || first_entry->models == nullptr) {
        return;
    }
    T_CHECK_MSG(modelset_policy_match(*dst, *first_entry->models),
        label << ": dst weights differ from first entry");

    const PoolEntry* second_entry = nullptr;
    for (const auto& e : mgr.pool_entries()) {
        if (e.id != first_entry->id) {
            second_entry = &e;
            break;
        }
    }
    T_CHECK(second_entry != nullptr && second_entry->models != nullptr);
    if (second_entry == nullptr || second_entry->models == nullptr) {
        return;
    }
    T_CHECK_MSG(!modelset_policy_match(*first_entry->models, *second_entry->models),
        label << ": two pool entries have identical weights");

    // Fixed obs/masks (built on default stream; synchronized before graph stream).
    torch::manual_seed(2026);
    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    torch::Tensor obs = torch::randn({kBatch, obs_dim}, f32_opts).contiguous();
    std::vector<uint8_t> mask_host(static_cast<size_t>(kBatch * num_actions), 1U);
    for (int64_t b = 0; b < kBatch; ++b) {
        for (int64_t a = 0; a < num_actions; ++a) {
            if (((a + b) % 3) == 1) {
                mask_host[static_cast<size_t>(b * num_actions + a)] = 0U;
            }
        }
        mask_host[static_cast<size_t>(b * num_actions + (b % num_actions))] = 1U;
    }
    torch::Tensor masks = torch::from_blob(
        mask_host.data(),
        {kBatch, num_actions},
        torch::TensorOptions().dtype(torch::kUInt8)).to(dev).contiguous();
    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());

    const c10::cuda::CUDAStream stream = c10::cuda::getStreamFromPool(false, dev.index());
    c10::cuda::CUDAStreamGuard stream_guard(stream);

    auto infer_det = [&](ModelSet& m) -> std::pair<torch::Tensor, torch::Tensor> {
        return PolicyVersionManager::infer_policy_actions(
            m, obs, masks, /*deterministic=*/true, /*temperature=*/1.0f);
    };
    auto to_cpu_f32 = [](const torch::Tensor& t) {
        return t.detach().to(torch::kCPU).to(torch::kFloat32).contiguous();
    };
    auto check_actions_valid = [&](const torch::Tensor& actions, const std::string& tag) {
        const torch::Tensor a_cpu =
            actions.detach().to(torch::kCPU).to(torch::kInt64).contiguous();
        const int64_t* a = a_cpu.data_ptr<int64_t>();
        const int64_t n = a_cpu.numel();
        T_CHECK_MSG(n == kBatch, tag << ": action count=" << n);
        for (int64_t b = 0; b < n && b < kBatch; ++b) {
            const int64_t act = a[b];
            T_CHECK_MSG(act >= 0 && act < num_actions, tag << ": action out of range " << act);
            if (act >= 0 && act < num_actions) {
                T_CHECK_MSG(
                    mask_host[static_cast<size_t>(b * num_actions + act)] != 0U,
                    tag << ": selected masked action row=" << b << " action=" << act);
            }
        }
    };

    // Warmup kernels/cuBLAS on the capture stream.
    for (int w = 0; w < 2; ++w) {
        auto warm = infer_det(*dst);
        (void)warm;
    }
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));

    auto eager_first = infer_det(*dst);
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    T_CHECK_MSG(eager_first.first.sizes() == (torch::IntArrayRef{kBatch}),
        label << ": eager action shape");
    T_CHECK_MSG(eager_first.second.sizes() == (torch::IntArrayRef{kBatch}),
        label << ": eager log_prob shape");
    T_CHECK(torch::isfinite(eager_first.second).all().item<bool>());
    const torch::Tensor eager_first_actions = to_cpu_f32(eager_first.first).clone();
    const torch::Tensor eager_first_log_probs = to_cpu_f32(eager_first.second).clone();
    check_actions_valid(eager_first_actions, label + " eager1");

    // Capture infer_policy_actions on the frozen model.
    auto graph = std::make_unique<at::cuda::CUDAGraph>();
    torch::Tensor graph_actions;
    torch::Tensor graph_log_probs;
    graph->capture_begin(
        at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
    try {
        auto out = infer_det(*dst);
        graph_actions = out.first;
        graph_log_probs = out.second;
        graph->capture_end();
    } catch (...) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream.stream(), &status) == cudaSuccess &&
            status != cudaStreamCaptureStatusNone) {
            cudaGraph_t aborted = nullptr;
            if (cudaStreamEndCapture(stream.stream(), &aborted) == cudaSuccess &&
                aborted != nullptr) {
                cudaGraphDestroy(aborted);
            }
        }
        throw;
    }
    T_CHECK(graph_actions.defined());
    T_CHECK(graph_log_probs.defined());

    graph->replay();
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    {
        const torch::Tensor g_actions = to_cpu_f32(graph_actions);
        const torch::Tensor g_lp = to_cpu_f32(graph_log_probs);
        T_CHECK_MSG(max_abs_diff_t(g_actions, eager_first_actions) == 0.0f,
            label << ": graph actions differ from eager (entry 1)");
        const float diff = max_abs_diff_t(g_lp, eager_first_log_probs);
        T_CHECK_MSG(diff <= 1e-5f && std::isfinite(diff),
            label << ": graph log_probs differ from eager (entry 1) diff=" << diff);
        T_CHECK(torch::isfinite(g_lp).all().item<bool>());
        check_actions_valid(g_actions, label + " graph replay1");
    }
    const torch::Tensor graph_lp_after_first = to_cpu_f32(graph_log_probs).clone();

    // Copy a different pool entry in-place; data_ptr addresses must not change.
    PolicyVersionManager::copy_policy_weights(*second_entry->models, *dst);
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    T_CHECK_MSG(param_data_ptrs(*dst) == ptrs_before,
        label << ": copy_policy_weights reallocated dst parameter storage");
    T_CHECK_MSG(modelset_policy_match(*dst, *second_entry->models),
        label << ": dst weights differ from second entry");

    auto eager_second = infer_det(*dst);
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    T_CHECK(torch::isfinite(eager_second.second).all().item<bool>());
    const torch::Tensor eager_second_actions = to_cpu_f32(eager_second.first).clone();
    const torch::Tensor eager_second_log_probs = to_cpu_f32(eager_second.second).clone();
    check_actions_valid(eager_second_actions, label + " eager2");
    T_CHECK_MSG(
        max_abs_diff_t(eager_first_log_probs, eager_second_log_probs) > 1e-6f,
        label << ": switching pool entry did not change policy output");

    // Replay graph again: captured primitives must read the updated in-place weights.
    graph->replay();
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    {
        const torch::Tensor g_actions = to_cpu_f32(graph_actions);
        const torch::Tensor g_lp = to_cpu_f32(graph_log_probs);
        T_CHECK_MSG(max_abs_diff_t(g_actions, eager_second_actions) == 0.0f,
            label << ": graph actions differ from eager (entry 2)");
        const float diff = max_abs_diff_t(g_lp, eager_second_log_probs);
        T_CHECK_MSG(diff <= 1e-5f && std::isfinite(diff),
            label << ": graph log_probs differ from eager (entry 2) diff=" << diff);
        T_CHECK_MSG(max_abs_diff_t(g_lp, graph_lp_after_first) > 1e-6f,
            label << ": replayed graph did not observe updated in-place weights");
        T_CHECK(torch::isfinite(g_lp).all().item<bool>());
        check_actions_valid(g_actions, label + " graph replay2");
    }
    T_CHECK_MSG(modelset_policy_match(*dst, *second_entry->models),
        label << ": graph replay modified weights");
    T_CHECK_MSG(param_data_ptrs(*dst) == ptrs_before,
        label << ": graph replay changed dst param addresses");

    graph.reset();
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
}

void test_pool_cuda_graph_in_place_copy(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5c_graph");
    GpuEnvSetConfig base = make_base_env_cfg(/*seed=*/24680ULL, 2);

    // Non-shared policy topology.
    {
        Topology topo;
        ModelSet template_models = build_models(dev, topo, 11, true);
        ModelSet a = build_models(dev, topo, 301, false);
        ModelSet b = build_models(dev, topo, 302, false);
        const auto root = tmp.path() / "plain";
        std::filesystem::create_directories(root);
        a.save(root / "a", false);
        b.save(root / "b", false);
        ManifestEntry ea = make_entry("a", "a");
        ea.has_global_steps = true;
        ea.global_steps = 100;
        ManifestEntry eb = make_entry("b", "b");
        eb.has_global_steps = true;
        eb.global_steps = 200;
        write_manifest(root / "pool.json", "1v1", {ea, eb});
        PolicyVersionConfig cfg =
            make_pool_cfg(root / "pool.json", 1.0f, PoolSampling::Latest);
        verify_pool_cuda_graph_parity(
            dev, base, template_models, cfg, topo.obs_dim, topo.num_actions, "b",
            "plain-policy");
    }

    // Shared-head topology.
    {
        Topology topo;
        topo.shared_layers = {32};
        ModelSet template_models = build_models(dev, topo, 12, true);
        ModelSet a = build_models(dev, topo, 401, false);
        ModelSet b = build_models(dev, topo, 402, false);
        const auto root = tmp.path() / "shared";
        std::filesystem::create_directories(root);
        a.save(root / "a", false);
        b.save(root / "b", false);
        ManifestEntry ea = make_entry("a", "a");
        ea.has_global_steps = true;
        ea.global_steps = 100;
        ManifestEntry eb = make_entry("b", "b");
        eb.has_global_steps = true;
        eb.global_steps = 200;
        write_manifest(root / "pool.json", "1v1", {ea, eb});
        PolicyVersionConfig cfg =
            make_pool_cfg(root / "pool.json", 1.0f, PoolSampling::Latest);
        verify_pool_cuda_graph_parity(
            dev, base, template_models, cfg, 89, 90, "b", "shared-head");
    }

    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace

int main() {
    try {
        if (!torch::cuda::is_available()) {
            std::cerr << "CUDA is required for gigalearn_cuda_phase5c_torch\n";
            return 1;
        }
        const torch::Device dev(torch::kCUDA, 0);

        test_pool_loader_dir_and_npz(dev);
        test_pool_loader_shared_head(dev);
        test_pool_loader_rejections(dev);
        test_pool_selection_empty_pool_legacy(dev);
        test_pool_selection_fraction_zero_no_rng_drift(dev);
        test_pool_selection_fraction_one_and_half(dev);
        test_pool_sampling_modes_and_validation(dev);
        test_pool_skill_matches(dev);
        test_pool_persistence_and_ratings(dev);
        test_pool_cuda_graph_in_place_copy(dev);

        GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::cerr << "UNEXPECTED EXCEPTION: " << e.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << "Phase 5C torch tests FAILED: " << g_failures << " check(s)\n";
        return 1;
    }
    std::cout << "Phase 5C torch tests passed\n";
    return 0;
}
