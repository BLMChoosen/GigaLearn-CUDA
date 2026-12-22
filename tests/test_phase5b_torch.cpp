// Phase 5B W4 tests: .npz policy weight loader (parity + validation),
// --eval-only guard evaluation report, and Stage 2 handoff configs.
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/learner.hpp"
#include "gigalearn_cuda/models.hpp"
#include "gigalearn_cuda/policy_version_manager.hpp"

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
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

std::vector<uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("failed to open " + path.string());
    }
    const std::streamoff size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> out(static_cast<size_t>(size));
    if (size > 0) {
        ifs.read(reinterpret_cast<char*>(out.data()), size);
    }
    return out;
}

void write_bytes(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("failed to open " + path.string());
    }
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    if (!ofs.good()) {
        throw std::runtime_error("failed to write " + path.string());
    }
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// ---------------------------------------------------------------------------
// Minimal stored-ZIP + NPY writer (mirrors tools/imit/contracts.write_policy_npz)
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

std::vector<uint8_t> float_payload(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * sizeof(float));
    if (!vals.empty()) {
        std::memcpy(out.data(), vals.data(), out.size());
    }
    return out;
}

std::vector<uint8_t> make_npy_f32(
    const std::vector<int64_t>& shape,
    const std::vector<float>& vals)
{
    return make_npy_bytes("<f4", shape, float_payload(vals));
}

struct ZipEntrySpec {
    std::string name;
    std::vector<uint8_t> data;
    uint16_t method = 0;
    bool bad_crc = false;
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
        uint32_t crc = crc32_ref(e.data.data(), e.data.size());
        if (e.bad_crc) {
            crc ^= 0xDEADBEEFU;
        }
        const uint32_t local_offset = static_cast<uint32_t>(out.size());
        // Local file header.
        put_u32(out, 0x04034b50U);
        put_u16(out, 20); // version needed
        put_u16(out, 0);  // flags
        put_u16(out, e.method);
        put_u16(out, 0);  // mod time
        put_u16(out, 0);  // mod date
        put_u32(out, crc);
        put_u32(out, size);
        put_u32(out, size);
        put_u16(out, static_cast<uint16_t>(e.name.size()));
        put_u16(out, 0); // extra len
        put_str(out, e.name);
        if (!e.data.empty()) {
            put_bytes(out, e.data.data(), e.data.size());
        }
        central.push_back(CentralRecord{e.name, e.method, crc, size, local_offset});
    }
    const uint32_t cd_offset = static_cast<uint32_t>(out.size());
    for (const auto& c : central) {
        put_u32(out, 0x02014b50U);
        put_u16(out, 20); // version made by
        put_u16(out, 20); // version needed
        put_u16(out, 0);  // flags
        put_u16(out, c.method);
        put_u16(out, 0);
        put_u16(out, 0);
        put_u32(out, c.crc);
        put_u32(out, c.size);
        put_u32(out, c.size);
        put_u16(out, static_cast<uint16_t>(c.name.size()));
        put_u16(out, 0); // extra len
        put_u16(out, 0); // comment len
        put_u16(out, 0); // disk start
        put_u16(out, 0); // internal attrs
        put_u32(out, 0); // external attrs
        put_u32(out, c.local_offset);
        put_str(out, c.name);
    }
    const uint32_t cd_size = static_cast<uint32_t>(out.size()) - cd_offset;
    // End of central directory.
    put_u32(out, 0x06054b50U);
    put_u16(out, 0);
    put_u16(out, 0);
    put_u16(out, static_cast<uint16_t>(central.size()));
    put_u16(out, static_cast<uint16_t>(central.size()));
    put_u32(out, cd_size);
    put_u32(out, cd_offset);
    put_u16(out, 0); // comment len
    return out;
}

// ---------------------------------------------------------------------------
// Policy bundle generation helpers
// ---------------------------------------------------------------------------

struct ArrayData {
    std::string key; // e.g. "policy.0.weight"
    std::vector<int64_t> shape;
    std::vector<float> values;
};

struct PolicyBundleSpec {
    int64_t obs_dim = 12;
    int64_t num_actions = 90;
    std::vector<int64_t> policy_layer_sizes{8, 4};
    std::vector<int64_t> critic_layer_sizes;
    std::vector<int64_t> shared_head_layers;
    std::string activation = "silu";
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

uint64_t fnv1a(std::string_view s) {
    uint64_t h = 1469598103934665603ULL;
    for (char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<ArrayData> make_model_arrays(const Model& model, const std::string& prefix) {
    std::vector<ArrayData> out;
    for (const auto& [name, param] : model.seq_named_parameters()) {
        ArrayData a;
        a.key = prefix + name;
        a.shape.assign(param.sizes().begin(), param.sizes().end());
        size_t n = 1;
        for (int64_t d : a.shape) {
            n *= static_cast<size_t>(d);
        }
        a.values.resize(n);
        uint64_t state = fnv1a(prefix + model.name() + ":" + name);
        const bool is_weight = name.find("weight") != std::string::npos;
        const bool is_bias = name.find("bias") != std::string::npos;
        for (size_t i = 0; i < n; ++i) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const double u = static_cast<double>((state >> 11U) & ((1ULL << 53U) - 1ULL)) /
                static_cast<double>(1ULL << 53U);
            float val = 0.0f;
            if (a.shape.size() == 2) {
                val = static_cast<float>((u * 2.0 - 1.0) * 0.25);
            } else if (is_weight) {
                val = static_cast<float>(0.8 + 0.4 * u);
            } else if (is_bias) {
                val = static_cast<float>((u * 2.0 - 1.0) * 0.1);
            } else {
                val = static_cast<float>((u * 2.0 - 1.0) * 0.25);
            }
            a.values[i] = val;
        }
        out.push_back(std::move(a));
    }
    return out;
}

ModelConfig make_model_cfg(
    std::vector<int64_t> dims,
    int64_t num_inputs,
    int64_t num_outputs,
    ModelActivationType act,
    bool layer_norm,
    bool residual,
    bool add_output_layer = true)
{
    ModelConfig cfg;
    cfg.layer_sizes = std::move(dims);
    cfg.num_inputs = num_inputs;
    cfg.num_outputs = num_outputs;
    cfg.activation_type = act;
    cfg.add_layer_norm = layer_norm;
    cfg.residual = residual;
    cfg.add_output_layer = add_output_layer;
    cfg.init_type = ModelInitType::Default;
    return cfg;
}

std::vector<uint8_t> build_bundle_bytes(
    const std::vector<ArrayData>& arrays,
    const std::string& metadata_json,
    bool with_metadata = true)
{
    std::vector<ZipEntrySpec> entries;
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

std::vector<torch::Tensor> clone_params(const Model* model) {
    std::vector<torch::Tensor> out;
    for (const auto& p : model->parameters(/*recurse=*/true)) {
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
        worst = std::max(worst, max_abs_diff_t(a[i], b[i]));
    }
    return worst;
}

float max_param_vs_array_diff(
    const Model* model,
    const std::vector<ArrayData>& arrays,
    const std::string& prefix)
{
    std::map<std::string, const ArrayData*> by_key;
    for (const auto& a : arrays) {
        by_key[a.key] = &a;
    }
    float worst = 0.0f;
    const auto named = model->seq_named_parameters();
    for (const auto& [name, param] : named) {
        const auto it = by_key.find(prefix + name);
        if (it == by_key.end()) {
            return std::numeric_limits<float>::infinity();
        }
        const auto& vals = it->second->values;
        torch::Tensor cpu = param.detach().to(torch::kCPU).contiguous();
        if (static_cast<size_t>(cpu.numel()) != vals.size()) {
            return std::numeric_limits<float>::infinity();
        }
        const float* p = cpu.data_ptr<float>();
        for (size_t i = 0; i < vals.size(); ++i) {
            worst = std::max(worst, std::fabs(p[i] - vals[i]));
        }
    }
    return worst;
}

bool expect_load_throws(
    const std::filesystem::path& path,
    ModelSet& models,
    int64_t obs_dim,
    int64_t num_actions,
    const std::string& expected_mode,
    const std::string& message_substr,
    const char* label)
{
    std::string msg;
    bool threw = false;
    try {
        (void)load_policy_weights_npz(path, models, obs_dim, num_actions, expected_mode);
    } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
    }
    T_CHECK_MSG(threw, label << ": loader did not throw");
    T_CHECK_MSG(
        msg.find(message_substr) != std::string::npos,
        label << ": error message missing '" << message_substr << "': " << msg);
    return threw;
}

// ---------------------------------------------------------------------------
// Manual reference forward (float64) for parity validation
// ---------------------------------------------------------------------------

using Vec = std::vector<double>;

Vec linear_ref(const Vec& x, const ArrayData& w, const ArrayData& b) {
    const int64_t out_dim = w.shape[0];
    const int64_t in_dim = w.shape[1];
    Vec y(static_cast<size_t>(out_dim), 0.0);
    for (int64_t o = 0; o < out_dim; ++o) {
        double acc = static_cast<double>(b.values[static_cast<size_t>(o)]);
        for (int64_t i = 0; i < in_dim; ++i) {
            acc += static_cast<double>(w.values[static_cast<size_t>(o * in_dim + i)]) *
                x[static_cast<size_t>(i)];
        }
        y[static_cast<size_t>(o)] = acc;
    }
    return y;
}

Vec layer_norm_ref(const Vec& x, const ArrayData& w, const ArrayData& b) {
    const double n = static_cast<double>(x.size());
    double mean = 0.0;
    for (double v : x) {
        mean += v;
    }
    mean /= n;
    double var = 0.0;
    for (double v : x) {
        const double d = v - mean;
        var += d * d;
    }
    var /= n;
    const double inv_std = 1.0 / std::sqrt(var + 1e-5);
    Vec y(x.size(), 0.0);
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = (x[i] - mean) * inv_std * static_cast<double>(w.values[i]) +
            static_cast<double>(b.values[i]);
    }
    return y;
}

Vec gelu_ref(const Vec& x) {
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    Vec y(x.size(), 0.0);
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = 0.5 * x[i] * (1.0 + std::erf(x[i] * kInvSqrt2));
    }
    return y;
}

Vec silu_ref(const Vec& x) {
    Vec y(x.size(), 0.0);
    for (size_t i = 0; i < x.size(); ++i) {
        y[i] = x[i] / (1.0 + std::exp(-x[i]));
    }
    return y;
}

// =============================================================================
// 1. Loader: forward parity (GELU + LayerNorm + residual + variable widths)
//    and non-residual SiLU variable-width model parameter parity
// =============================================================================
void test_loader_forward_parity(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5b_loader");
    constexpr int64_t kObsDim = 12;
    constexpr int64_t kNumActions = 90;

    // --- 1a. dims {8, 8, 4}, gelu, LayerNorm, residual ---
    {
        ModelSet models;
        auto* policy_raw = new Model(
            "policy",
            make_model_cfg(
                {8, 8, 4}, kObsDim, kNumActions,
                ModelActivationType::GELU, /*layer_norm=*/true, /*residual=*/true),
            dev);
        models.add(std::unique_ptr<Model>(policy_raw));
        Model* policy = models.get("policy");
        T_CHECK(policy != nullptr);

        const auto arrays = make_model_arrays(*policy, "policy.");
        PolicyBundleSpec spec;
        spec.obs_dim = kObsDim;
        spec.num_actions = kNumActions;
        spec.policy_layer_sizes = {8, 8, 4};
        spec.critic_layer_sizes = {8, 8, 4};
        spec.activation = "gelu";
        spec.layer_norm = true;
        spec.residual = true;
        spec.shared_head = false;
        spec.mode = "1v1";

        const auto npz_path = tmp.path() / "policy_gelu_residual.npz";
        write_bytes(npz_path, build_bundle_bytes(arrays, make_metadata_json(spec)));

        // Sanity: verify the hardcoded keys used by the manual reference exist.
        std::map<std::string, const ArrayData*> by_key;
        for (const auto& a : arrays) {
            by_key[a.key] = &a;
        }
        for (const char* key : {
                 "policy.0.weight", "policy.0.bias",
                 "policy.1.weight", "policy.1.bias",
                 "policy.3.linear.weight", "policy.3.linear.bias",
                 "policy.3.layer_norm.weight", "policy.3.layer_norm.bias",
                 "policy.4.weight", "policy.4.bias",
                 "policy.5.weight", "policy.5.bias",
                 "policy.7.weight", "policy.7.bias"}) {
            T_CHECK_MSG(
                by_key.find(key) != by_key.end(),
                "expected Sequential parameter key '" << key << "' not present");
        }

        const PolicyWeightsMetadata meta = load_policy_weights_npz(
            npz_path, models, kObsDim, kNumActions, "1v1");
        T_CHECK(meta.format == "gigalearn-cuda-policy-npz");
        T_CHECK(meta.version == 1);
        T_CHECK(meta.obs_dim == kObsDim);
        T_CHECK(meta.num_actions == kNumActions);
        T_CHECK(meta.policy_layer_sizes == (std::vector<int64_t>{8, 8, 4}));
        T_CHECK(meta.activation == "gelu");
        T_CHECK(meta.layer_norm);
        T_CHECK(meta.residual);
        T_CHECK(!meta.shared_head);
        T_CHECK(meta.mode == "1v1");
        T_CHECK(meta.policy_tensor_count > 0);
        T_CHECK(max_param_vs_array_diff(policy, arrays, "policy.") == 0.0f);

        // Manual reference forward.
        const int64_t batch = 4;
        std::vector<float> x_host(static_cast<size_t>(batch * kObsDim));
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t j = 0; j < kObsDim; ++j) {
                x_host[static_cast<size_t>(b * kObsDim + j)] =
                    static_cast<float>(std::sin(0.37 * static_cast<double>(b) +
                                                0.53 * static_cast<double>(j)));
            }
        }
        torch::Tensor x = torch::from_blob(
            x_host.data(), {batch, kObsDim},
            torch::TensorOptions().dtype(torch::kFloat32)).to(dev).clone();
        torch::Tensor y = policy->forward(x).detach().to(torch::kCPU).contiguous();
        T_CHECK(y.sizes() == (torch::IntArrayRef{batch, kNumActions}));
        const float* y_host = y.data_ptr<float>();

        for (int64_t b = 0; b < batch; ++b) {
            Vec h(x_host.begin() + b * kObsDim, x_host.begin() + (b + 1) * kObsDim);
            // Layer 0: Linear(12->8) -> LayerNorm -> GELU
            h = linear_ref(h, *by_key["policy.0.weight"], *by_key["policy.0.bias"]);
            h = layer_norm_ref(h, *by_key["policy.1.weight"], *by_key["policy.1.bias"]);
            h = gelu_ref(h);
            // Layer 1: ResidualBlock(8): h = h + GELU(LN(Linear(h)))
            Vec r = linear_ref(
                h, *by_key["policy.3.linear.weight"], *by_key["policy.3.linear.bias"]);
            r = layer_norm_ref(
                r, *by_key["policy.3.layer_norm.weight"],
                *by_key["policy.3.layer_norm.bias"]);
            r = gelu_ref(r);
            for (size_t i = 0; i < h.size(); ++i) {
                h[i] += r[i];
            }
            // Layer 2: Linear(8->4) -> LayerNorm -> GELU
            h = linear_ref(h, *by_key["policy.4.weight"], *by_key["policy.4.bias"]);
            h = layer_norm_ref(h, *by_key["policy.5.weight"], *by_key["policy.5.bias"]);
            h = gelu_ref(h);
            // Output layer: Linear(4->90)
            const Vec out = linear_ref(h, *by_key["policy.7.weight"], *by_key["policy.7.bias"]);
            for (int64_t o = 0; o < kNumActions; ++o) {
                const float actual = y_host[b * kNumActions + o];
                const float diff = std::fabs(
                    static_cast<float>(out[static_cast<size_t>(o)]) - actual);
                T_CHECK_MSG(
                    std::isfinite(actual) && diff <= 1e-5f,
                    "forward parity mismatch at (" << b << "," << o << "): actual="
                        << actual << " expected=" << out[static_cast<size_t>(o)]
                        << " diff=" << diff);
                if (diff > 1e-5f) {
                    return;
                }
            }
        }
    }

    // --- 1b. Non-residual SiLU variable widths {8, 4}, no LayerNorm ---
    {
        ModelSet models;
        models.add(std::make_unique<Model>(
            "policy",
            make_model_cfg(
                {8, 4}, kObsDim, kNumActions,
                ModelActivationType::SiLU, /*layer_norm=*/false, /*residual=*/false),
            dev));
        Model* policy = models.get("policy");
        const auto arrays = make_model_arrays(*policy, "policy.");

        std::map<std::string, const ArrayData*> by_key;
        for (const auto& a : arrays) {
            by_key[a.key] = &a;
        }
        T_CHECK(by_key.find("policy.0.weight") != by_key.end());
        T_CHECK(by_key.find("policy.2.weight") != by_key.end());
        T_CHECK(by_key.find("policy.4.weight") != by_key.end());

        PolicyBundleSpec spec;
        spec.obs_dim = kObsDim;
        spec.num_actions = kNumActions;
        spec.policy_layer_sizes = {8, 4};
        spec.activation = "silu";
        spec.layer_norm = false;
        spec.residual = false;
        spec.mode = "1v1";

        const auto npz_path = tmp.path() / "policy_silu_mlp.npz";
        write_bytes(npz_path, build_bundle_bytes(arrays, make_metadata_json(spec)));
        const PolicyWeightsMetadata meta =
            load_policy_weights_npz(npz_path, models, kObsDim, kNumActions, "");
        T_CHECK(meta.activation == "silu");
        T_CHECK(!meta.layer_norm);
        T_CHECK(!meta.residual);
        T_CHECK(max_param_vs_array_diff(policy, arrays, "policy.") == 0.0f);

        // Manual SiLU reference forward.
        std::vector<float> x_host(static_cast<size_t>(2 * kObsDim));
        for (size_t i = 0; i < x_host.size(); ++i) {
            x_host[i] = static_cast<float>(std::cos(0.21 * static_cast<double>(i)));
        }
        torch::Tensor x = torch::from_blob(
            x_host.data(), {2, kObsDim},
            torch::TensorOptions().dtype(torch::kFloat32)).to(dev).clone();
        torch::Tensor y = policy->forward(x).detach().to(torch::kCPU).contiguous();
        const float* y_host = y.data_ptr<float>();
        for (int64_t b = 0; b < 2; ++b) {
            Vec h(x_host.begin() + b * kObsDim, x_host.begin() + (b + 1) * kObsDim);
            h = linear_ref(h, *by_key["policy.0.weight"], *by_key["policy.0.bias"]);
            h = silu_ref(h);
            h = linear_ref(h, *by_key["policy.2.weight"], *by_key["policy.2.bias"]);
            h = silu_ref(h);
            const Vec out = linear_ref(h, *by_key["policy.4.weight"], *by_key["policy.4.bias"]);
            for (int64_t o = 0; o < kNumActions; ++o) {
                const float diff = std::fabs(
                    static_cast<float>(out[static_cast<size_t>(o)]) -
                    y_host[b * kNumActions + o]);
                T_CHECK_MSG(diff <= 1e-5f, "silu forward mismatch diff=" << diff);
                if (diff > 1e-5f) {
                    return;
                }
            }
        }
    }
}

// =============================================================================
// 2. Loader: shared_head bundle (policy + shared_head weights)
// =============================================================================
void test_loader_shared_head(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5b_shared");
    constexpr int64_t kObsDim = 12;
    constexpr int64_t kNumActions = 90;

    ModelSet models;
    models.add(std::make_unique<Model>(
        "shared_head",
        make_model_cfg(
            {8, 8}, kObsDim, 0,
            ModelActivationType::SiLU, /*layer_norm=*/true, /*residual=*/true,
            /*add_output_layer=*/false),
        dev));
    models.add(std::make_unique<Model>(
        "policy",
        make_model_cfg(
            {8, 4}, 8, kNumActions,
            ModelActivationType::SiLU, /*layer_norm=*/true, /*residual=*/true),
        dev));
    Model* shared = models.get("shared_head");
    Model* policy = models.get("policy");

    auto arrays = make_model_arrays(*shared, "shared_head.");
    const auto policy_arrays = make_model_arrays(*policy, "policy.");
    arrays.insert(arrays.end(), policy_arrays.begin(), policy_arrays.end());

    PolicyBundleSpec spec;
    spec.obs_dim = kObsDim;
    spec.num_actions = kNumActions;
    spec.policy_layer_sizes = {8, 4};
    spec.shared_head_layers = {8, 8};
    spec.activation = "silu";
    spec.layer_norm = true;
    spec.residual = true;
    spec.shared_head = true;
    spec.mode = "1v1";

    const auto npz_path = tmp.path() / "policy_shared.npz";
    write_bytes(npz_path, build_bundle_bytes(arrays, make_metadata_json(spec)));

    const PolicyWeightsMetadata meta =
        load_policy_weights_npz(npz_path, models, kObsDim, kNumActions, "1v1");
    T_CHECK(meta.shared_head);
    T_CHECK(meta.shared_head_layers == (std::vector<int64_t>{8, 8}));
    T_CHECK(meta.policy_tensor_count > 0);
    T_CHECK(meta.shared_head_tensor_count > 0);
    T_CHECK(max_param_vs_array_diff(shared, arrays, "shared_head.") == 0.0f);
    T_CHECK(max_param_vs_array_diff(policy, arrays, "policy.") == 0.0f);

    const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    const torch::Tensor obs = torch::randn({4, kObsDim}, opts);
    const torch::Tensor features = shared->forward(obs);
    T_CHECK(features.sizes() == (torch::IntArrayRef{4, 8}));
    const torch::Tensor logits = policy->forward(features);
    T_CHECK(logits.sizes() == (torch::IntArrayRef{4, kNumActions}));
    T_CHECK(torch::isfinite(logits).all().item<bool>());

    // Metadata says shared_head=true, but ModelSet has no shared_head.
    {
        ModelSet no_shared;
        no_shared.add(std::make_unique<Model>(
            "policy",
            make_model_cfg(
                {8, 4}, kObsDim, kNumActions,
                ModelActivationType::SiLU, true, true),
            dev));
        expect_load_throws(
            npz_path, no_shared, kObsDim, kNumActions, "1v1",
            "shared_head", "shared_head=true without model");
    }

    // ModelSet has shared_head, but bundle metadata/keys omit it.
    {
        ModelSet with_shared;
        with_shared.add(std::make_unique<Model>(
            "shared_head",
            make_model_cfg(
                {8, 8}, kObsDim, 0,
                ModelActivationType::SiLU, true, true, false),
            dev));
        with_shared.add(std::make_unique<Model>(
            "policy",
            make_model_cfg(
                {8, 4}, 8, kNumActions,
                ModelActivationType::SiLU, true, true),
            dev));
        PolicyBundleSpec no_shared_spec = spec;
        no_shared_spec.shared_head = false;
        no_shared_spec.shared_head_layers.clear();
        const auto no_shared_path = tmp.path() / "policy_no_shared.npz";
        write_bytes(
            no_shared_path,
            build_bundle_bytes(policy_arrays, make_metadata_json(no_shared_spec)));
        expect_load_throws(
            no_shared_path, with_shared, kObsDim, kNumActions, "1v1",
            "shared_head", "shared_head=false with shared_head model");

        // Metadata shared_head=true but npz omits shared_head.* tensors while
        // the active ModelSet has shared_head -> missing parameter error.
        PolicyBundleSpec claimed_shared = spec;
        const auto missing_shared_path = tmp.path() / "policy_missing_shared.npz";
        write_bytes(
            missing_shared_path,
            build_bundle_bytes(policy_arrays, make_metadata_json(claimed_shared)));
        expect_load_throws(
            missing_shared_path, with_shared, kObsDim, kNumActions, "1v1",
            "shared_head", "missing shared_head tensors");
    }
}

// =============================================================================
// 3. Loader: metadata/topology/key/shape/non-finite/ZIP robustness errors
// =============================================================================
void test_loader_errors(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5b_errors");
    constexpr int64_t kObsDim = 12;
    constexpr int64_t kNumActions = 90;

    ModelSet models;
    models.add(std::make_unique<Model>(
        "policy",
        make_model_cfg(
            {8, 4}, kObsDim, kNumActions,
            ModelActivationType::SiLU, /*layer_norm=*/false, /*residual=*/false),
        dev));
    Model* policy = models.get("policy");
    const auto base_arrays = make_model_arrays(*policy, "policy.");

    PolicyBundleSpec base_spec;
    base_spec.obs_dim = kObsDim;
    base_spec.num_actions = kNumActions;
    base_spec.policy_layer_sizes = {8, 4};
    base_spec.activation = "silu";
    base_spec.layer_norm = false;
    base_spec.residual = false;
    base_spec.shared_head = false;
    base_spec.mode = "1v1";

    const auto good_path = tmp.path() / "good.npz";
    write_bytes(good_path, build_bundle_bytes(base_arrays, make_metadata_json(base_spec)));

    // Successful load as baseline.
    {
        ModelSet probe;
        probe.add(std::make_unique<Model>(
            "policy",
            make_model_cfg(
                {8, 4}, kObsDim, kNumActions,
                ModelActivationType::SiLU, false, false),
            dev));
        (void)load_policy_weights_npz(good_path, probe, kObsDim, kNumActions, "1v1");
        T_CHECK(max_param_vs_array_diff(probe.get("policy"), base_arrays, "policy.") == 0.0f);
    }

    const auto before_params = clone_params(policy);

    // Metadata mismatches.
    {
        auto spec = base_spec;
        spec.obs_dim = 13;
        const auto path = tmp.path() / "bad_obs.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "obs_dim", "obs_dim mismatch");
    }
    {
        auto spec = base_spec;
        spec.num_actions = 10;
        const auto path = tmp.path() / "bad_actions.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "num_actions", "num_actions mismatch");
    }
    {
        auto spec = base_spec;
        spec.mode = "2v2";
        const auto path = tmp.path() / "bad_mode.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "mode", "mode mismatch");
    }
    {
        auto spec = base_spec;
        spec.activation = "gelu";
        const auto path = tmp.path() / "bad_act.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "activation", "activation mismatch");
    }
    {
        auto spec = base_spec;
        spec.layer_norm = true;
        const auto path = tmp.path() / "bad_ln.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "layer_norm", "layer_norm mismatch");
    }
    {
        auto spec = base_spec;
        spec.residual = true;
        const auto path = tmp.path() / "bad_res.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "residual", "residual mismatch");
    }
    {
        auto spec = base_spec;
        spec.policy_layer_sizes = {8, 16};
        const auto path = tmp.path() / "bad_layers.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "policy_layer_sizes", "layer sizes mismatch");
    }
    {
        auto spec = base_spec;
        spec.normalize_obs = true;
        const auto path = tmp.path() / "bad_norm.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "normalize_obs", "normalize_obs reject");
    }
    {
        auto spec = base_spec;
        spec.add_output_layer = false;
        const auto path = tmp.path() / "bad_outlayer.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "add_output_layer", "add_output_layer reject");
    }
    {
        auto spec = base_spec;
        spec.format = "other-format";
        const auto path = tmp.path() / "bad_format.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(spec)));
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "format", "format mismatch");
    }
    {
        // layer_norm alias `add_layer_norm` accepted (load into a fresh model so
        // the error-testing model below keeps its pre-load parameter baseline).
        ModelSet alias_models;
        alias_models.add(std::make_unique<Model>(
            "policy",
            make_model_cfg(
                {8, 4}, kObsDim, kNumActions,
                ModelActivationType::SiLU, false, false),
            dev));
        const auto path = tmp.path() / "alias_ln.npz";
        const std::string meta =
            "{\"format\":\"gigalearn-cuda-policy-npz\",\"version\":1,"
            "\"obs_dim\":12,\"num_actions\":90,\"policy_layer_sizes\":[8,4],"
            "\"activation\":\"silu\",\"add_layer_norm\":false,\"residual\":false,"
            "\"shared_head\":false,\"add_output_layer\":true,\"mode\":\"1v1\","
            "\"normalize_obs\":false}";
        write_bytes(path, build_bundle_bytes(base_arrays, meta));
        const PolicyWeightsMetadata meta_out =
            load_policy_weights_npz(path, alias_models, kObsDim, kNumActions, "1v1");
        T_CHECK(!meta_out.layer_norm);
        T_CHECK(max_param_vs_array_diff(
                    alias_models.get("policy"), base_arrays, "policy.") == 0.0f);
    }
    T_CHECK(max_param_diff(before_params, clone_params(policy)) == 0.0f);

    // Parameter key/shape/value errors.
    {
        auto arrays = base_arrays;
        arrays.erase(
            std::remove_if(
                arrays.begin(), arrays.end(),
                [](const ArrayData& a) { return a.key == "policy.0.bias"; }),
            arrays.end());
        const auto path = tmp.path() / "missing_key.npz";
        write_bytes(path, build_bundle_bytes(arrays, make_metadata_json(base_spec)));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "missing parameter tensor", "missing key");
    }
    {
        auto arrays = base_arrays;
        ArrayData extra;
        extra.key = "policy.99.weight";
        extra.shape = {1};
        extra.values = {0.0f};
        arrays.push_back(extra);
        const auto path = tmp.path() / "extra_key.npz";
        write_bytes(path, build_bundle_bytes(arrays, make_metadata_json(base_spec)));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "unexpected extra", "extra key");
    }
    {
        auto arrays = base_arrays;
        for (auto& a : arrays) {
            if (a.key == "policy.0.weight") {
                a.shape = {8, 11};
                a.values.assign(8 * 11, 0.01f);
            }
        }
        const auto path = tmp.path() / "bad_shape.npz";
        write_bytes(path, build_bundle_bytes(arrays, make_metadata_json(base_spec)));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "shape mismatch", "shape mismatch");
        // Failed validation must not have modified model parameters.
        T_CHECK(max_param_diff(before_params, clone_params(policy)) == 0.0f);
    }
    {
        auto arrays = base_arrays;
        for (auto& a : arrays) {
            if (a.key == "policy.0.weight") {
                a.values[3] = std::numeric_limits<float>::quiet_NaN();
            }
        }
        const auto path = tmp.path() / "nan_weight.npz";
        write_bytes(path, build_bundle_bytes(arrays, make_metadata_json(base_spec)));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "non-finite", "non-finite weight");
    }
    {
        // Corrupt metadata JSON.
        const auto path = tmp.path() / "bad_json.npz";
        write_bytes(path, build_bundle_bytes(base_arrays, "{not valid json"));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "metadata JSON", "invalid metadata JSON");
    }
    {
        // Missing metadata entry.
        const auto path = tmp.path() / "no_meta.npz";
        write_bytes(
            path, build_bundle_bytes(base_arrays, "", /*with_metadata=*/false));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "metadata", "missing metadata entry");
    }

    // ZIP / file robustness.
    {
        // Missing file.
        expect_load_throws(
            tmp.path() / "does_not_exist.npz", models, kObsDim, kNumActions, "1v1",
            "does not exist", "missing file");
    }
    {
        // Wrong extension.
        const auto path = tmp.path() / "policy.bin";
        write_bytes(path, build_bundle_bytes(base_arrays, make_metadata_json(base_spec)));
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", ".npz", "wrong extension");
    }
    {
        // Truncated npz.
        auto bytes = build_bundle_bytes(base_arrays, make_metadata_json(base_spec));
        bytes.resize(bytes.size() / 2);
        const auto path = tmp.path() / "truncated.npz";
        write_bytes(path, bytes);
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "", "truncated npz");
    }
    {
        // Compressed entry (method 8) rejected.
        std::vector<ZipEntrySpec> entries;
        ZipEntrySpec e;
        e.name = "policy.0.weight.npy";
        e.method = 8;
        e.data = {0x01, 0x02, 0x03, 0x04};
        entries.push_back(e);
        const auto path = tmp.path() / "compressed.npz";
        write_bytes(path, make_zip(entries));
        expect_load_throws(
            path, models, kObsDim, kNumActions, "1v1", "compressed", "compressed entry");
    }
    {
        // Bad CRC32.
        const auto good_bytes = build_bundle_bytes(base_arrays, make_metadata_json(base_spec));
        // Rebuild with a corrupted CRC on one entry.
        std::vector<ZipEntrySpec> entries;
        for (const auto& a : base_arrays) {
            ZipEntrySpec e;
            e.name = a.key + ".npy";
            e.data = make_npy_f32(a.shape, a.values);
            entries.push_back(std::move(e));
        }
        entries[0].bad_crc = true;
        ZipEntrySpec meta;
        meta.name = "metadata.npy";
        const std::string meta_json = make_metadata_json(base_spec);
        const std::vector<uint8_t> meta_bytes(meta_json.begin(), meta_json.end());
        meta.data = make_npy_bytes(
            "|u1", {static_cast<int64_t>(meta_bytes.size())}, meta_bytes);
        entries.push_back(std::move(meta));
        const auto path = tmp.path() / "bad_crc.npz";
        write_bytes(path, make_zip(entries));
        T_CHECK(!good_bytes.empty());
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "CRC32", "bad CRC");
    }
    {
        // Not a ZIP at all.
        const auto path = tmp.path() / "garbage.npz";
        write_bytes(path, std::vector<uint8_t>(128, 0xAB));
        expect_load_throws(path, models, kObsDim, kNumActions, "1v1", "", "garbage file");
    }
    {
        // No 'policy' model in ModelSet.
        ModelSet empty;
        expect_load_throws(
            good_path, empty, kObsDim, kNumActions, "1v1", "policy", "missing policy model");
    }
    T_CHECK(max_param_diff(before_params, clone_params(policy)) == 0.0f);
}

// =============================================================================
// 4. Stage 2 handoff configs parse and cover all 13 mutators (~60/40 mix)
// =============================================================================
std::filesystem::path find_config_file(const std::string& filename) {
    const std::vector<std::filesystem::path> candidates{
        std::filesystem::path("configs") / filename,
        std::filesystem::path("..") / "configs" / filename,
        std::filesystem::path("..") / ".." / "configs" / filename,
        std::filesystem::path("C:/Users/Choosen/Documents/Estudo-Executor/GigaLearn-CUDA/configs") / filename,
    };
    for (const auto& c : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(c, ec)) {
            return c;
        }
    }
    return {};
}

void check_stage2_config(const std::string& filename, const std::string& expected_mode) {
    const auto path = find_config_file(filename);
    T_CHECK_MSG(!path.empty(), "config file not found: " << filename);
    if (path.empty()) {
        return;
    }
    DynamicConfig cfg;
    bool parsed = false;
    try {
        cfg = load_dynamic_config_file(path);
        parsed = true;
    } catch (const std::exception& e) {
        T_CHECK_MSG(false, filename << " failed to parse: " << e.what());
    }
    if (!parsed) {
        return;
    }
    T_CHECK(cfg.structural.mode.has_value() && *cfg.structural.mode == expected_mode);
    T_CHECK(cfg.structural.num_envs.has_value() && *cfg.structural.num_envs > 0);
    T_CHECK(cfg.structural.rollout_steps.has_value() && *cfg.structural.rollout_steps > 0);
    T_CHECK(cfg.structural.layer_norm.has_value() && *cfg.structural.layer_norm);

    const auto& mw = cfg.mutator_weights;
    const double setups =
        static_cast<double>(mw.aerial) + mw.air_dribble + mw.double_tap +
        mw.wall_air_dribble + mw.backboard_double_tap + mw.hood_flick_musty +
        mw.wall_play;
    const double normal =
        static_cast<double>(mw.kickoff) + mw.fuzzed_kickoff + mw.random +
        mw.shot_striker + mw.save_defense + mw.replay;
    const double total = setups + normal;
    T_CHECK_MSG(std::fabs(total - 1.0) < 1e-6, filename << " mutator sum=" << total);
    T_CHECK_MSG(std::fabs(setups - 0.60) < 1e-6, filename << " setups=" << setups);
    T_CHECK_MSG(std::fabs(normal - 0.40) < 1e-6, filename << " normal=" << normal);
    T_CHECK(mw.aerial > 0.0f && mw.air_dribble > 0.0f && mw.double_tap > 0.0f &&
            mw.wall_play > 0.0f && mw.wall_air_dribble > 0.0f &&
            mw.backboard_double_tap > 0.0f && mw.hood_flick_musty > 0.0f);
    T_CHECK(mw.kickoff > 0.0f && mw.fuzzed_kickoff > 0.0f && mw.random > 0.0f &&
            mw.shot_striker > 0.0f && mw.save_defense > 0.0f && mw.replay > 0.0f);

    const double bucket_sum =
        static_cast<double>(cfg.replay_bucket_weights.ground) +
        cfg.replay_bucket_weights.aerial + cfg.replay_bucket_weights.wall +
        cfg.replay_bucket_weights.save + cfg.replay_bucket_weights.pre_goal;
    T_CHECK_MSG(std::fabs(bucket_sum - 1.0) < 1e-5, filename << " bucket sum=" << bucket_sum);

    T_CHECK_MSG(std::fabs(cfg.reward_weights.goal - 10.0f) < 1e-6f, filename << " goal weight");
    T_CHECK(cfg.reward_weights.zero_sum);
    T_CHECK_MSG(std::fabs(cfg.reward_weights.air_touch - 0.3f) < 1e-6f, filename << " air_touch");
    T_CHECK_MSG(std::fabs(cfg.reward_weights.air_dribble - 0.2f) < 1e-6f, filename << " air_dribble");

    T_CHECK_MSG(std::fabs(cfg.ppo.policy_lr - 1e-5) < 1e-12, filename << " policy_lr=" << cfg.ppo.policy_lr);
    T_CHECK_MSG(std::fabs(cfg.ppo.critic_lr - 3e-4) < 1e-12, filename << " critic_lr=" << cfg.ppo.critic_lr);
    T_CHECK_MSG(std::fabs(cfg.ppo.shared_head_lr - 1e-5) < 1e-12, filename << " shared_head_lr=" << cfg.ppo.shared_head_lr);
    T_CHECK(cfg.ppo.lr > 0.0);
    T_CHECK(cfg.ppo.epochs >= 1);
    T_CHECK(cfg.ppo.minibatch_size >= 64);
    T_CHECK(cfg.ppo.gamma > 0.0f && cfg.ppo.gae_lambda > 0.0f);
    T_CHECK(cfg.ppo.clip_range > 0.0f);
    T_CHECK(cfg.ppo.max_grad_norm > 0.0f);

    // Round-trip through the serializer as well.
    const std::string serialized = serialize_dynamic_config_json(cfg, /*pretty=*/true);
    const DynamicConfig reparsed = parse_dynamic_config_json(serialized);
    T_CHECK(reparsed.structural.mode.has_value());
}

void test_stage2_configs() {
    check_stage2_config("stage2_1v1.json", "1v1");
    check_stage2_config("stage2_2v2.json", "2v2");
}

// =============================================================================
// 5. Learner --eval-only + --init-policy-weights + eval report JSON
// =============================================================================
LearnerConfig make_eval_only_cfg(
    const std::filesystem::path& npz_path,
    const std::filesystem::path& report_path)
{
    LearnerConfig cfg{};
    cfg.mode = "1v1";
    cfg.env_config.num_envs = 2;
    cfg.env_config.cars_per_env = 2;
    cfg.env_config.default_tick_skip = 8;
    cfg.env_config.seed = 4242ULL;
    cfg.shared_seed = 4242ULL;
    cfg.env_config.terminal_config.use_goal_score = true;
    cfg.env_config.terminal_config.use_timeout = true;
    cfg.env_config.terminal_config.timeout_seconds = 300.0f;
    cfg.env_config.reward_config.goal.weight = 10.0f;
    cfg.env_config.reward_config.touch.weight = 1.0f;
    cfg.env_config.reward_config.velocity_ball_to_goal.weight = 0.5f;
    cfg.env_config.reward_config.velocity_player_to_ball.weight = 0.1f;
    cfg.ppo.rollout_steps = 4;
    cfg.ppo.minibatch_size = 64;
    cfg.ppo.epochs = 1;
    cfg.ppo.policy_lr = 1e-5;
    cfg.ppo.critic_lr = 3e-4;
    cfg.ppo.shared_head_lr = 1e-5;
    cfg.ppo.policy.layer_sizes = {16, 16};
    cfg.ppo.policy.activation_type = ModelActivationType::SiLU;
    cfg.ppo.policy.add_layer_norm = true;
    cfg.ppo.policy.residual = true;
    cfg.ppo.critic.layer_sizes = {16, 16};
    cfg.ppo.critic.activation_type = ModelActivationType::SiLU;
    cfg.ppo.critic.add_layer_norm = true;
    cfg.ppo.critic.residual = true;
    cfg.total_steps = 64;
    cfg.guard_eval.enabled = true;
    cfg.guard_eval.interval_updates = 1;
    cfg.guard_eval.episodes = 2;
    cfg.guard_eval.num_envs = 1;
    cfg.guard_eval.step_timeout_seconds = 1.5f;
    cfg.guard_eval.anchor = GuardEvalConfig::Anchor::Initial;
    cfg.eval_only = true;
    cfg.eval_report_path = report_path;
    cfg.init_policy_weights = npz_path;
    return cfg;
}

void test_learner_eval_only(const torch::Device& dev) {
    TempDirGuard tmp("gigalearn_p5b_eval");
    constexpr int64_t kObsDim = 51 + 19 * 2; // 1v1 DefaultObs
    constexpr int64_t kNumActions = 90;

    // Build a BC-style npz matching the trainer policy topology.
    std::vector<ArrayData> arrays;
    {
        Model template_policy(
            "policy",
            make_model_cfg(
                {16, 16}, kObsDim, kNumActions,
                ModelActivationType::SiLU, /*layer_norm=*/true, /*residual=*/true),
            dev);
        arrays = make_model_arrays(template_policy, "policy.");
    }
    PolicyBundleSpec spec;
    spec.obs_dim = kObsDim;
    spec.num_actions = kNumActions;
    spec.policy_layer_sizes = {16, 16};
    spec.critic_layer_sizes = {16, 16};
    spec.activation = "silu";
    spec.layer_norm = true;
    spec.residual = true;
    spec.shared_head = false;
    spec.mode = "1v1";

    const auto npz_path = tmp.path() / "policy_bc.npz";
    write_bytes(npz_path, build_bundle_bytes(arrays, make_metadata_json(spec)));
    const auto report_path = tmp.path() / "eval_report.json";

    // Invalid combinations rejected before doing work.
    {
        LearnerConfig cfg = make_eval_only_cfg(npz_path, report_path);
        cfg.guard_eval.enabled = false;
        bool threw = false;
        std::string msg;
        try {
            Learner learner(cfg);
        } catch (const std::invalid_argument& e) {
            threw = true;
            msg = e.what();
        }
        T_CHECK_MSG(threw, "eval_only without guard_eval accepted");
        T_CHECK_MSG(
            msg.find("--eval-only requires --guard-eval") != std::string::npos,
            "unexpected eval-only/guard error: " << msg);
    }
    {
        LearnerConfig cfg = make_eval_only_cfg(npz_path, report_path);
        cfg.eval_only = false;
        cfg.resume_path = tmp.path() / "some_ckpt";
        bool threw = false;
        std::string msg;
        try {
            Learner learner(cfg);
        } catch (const std::invalid_argument& e) {
            threw = true;
            msg = e.what();
        }
        T_CHECK_MSG(threw, "init_policy_weights + resume accepted");
        T_CHECK_MSG(
            msg.find("mutually exclusive") != std::string::npos,
            "unexpected mutual-exclusion error: " << msg);
    }

    LearnerConfig cfg = make_eval_only_cfg(npz_path, report_path);
    Learner learner(cfg);
    T_CHECK(learner.policy_version_manager() != nullptr);
    T_CHECK(learner.policy_version_manager()->has_guard_anchor());
    Model* policy = learner.ppo().models().get("policy");
    T_CHECK(policy != nullptr);
    T_CHECK_MSG(
        max_param_vs_array_diff(policy, arrays, "policy.") == 0.0f,
        "Learner did not load init_policy_weights into policy");

    // Anchor initialized in the constructor from the loaded weights.
    const Model* anchor = learner.policy_version_manager()->guard_anchor_models()->get("policy");
    T_CHECK(anchor != nullptr);
    T_CHECK_MSG(
        max_param_diff(clone_params(policy), clone_params(anchor)) == 0.0f,
        "guard anchor differs from loaded init_policy_weights");

    const auto policy_before = clone_params(policy);
    const TrainSummary summary = learner.run();
    T_CHECK_MSG(summary.updates == 0, "eval-only ran PPO updates=" << summary.updates);
    T_CHECK(summary.global_steps == 0);
    T_CHECK(summary.guard_eval_ran);
    T_CHECK(summary.has_guard);
    T_CHECK(summary.guard_episodes == 2U);
    T_CHECK(std::isfinite(summary.guard_winrate));
    T_CHECK(summary.guard_winrate >= 0.0f && summary.guard_winrate <= 1.0f);
    T_CHECK(std::isfinite(summary.guard_freestyle_score) && summary.guard_freestyle_score >= 0.0);
    T_CHECK(summary.nan_count == 0);
    T_CHECK(std::isfinite(summary.vram_allocated_mb) && summary.vram_allocated_mb >= 0.0);
    T_CHECK(std::isfinite(summary.vram_driver_used_mb) && summary.vram_driver_used_mb >= 0.0);
    T_CHECK_MSG(
        max_param_diff(policy_before, clone_params(policy)) == 0.0f,
        "eval-only modified policy weights");

    // Report JSON written and valid.
    T_CHECK_MSG(std::filesystem::exists(report_path), "eval report missing");
    json::JsonValue root;
    bool parsed = false;
    try {
        root = json::JsonValue::parse(read_text(report_path));
        parsed = true;
    } catch (const std::exception& e) {
        T_CHECK_MSG(false, "eval report JSON parse failed: " << e.what());
    }
    if (!parsed) {
        return;
    }
    T_CHECK(root.is_object());
    auto require_num = [&](const char* key) -> double {
        const auto* v = root.find(key);
        if (v == nullptr || !v->is_number()) {
            T_CHECK_MSG(false, "eval report missing numeric field '" << key << "'");
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double d = v->as_number();
        T_CHECK_MSG(std::isfinite(d), "eval report field '" << key << "' non-finite");
        return d;
    };
    auto require_int = [&](const char* key) -> int64_t {
        const auto* v = root.find(key);
        if (v == nullptr || !v->is_number()) {
            T_CHECK_MSG(false, "eval report missing integer field '" << key << "'");
            return 0;
        }
        return v->as_int64();
    };
    auto require_bool = [&](const char* key) -> bool {
        const auto* v = root.find(key);
        if (v == nullptr || !v->is_bool()) {
            T_CHECK_MSG(false, "eval report missing bool field '" << key << "'");
            return false;
        }
        return v->as_bool();
    };

    const auto* mode_v = root.find("mode");
    T_CHECK(mode_v != nullptr && mode_v->is_string() && mode_v->as_string() == "1v1");
    T_CHECK(require_int("obs_dim") == kObsDim);
    T_CHECK(require_int("num_actions") == kNumActions);
    T_CHECK(require_int("eval_episodes") == 2);
    T_CHECK(require_bool("guard_evaluated"));
    T_CHECK(require_bool("nan_free"));
    T_CHECK(require_int("nan_count") == 0);

    for (const char* key : {
             "guard_winrate", "guard_freestyle_score",
             "guard_air_dribble_per_min", "guard_flip_reset_per_min",
             "guard_double_tap_per_min", "guard_musty_per_min",
             "guard_mechanical_goal_pct", "air_time_pct",
             "spin_without_touch_pct", "touches_per_min", "aerial_touch_pct",
             "vram_allocated_mb",
             "vram_driver_used_mb"}) {
        (void)require_num(key);
    }
    for (const char* key : {
             "mechanical_goals", "total_goals", "total_agent_steps",
             "air_dribble_events", "flip_reset_events", "double_tap_events",
             "double_tap_goals", "musty_flick_events", "air_steps",
             "spin_without_touch_steps", "steps_executed"}) {
        const int64_t v = require_int(key);
        T_CHECK_MSG(v >= 0, "negative counter " << key << "=" << v);
    }
    T_CHECK(require_int("steps_executed") > 0);
    T_CHECK(require_int("total_agent_steps") > 0);
    T_CHECK(require_int("total_goals") >= require_int("mechanical_goals"));
    T_CHECK(std::fabs(require_num("guard_winrate") - static_cast<double>(summary.guard_winrate)) < 1e-9);
    T_CHECK(std::fabs(require_num("guard_freestyle_score") - summary.guard_freestyle_score) < 1e-9);
    const double air_time_pct = require_num("air_time_pct");
    const double spin_pct = require_num("spin_without_touch_pct");
    T_CHECK(air_time_pct >= 0.0 && air_time_pct <= 100.0);
    T_CHECK(spin_pct >= 0.0 && spin_pct <= 100.0);
    T_CHECK(require_int("touches") >= 0);
    T_CHECK(require_int("aerial_touches") >= 0);
    T_CHECK(require_int("aerial_touches") <= require_int("touches"));
    T_CHECK(require_num("touches_per_min") >= 0.0);
    const double aerial_touch_pct = require_num("aerial_touch_pct");
    T_CHECK(aerial_touch_pct >= 0.0 && aerial_touch_pct <= 100.0);
    const double winrate = require_num("guard_winrate");
    T_CHECK(winrate >= 0.0 && winrate <= 1.0);

    const auto* pol_layers = root.find("policy_layers");
    T_CHECK(pol_layers != nullptr && pol_layers->is_array());
    if (pol_layers != nullptr && pol_layers->is_array()) {
        const auto& arr = pol_layers->as_array();
        T_CHECK(arr.size() == 2);
        if (arr.size() == 2) {
            T_CHECK(arr[0].as_int64() == 16 && arr[1].as_int64() == 16);
        }
    }
    const auto* critic_layers = root.find("critic_layers");
    T_CHECK(critic_layers != nullptr && critic_layers->is_array());
    const auto* shared_layers = root.find("shared_head_layers");
    T_CHECK(shared_layers != nullptr && shared_layers->is_array() &&
            shared_layers->as_array().empty());
    const auto* act_v = root.find("activation");
    T_CHECK(act_v != nullptr && act_v->is_string() && act_v->as_string() == "silu");
    T_CHECK(require_bool("layer_norm"));
    T_CHECK(require_bool("residual"));
    T_CHECK(!require_bool("shared_head"));
    T_CHECK(!require_bool("normalize_obs"));

    GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
}

} // namespace

int main() {
    try {
        if (!torch::cuda::is_available()) {
            std::cerr << "CUDA is required for gigalearn_cuda_phase5b_torch\n";
            return 1;
        }
        const torch::Device dev(torch::kCUDA, 0);

        test_loader_forward_parity(dev);
        test_loader_shared_head(dev);
        test_loader_errors(dev);
        test_stage2_configs();
        test_learner_eval_only(dev);
        GIGALEARN_CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::cerr << "UNEXPECTED EXCEPTION: " << e.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << "Phase 5B torch tests FAILED: " << g_failures << " check(s)\n";
        return 1;
    }
    std::cout << "Phase 5B torch tests passed\n";
    return 0;
}
