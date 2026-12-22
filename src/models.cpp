#include "gigalearn_cuda/models.hpp"
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/config.hpp"

#include <ATen/autocast_mode.h>
#include <ATen/ops/_amp_foreach_non_finite_check_and_unscale.h>
#include <ATen/ops/_amp_update_scale.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/nn/init.h>
#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/linear.h>
#include <torch/nn/modules/normalization.h>
#include <torch/optim/adam.h>
#include <torch/optim/adamw.h>
#include <torch/serialize.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace gigalearn_cuda {
namespace {

void add_activation_module(torch::nn::Sequential& seq, ModelActivationType type) {
    switch (type) {
    case ModelActivationType::ReLU:
        seq->push_back(torch::nn::ReLU());
        return;
    case ModelActivationType::LeakyReLU:
        seq->push_back(torch::nn::LeakyReLU());
        return;
    case ModelActivationType::Sigmoid:
        seq->push_back(torch::nn::Sigmoid());
        return;
    case ModelActivationType::Tanh:
        seq->push_back(torch::nn::Tanh());
        return;
    case ModelActivationType::SiLU:
        seq->push_back(torch::nn::SiLU());
        return;
    case ModelActivationType::GELU:
        seq->push_back(torch::nn::GELU());
        return;
    }
    throw std::invalid_argument("Unknown ModelActivationType");
}

class ActivationImpl : public torch::nn::Module {
public:
    explicit ActivationImpl(ModelActivationType type) : type_(type) {}

    torch::Tensor forward(torch::Tensor input) {
        switch (type_) {
        case ModelActivationType::ReLU:
            return torch::relu(input);
        case ModelActivationType::LeakyReLU:
            return torch::leaky_relu(input, 0.01);
        case ModelActivationType::Sigmoid:
            return torch::sigmoid(input);
        case ModelActivationType::Tanh:
            return torch::tanh(input);
        case ModelActivationType::SiLU:
            return torch::silu(input);
        case ModelActivationType::GELU:
            return torch::gelu(input);
        }
        throw std::invalid_argument("Unknown ModelActivationType");
    }

private:
    ModelActivationType type_;
};
TORCH_MODULE(Activation);

// Width-preserving hidden layer with a residual skip connection:
//   y = x + Act(LayerNorm?(Linear(x)))
class ResidualBlockImpl : public torch::nn::Module {
public:
    ResidualBlockImpl(
        int64_t width,
        bool add_layer_norm,
        ModelActivationType activation_type)
    {
        linear = register_module("linear", torch::nn::Linear(width, width));
        if (add_layer_norm) {
            layer_norm = register_module(
                "layer_norm",
                torch::nn::LayerNorm(torch::nn::LayerNormOptions({width})));
        }
        activation = register_module("activation", Activation(activation_type));
    }

    torch::Tensor forward(torch::Tensor input) {
        torch::Tensor out = linear->forward(input);
        if (layer_norm) {
            out = layer_norm->forward(out);
        }
        out = activation->forward(out);
        return input + out;
    }

    torch::nn::Linear linear{nullptr};
    torch::nn::LayerNorm layer_norm{nullptr};
    Activation activation{nullptr};
};
TORCH_MODULE(ResidualBlock);

std::unique_ptr<torch::optim::Optimizer> make_optimizer(
    ModelOptimType type,
    std::vector<torch::Tensor> params,
    double lr,
    double adam_eps)
{
    switch (type) {
    case ModelOptimType::Adam: {
        auto opts = torch::optim::AdamOptions(lr).eps(adam_eps);
        return std::make_unique<torch::optim::Adam>(std::move(params), opts);
    }
    case ModelOptimType::AdamW: {
        auto opts = torch::optim::AdamWOptions(lr).eps(adam_eps);
        return std::make_unique<torch::optim::AdamW>(std::move(params), opts);
    }
    }
    throw std::invalid_argument("Unknown ModelOptimType");
}

void set_optimizer_lr(
    torch::optim::Optimizer& optimizer,
    ModelOptimType type,
    double lr)
{
    if (!std::isfinite(lr) || lr < 0.0) {
        throw std::invalid_argument("Learning rate must be finite and >= 0");
    }
    for (auto& group : optimizer.param_groups()) {
        switch (type) {
        case ModelOptimType::Adam:
            static_cast<torch::optim::AdamOptions&>(group.options()).lr(lr);
            break;
        case ModelOptimType::AdamW:
            static_cast<torch::optim::AdamWOptions&>(group.options()).lr(lr);
            break;
        }
    }
}

std::string to_upper_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::vector<std::vector<int64_t>> collect_seq_param_shapes(const torch::nn::Sequential& seq) {
    std::vector<std::vector<int64_t>> shapes;
    for (const auto& p : seq->parameters(/*recurse=*/true)) {
        shapes.emplace_back(p.sizes().begin(), p.sizes().end());
    }
    return shapes;
}

std::string format_shapes(const std::vector<std::vector<int64_t>>& shapes) {
    std::ostringstream oss;
    oss << "[ ";
    for (const auto& shape : shapes) {
        oss << "(";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) {
                oss << "x";
            }
            oss << shape[i];
        }
        oss << ") ";
    }
    oss << "]";
    return oss.str();
}

// ---------------------------------------------------------------------------
// Phase 5B: uncompressed .npz policy bundle reader (ZIP stored + NPY + JSON)
// ---------------------------------------------------------------------------

const char* activation_type_name(ModelActivationType type) {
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

std::string format_int_vector(const std::vector<int64_t>& vals) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < vals.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << vals[i];
    }
    oss << "]";
    return oss.str();
}

uint16_t load_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U));
}

uint32_t load_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8U) |
           (static_cast<uint32_t>(p[2]) << 16U) |
           (static_cast<uint32_t>(p[3]) << 24U);
}

uint32_t crc32_stored(const uint8_t* data, size_t size) {
    static const std::array<uint32_t, 256> kTable = [] {
        std::array<uint32_t, 256> table{};
        for (uint32_t i = 0; i < 256U; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) != 0U ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
            }
            table[i] = c;
        }
        return table;
    }();
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < size; ++i) {
        crc = kTable[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8U);
    }
    return crc ^ 0xFFFFFFFFU;
}

struct ZipStoredEntry {
    std::string name;
    const uint8_t* data = nullptr;
    size_t size = 0;
};

std::vector<ZipStoredEntry> read_stored_zip(
    const std::vector<uint8_t>& buf,
    const std::string& label)
{
    if (buf.size() < 22) {
        throw std::runtime_error(label + ": not a valid .npz/ZIP archive (file too small)");
    }
    const size_t max_eocd = buf.size() - 22;
    const size_t min_eocd = (buf.size() > 22 + 65535)
        ? (buf.size() - 22 - 65535)
        : 0;
    size_t eocd = SIZE_MAX;
    for (size_t pos = max_eocd + 1; pos > min_eocd;) {
        --pos;
        if (load_u32_le(buf.data() + pos) != 0x06054b50U) {
            continue;
        }
        const uint16_t comment_len = load_u16_le(buf.data() + pos + 20);
        if (pos + 22 + static_cast<size_t>(comment_len) == buf.size()) {
            eocd = pos;
            break;
        }
    }
    if (eocd == SIZE_MAX) {
        throw std::runtime_error(
            label + ": ZIP End-Of-Central-Directory record not found (not an uncompressed .npz)");
    }

    const uint16_t disk_num = load_u16_le(buf.data() + eocd + 4);
    const uint16_t cd_disk = load_u16_le(buf.data() + eocd + 6);
    const uint16_t entries_disk = load_u16_le(buf.data() + eocd + 8);
    const uint16_t entries_total = load_u16_le(buf.data() + eocd + 10);
    const uint32_t cd_size = load_u32_le(buf.data() + eocd + 12);
    const uint32_t cd_offset = load_u32_le(buf.data() + eocd + 16);
    if (disk_num != 0 || cd_disk != 0 || entries_disk != entries_total) {
        throw std::runtime_error(label + ": multi-disk ZIP archives are not supported");
    }
    if (entries_total == 0U) {
        throw std::runtime_error(label + ": empty .npz archive");
    }
    if (entries_total == 0xFFFFU || cd_size == 0xFFFFFFFFU || cd_offset == 0xFFFFFFFFU) {
        throw std::runtime_error(label + ": ZIP64 archives are not supported");
    }
    if (static_cast<uint64_t>(cd_offset) + static_cast<uint64_t>(cd_size) > buf.size()) {
        throw std::runtime_error(label + ": ZIP central directory out of bounds (truncated file?)");
    }

    const size_t cd_end = static_cast<size_t>(cd_offset) + static_cast<size_t>(cd_size);
    size_t pos = static_cast<size_t>(cd_offset);
    std::vector<ZipStoredEntry> entries;
    entries.reserve(entries_total);
    for (uint32_t idx = 0; idx < entries_total; ++idx) {
        if (pos + 46 > cd_end) {
            throw std::runtime_error(label + ": truncated ZIP central directory");
        }
        const uint8_t* p = buf.data() + pos;
        if (load_u32_le(p) != 0x02014b50U) {
            throw std::runtime_error(label + ": invalid ZIP central directory entry signature");
        }
        const uint16_t flags = load_u16_le(p + 8);
        const uint16_t method = load_u16_le(p + 10);
        const uint32_t crc = load_u32_le(p + 16);
        const uint32_t comp_size = load_u32_le(p + 20);
        const uint32_t uncomp_size = load_u32_le(p + 24);
        const uint16_t name_len = load_u16_le(p + 28);
        const uint16_t extra_len = load_u16_le(p + 30);
        const uint16_t comment_len = load_u16_le(p + 32);
        const uint16_t disk_start = load_u16_le(p + 34);
        const uint32_t local_offset = load_u32_le(p + 42);
        const size_t entry_len = 46U + static_cast<size_t>(name_len) +
            static_cast<size_t>(extra_len) + static_cast<size_t>(comment_len);
        if (pos + entry_len > cd_end) {
            throw std::runtime_error(label + ": truncated ZIP central directory entry");
        }
        std::string name(reinterpret_cast<const char*>(p + 46), name_len);
        if ((flags & 0x0001U) != 0U || (flags & 0x0040U) != 0U) {
            throw std::runtime_error(
                label + ": encrypted ZIP entry '" + name + "' is not supported");
        }
        if (disk_start != 0U) {
            throw std::runtime_error(label + ": multi-disk ZIP entries are not supported");
        }
        if (method != 0U) {
            throw std::runtime_error(
                label + ": compressed ZIP entry '" + name + "' (method " +
                std::to_string(method) +
                ") is not supported; .npz must use uncompressed stored entries (np.savez)");
        }
        if (comp_size == 0xFFFFFFFFU || uncomp_size == 0xFFFFFFFFU ||
            local_offset == 0xFFFFFFFFU) {
            throw std::runtime_error(
                label + ": ZIP64 entry '" + name + "' is not supported");
        }
        if (comp_size != uncomp_size) {
            throw std::runtime_error(
                label + ": stored ZIP entry '" + name + "' has mismatched compressed/uncompressed sizes");
        }
        if (static_cast<uint64_t>(local_offset) + 30U > buf.size()) {
            throw std::runtime_error(
                label + ": local ZIP header out of bounds for '" + name + "' (truncated file?)");
        }
        const uint8_t* lp = buf.data() + local_offset;
        if (load_u32_le(lp) != 0x04034b50U) {
            throw std::runtime_error(
                label + ": invalid local ZIP header signature for '" + name + "'");
        }
        const uint16_t local_method = load_u16_le(lp + 8);
        if (local_method != 0U) {
            throw std::runtime_error(
                label + ": compressed local ZIP entry '" + name + "' is not supported");
        }
        const uint16_t lname_len = load_u16_le(lp + 26);
        const uint16_t lextra_len = load_u16_le(lp + 28);
        const uint64_t data_off = static_cast<uint64_t>(local_offset) + 30U +
            static_cast<uint64_t>(lname_len) + static_cast<uint64_t>(lextra_len);
        if (data_off + static_cast<uint64_t>(uncomp_size) > buf.size()) {
            throw std::runtime_error(
                label + ": ZIP entry '" + name + "' data out of bounds (truncated file?)");
        }
        const uint8_t* data = buf.data() + static_cast<size_t>(data_off);
        const uint32_t actual_crc = crc32_stored(data, uncomp_size);
        if (actual_crc != crc) {
            throw std::runtime_error(
                label + ": ZIP entry '" + name + "' CRC32 mismatch (corrupted file)");
        }
        entries.push_back(ZipStoredEntry{std::move(name), data, uncomp_size});
        pos += entry_len;
    }
    return entries;
}

struct NpyView {
    std::string descr;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t data_bytes = 0;
    size_t numel = 0;
};

size_t npy_header_value_start(
    std::string_view header,
    std::string_view key,
    const std::string& label)
{
    for (char quote : {'\'', '"'}) {
        std::string needle;
        needle.reserve(key.size() + 2);
        needle.push_back(quote);
        needle.append(key);
        needle.push_back(quote);
        const size_t pos = header.find(needle);
        if (pos == std::string_view::npos) {
            continue;
        }
        size_t i = pos + needle.size();
        while (i < header.size() &&
               std::isspace(static_cast<unsigned char>(header[i]))) {
            ++i;
        }
        if (i >= header.size() || header[i] != ':') {
            throw std::runtime_error(
                label + ": malformed .npy header (missing ':' after '" + std::string(key) + "')");
        }
        ++i;
        while (i < header.size() &&
               std::isspace(static_cast<unsigned char>(header[i]))) {
            ++i;
        }
        return i;
    }
    throw std::runtime_error(
        label + ": .npy header missing required key '" + std::string(key) + "'");
}

std::string parse_npy_quoted_value(
    std::string_view header,
    std::string_view key,
    const std::string& label)
{
    size_t i = npy_header_value_start(header, key, label);
    if (i >= header.size() || (header[i] != '\'' && header[i] != '"')) {
        throw std::runtime_error(
            label + ": .npy header key '" + std::string(key) + "' must be a quoted string");
    }
    const char quote = header[i++];
    std::string out;
    while (i < header.size() && header[i] != quote) {
        if (header[i] == '\\' && i + 1 < header.size()) {
            ++i;
        }
        out.push_back(header[i++]);
    }
    if (i >= header.size()) {
        throw std::runtime_error(
            label + ": unterminated string for .npy header key '" + std::string(key) + "'");
    }
    return out;
}

std::string_view parse_npy_bare_value(
    std::string_view header,
    std::string_view key,
    const std::string& label)
{
    size_t i = npy_header_value_start(header, key, label);
    const size_t start = i;
    while (i < header.size() && header[i] != ',' && header[i] != '}' &&
           !std::isspace(static_cast<unsigned char>(header[i]))) {
        ++i;
    }
    if (i == start) {
        throw std::runtime_error(
            label + ": missing scalar value for .npy header key '" + std::string(key) + "'");
    }
    return header.substr(start, i - start);
}

std::vector<int64_t> parse_npy_shape_value(
    std::string_view header,
    const std::string& label)
{
    size_t i = npy_header_value_start(header, "shape", label);
    if (i >= header.size() || header[i] != '(') {
        throw std::runtime_error(label + ": .npy header 'shape' must be a tuple");
    }
    ++i;
    std::vector<int64_t> shape;
    while (true) {
        while (i < header.size() &&
               std::isspace(static_cast<unsigned char>(header[i]))) {
            ++i;
        }
        if (i >= header.size()) {
            throw std::runtime_error(label + ": unterminated .npy 'shape' tuple");
        }
        if (header[i] == ')') {
            break;
        }
        bool negative = false;
        if (header[i] == '-') {
            negative = true;
            ++i;
        } else if (header[i] == '+') {
            ++i;
        }
        if (i >= header.size() ||
            !std::isdigit(static_cast<unsigned char>(header[i]))) {
            throw std::runtime_error(label + ": malformed .npy 'shape' tuple");
        }
        int64_t value = 0;
        while (i < header.size() &&
               std::isdigit(static_cast<unsigned char>(header[i]))) {
            const int64_t digit = static_cast<int64_t>(header[i] - '0');
            if (value > (std::numeric_limits<int64_t>::max() - digit) / 10) {
                throw std::runtime_error(label + ": .npy shape dimension overflow");
            }
            value = value * 10 + digit;
            ++i;
        }
        if (negative) {
            throw std::runtime_error(label + ": .npy shape has negative dimension");
        }
        shape.push_back(value);
        while (i < header.size() &&
               std::isspace(static_cast<unsigned char>(header[i]))) {
            ++i;
        }
        if (i >= header.size()) {
            throw std::runtime_error(label + ": unterminated .npy 'shape' tuple");
        }
        if (header[i] == ',') {
            ++i;
            continue;
        }
        if (header[i] == ')') {
            break;
        }
        throw std::runtime_error(label + ": malformed .npy 'shape' tuple");
    }
    return shape;
}

NpyView parse_npy_entry(const uint8_t* bytes, size_t size, const std::string& label) {
    static constexpr uint8_t kMagic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    if (size < 10 || std::memcmp(bytes, kMagic, 6) != 0) {
        throw std::runtime_error(label + ": not a NumPy .npy array (bad magic)");
    }
    const uint8_t major = bytes[6];
    size_t header_start = 0;
    size_t header_len = 0;
    if (major == 1) {
        header_len = load_u16_le(bytes + 8);
        header_start = 10;
    } else if (major == 2 || major == 3) {
        if (size < 12) {
            throw std::runtime_error(label + ": truncated .npy v2/v3 header");
        }
        header_len = load_u32_le(bytes + 8);
        header_start = 12;
    } else {
        throw std::runtime_error(
            label + ": unsupported .npy format version " + std::to_string(major));
    }
    if (header_len == 0 || header_start + header_len > size) {
        throw std::runtime_error(label + ": truncated .npy header");
    }
    const std::string_view header(
        reinterpret_cast<const char*>(bytes + header_start), header_len);

    NpyView out;
    out.descr = parse_npy_quoted_value(header, "descr", label);
    const std::string_view fortran = parse_npy_bare_value(header, "fortran_order", label);
    if (fortran != "False") {
        throw std::runtime_error(
            label + ": .npy fortran_order must be False (got '" + std::string(fortran) + "')");
    }
    out.shape = parse_npy_shape_value(header, label);
    out.numel = 1;
    for (int64_t dim : out.shape) {
        if (dim < 0) {
            throw std::runtime_error(label + ": .npy shape has negative dimension");
        }
        if (dim == 0) {
            out.numel = 0;
        } else if (out.numel != 0) {
            if (out.numel > std::numeric_limits<size_t>::max() /
                                static_cast<size_t>(dim)) {
                throw std::runtime_error(label + ": .npy shape element count overflow");
            }
            out.numel *= static_cast<size_t>(dim);
        }
    }
    const size_t data_off = header_start + header_len;
    out.data = bytes + data_off;
    out.data_bytes = size - data_off;
    return out;
}

bool is_float32_descr(const std::string& descr) {
    return descr == "<f4" || descr == "=f4" || descr == "|f4";
}

bool is_uint8_descr(const std::string& descr) {
    return descr == "|u1" || descr == "<u1" || descr == "=u1";
}

std::string read_metadata_string(
    const json::JsonValue& obj,
    const char* key,
    const std::string& label)
{
    const auto* v = obj.find(key);
    if (v == nullptr) {
        throw std::runtime_error(
            label + ": metadata missing required field '" + key + "'");
    }
    if (!v->is_string()) {
        throw std::runtime_error(
            label + ": metadata field '" + key + "' must be a string");
    }
    return v->as_string();
}

std::optional<std::string> read_optional_metadata_string(
    const json::JsonValue& obj,
    const char* key,
    const std::string& label)
{
    const auto* v = obj.find(key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_string()) {
        throw std::runtime_error(
            label + ": metadata field '" + key + "' must be a string");
    }
    return v->as_string();
}

int64_t read_metadata_int(
    const json::JsonValue& obj,
    const char* key,
    const std::string& label)
{
    const auto* v = obj.find(key);
    if (v == nullptr) {
        throw std::runtime_error(
            label + ": metadata missing required field '" + key + "'");
    }
    if (!v->is_number()) {
        throw std::runtime_error(
            label + ": metadata field '" + key + "' must be an integer");
    }
    try {
        return v->as_int64();
    } catch (const std::exception&) {
        throw std::runtime_error(
            label + ": metadata field '" + key + "' must be an exact integer");
    }
}

bool read_metadata_bool(
    const json::JsonValue& obj,
    const char* key,
    bool default_value,
    const std::string& label)
{
    const auto* v = obj.find(key);
    if (v == nullptr) {
        return default_value;
    }
    if (!v->is_bool()) {
        throw std::runtime_error(
            label + ": metadata field '" + key + "' must be a boolean");
    }
    return v->as_bool();
}

std::vector<int64_t> read_metadata_int_array(
    const json::JsonValue& obj,
    const char* key,
    bool required,
    bool& found,
    const std::string& label)
{
    found = false;
    const auto* v = obj.find(key);
    if (v == nullptr) {
        if (required) {
            throw std::runtime_error(
                label + ": metadata missing required field '" + key + "'");
        }
        return {};
    }
    if (!v->is_array()) {
        throw std::runtime_error(
            label + ": metadata field '" + key + "' must be an array of integers");
    }
    found = true;
    std::vector<int64_t> out;
    const auto& arr = v->as_array();
    out.reserve(arr.size());
    for (const auto& item : arr) {
        if (!item.is_number()) {
            throw std::runtime_error(
                label + ": metadata field '" + key + "' must contain only integers");
        }
        try {
            out.push_back(item.as_int64());
        } catch (const std::exception&) {
            throw std::runtime_error(
                label + ": metadata field '" + key + "' must contain only exact integers");
        }
    }
    return out;
}

PolicyWeightsMetadata parse_policy_metadata(
    const std::string& json_text,
    const std::string& label)
{
    json::JsonValue root;
    try {
        root = json::JsonValue::parse(json_text);
    } catch (const std::exception& e) {
        throw std::runtime_error(label + ": invalid metadata JSON: " + e.what());
    }
    if (!root.is_object()) {
        throw std::runtime_error(label + ": metadata JSON root must be an object");
    }

    PolicyWeightsMetadata meta;
    meta.format = read_metadata_string(root, "format", label);
    if (meta.format != "gigalearn-cuda-policy-npz") {
        throw std::runtime_error(
            label + ": unexpected metadata format '" + meta.format +
            "' (expected 'gigalearn-cuda-policy-npz')");
    }
    meta.version = read_metadata_int(root, "version", label);
    if (meta.version != 1) {
        throw std::runtime_error(
            label + ": unsupported metadata version " + std::to_string(meta.version) +
            " (expected 1)");
    }
    meta.obs_dim = read_metadata_int(root, "obs_dim", label);
    meta.num_actions = read_metadata_int(root, "num_actions", label);
    bool found = false;
    meta.policy_layer_sizes =
        read_metadata_int_array(root, "policy_layer_sizes", true, found, label);
    meta.critic_layer_sizes =
        read_metadata_int_array(root, "critic_layer_sizes", false, found, label);
    meta.shared_head_layers = read_metadata_int_array(
        root, "shared_head_layers", false, meta.has_shared_head_layers, label);
    meta.activation = read_metadata_string(root, "activation", label);

    const auto* ln = root.find("layer_norm");
    const auto* add_ln = root.find("add_layer_norm");
    if (ln == nullptr && add_ln == nullptr) {
        throw std::runtime_error(
            label + ": metadata missing required field 'layer_norm' (or 'add_layer_norm')");
    }
    if (ln != nullptr) {
        if (!ln->is_bool()) {
            throw std::runtime_error(
                label + ": metadata field 'layer_norm' must be a boolean");
        }
        meta.layer_norm = ln->as_bool();
    } else {
        if (!add_ln->is_bool()) {
            throw std::runtime_error(
                label + ": metadata field 'add_layer_norm' must be a boolean");
        }
        meta.layer_norm = add_ln->as_bool();
    }
    meta.residual = read_metadata_bool(root, "residual", false, label);
    meta.shared_head = read_metadata_bool(root, "shared_head", false, label);
    meta.add_output_layer = read_metadata_bool(root, "add_output_layer", true, label);
    if (const auto mode_str = read_optional_metadata_string(root, "mode", label)) {
        meta.mode = *mode_str;
    }
    meta.normalize_obs = read_metadata_bool(root, "normalize_obs", false, label);
    return meta;
}

} // namespace

Model::Model(std::string name, ModelConfig config, torch::Device device)
    : name_(std::move(name))
    , config_(std::move(config))
    , device_(device.is_cuda() ? normalize_cuda_device(device) : device)
    , seq_(torch::nn::Sequential())
{
    if (name_.empty()) {
        throw std::invalid_argument("Model name cannot be empty");
    }
    if (!config_.is_valid()) {
        throw std::invalid_argument("Invalid ModelConfig for model '" + name_ + "'");
    }

    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }

    int64_t last_size = config_.num_inputs;
    std::vector<torch::nn::Linear> hidden_linears;
    hidden_linears.reserve(config_.layer_sizes.size());
    torch::nn::Linear output_linear{nullptr};

    for (size_t layer_idx = 0; layer_idx < config_.layer_sizes.size(); ++layer_idx) {
        const int64_t width = config_.layer_sizes[layer_idx];
        const bool use_skip =
            config_.residual && layer_idx > 0 && last_size == width;
        if (use_skip) {
            auto block = ResidualBlock(
                width,
                config_.add_layer_norm,
                config_.activation_type);
            hidden_linears.push_back(block->linear);
            seq_->push_back(block);
        } else {
            auto linear = torch::nn::Linear(last_size, width);
            hidden_linears.push_back(linear);
            seq_->push_back(linear);
            if (config_.add_layer_norm) {
                seq_->push_back(
                    torch::nn::LayerNorm(torch::nn::LayerNormOptions({width})));
            }
            add_activation_module(seq_, config_.activation_type);
        }
        last_size = width;
    }

    if (config_.add_output_layer) {
        output_linear = torch::nn::Linear(last_size, config_.num_outputs);
        seq_->push_back(output_linear);
    } else {
        config_.num_outputs = config_.layer_sizes.back();
    }

    register_module("seq", seq_);
    seq_->to(device_);

    if (config_.init_type == ModelInitType::Orthogonal) {
        torch::NoGradGuard no_grad;
        constexpr double kHiddenGain = 1.4142135623730950488; // sqrt(2.0)
        for (auto& linear : hidden_linears) {
            torch::nn::init::orthogonal_(linear->weight, kHiddenGain);
            if (linear->bias.defined()) {
                torch::nn::init::zeros_(linear->bias);
            }
        }
        if (output_linear) {
            torch::nn::init::orthogonal_(output_linear->weight, config_.output_init_gain);
            if (output_linear->bias.defined()) {
                torch::nn::init::zeros_(output_linear->bias);
            }
        }
    }

    optim_ = make_optimizer(
        config_.optim_type,
        this->parameters(/*recurse=*/true),
        0.0,
        config_.adam_eps);
}

torch::Tensor Model::forward(const torch::Tensor& input) {
    return seq_->forward(input);
}

void Model::set_optim_lr(double lr) {
    set_optimizer_lr(*optim_, config_.optim_type, lr);
}

void Model::step_optim() {
    optim_->step();
}

void Model::zero_grad(bool set_to_none) {
    optim_->zero_grad(set_to_none);
}

std::filesystem::path Model::get_model_path(const std::filesystem::path& folder) const {
    return folder / (to_upper_ascii(name_) + ".pt");
}

std::filesystem::path Model::get_optim_path(const std::filesystem::path& folder) const {
    return folder / (to_upper_ascii(name_) + "_OPTIM.pt");
}

void Model::save(const std::filesystem::path& folder, bool save_optim) const {
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    std::filesystem::create_directories(folder);

    const std::filesystem::path model_path = get_model_path(folder);
    torch::save(seq_, model_path.string());

    if (save_optim) {
        torch::serialize::OutputArchive optim_archive;
        optim_->save(optim_archive);
        optim_archive.save_to(get_optim_path(folder).string());
    }
}

void Model::load(
    const std::filesystem::path& folder,
    bool allow_missing,
    bool load_optim)
{
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    const std::filesystem::path model_path = get_model_path(folder);
    if (!std::filesystem::exists(model_path)) {
        if (allow_missing) {
            return;
        }
        throw std::runtime_error(
            "Model checkpoint '" + name_ + "' does not exist at: " + model_path.string());
    }

    const auto shapes_before = collect_seq_param_shapes(seq_);
    try {
        torch::load(seq_, model_path.string(), device_);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            "Failed to load model '" + name_ + "' from " + model_path.string() +
            ": " + e.what());
    }

    const auto shapes_after = collect_seq_param_shapes(seq_);
    if (shapes_before != shapes_after) {
        throw std::runtime_error(
            "Saved model '" + name_ + "' at " + model_path.string() +
            " has mismatched parameter shapes. Expected " + format_shapes(shapes_before) +
            ", got " + format_shapes(shapes_after));
    }

    seq_->to(device_);

    if (load_optim) {
        const std::filesystem::path optim_path = get_optim_path(folder);
        if (std::filesystem::exists(optim_path) &&
            std::filesystem::file_size(optim_path) > 0) {
            torch::serialize::InputArchive optim_archive;
            optim_archive.load_from(optim_path.string(), device_);
            optim_->load(optim_archive);
        }
    }
}

uint64_t Model::param_count() const {
    uint64_t total = 0;
    for (const auto& param : this->parameters(/*recurse=*/true)) {
        if (param.requires_grad()) {
            total += static_cast<uint64_t>(param.numel());
        }
    }
    return total;
}

std::vector<std::pair<std::string, torch::Tensor>> Model::seq_named_parameters() const {
    std::vector<std::pair<std::string, torch::Tensor>> out;
    const auto named = seq_->named_parameters();
    out.reserve(named.size());
    for (const auto& item : named.items()) {
        out.emplace_back(item.key(), item.value());
    }
    return out;
}

Model* ModelSet::add(std::unique_ptr<Model> model) {
    if (!model) {
        throw std::invalid_argument("ModelSet::add received null model");
    }
    const std::string key = model->name();
    auto [it, inserted] = models_.emplace(key, std::move(model));
    if (!inserted) {
        it->second = std::move(model);
    }
    return it->second.get();
}

Model* ModelSet::get(const std::string& name) noexcept {
    const auto it = models_.find(name);
    return (it == models_.end()) ? nullptr : it->second.get();
}

const Model* ModelSet::get(const std::string& name) const noexcept {
    const auto it = models_.find(name);
    return (it == models_.end()) ? nullptr : it->second.get();
}

bool ModelSet::contains(const std::string& name) const noexcept {
    return models_.find(name) != models_.end();
}

void ModelSet::step_optims() {
    for (auto& [name, model] : models_) {
        (void)name;
        model->step_optim();
    }
}

void ModelSet::zero_grads(bool set_to_none) {
    for (auto& [name, model] : models_) {
        (void)name;
        model->zero_grad(set_to_none);
    }
}

void ModelSet::set_train(bool train) {
    for (auto& [name, model] : models_) {
        (void)name;
        model->train(train);
    }
}

void ModelSet::set_learning_rates(double lr) {
    for (auto& [name, model] : models_) {
        (void)name;
        model->set_optim_lr(lr);
    }
}

void ModelSet::set_learning_rates(
    double policy_lr,
    double critic_lr,
    double shared_head_lr)
{
    if (auto* policy = get("policy")) {
        policy->set_optim_lr(policy_lr);
    }
    if (auto* critic = get("critic")) {
        critic->set_optim_lr(critic_lr);
    }
    if (auto* shared = get("shared_head")) {
        shared->set_optim_lr(
            shared_head_lr >= 0.0 ? shared_head_lr : std::min(policy_lr, critic_lr));
    }
}

void ModelSet::save(const std::filesystem::path& folder, bool save_optims) const {
    std::filesystem::create_directories(folder);
    for (const auto& [name, model] : models_) {
        (void)name;
        model->save(folder, save_optims);
    }
}

void ModelSet::load(
    const std::filesystem::path& folder,
    bool allow_missing,
    bool load_optims)
{
    for (auto& [name, model] : models_) {
        (void)name;
        model->load(folder, allow_missing, load_optims);
    }
}

std::vector<torch::Tensor> ModelSet::all_parameters() const {
    std::vector<torch::Tensor> params;
    for (const auto& [name, model] : models_) {
        (void)name;
        auto model_params = model->parameters(/*recurse=*/true);
        params.insert(params.end(), model_params.begin(), model_params.end());
    }
    return params;
}

PolicyWeightsMetadata load_policy_weights_npz(
    const std::filesystem::path& npz_path,
    ModelSet& models,
    int64_t expected_obs_dim,
    int64_t expected_num_actions,
    const std::string& expected_mode)
{
    const std::string label = "policy npz '" + npz_path.string() + "'";
    if (npz_path.empty()) {
        throw std::runtime_error("load_policy_weights_npz: empty npz path");
    }
    std::error_code ec;
    if (!std::filesystem::exists(npz_path, ec) ||
        !std::filesystem::is_regular_file(npz_path, ec)) {
        throw std::runtime_error(
            "load_policy_weights_npz: file does not exist or is not a regular file: " +
            npz_path.string());
    }
    std::string ext = npz_path.extension().string();
    for (char& ch : ext) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (ext != ".npz") {
        throw std::runtime_error(
            "load_policy_weights_npz: expected a .npz file, got '" + npz_path.string() + "'");
    }

    std::ifstream ifs(npz_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error(
            "load_policy_weights_npz: failed to open " + npz_path.string());
    }
    const std::streamoff file_size = ifs.tellg();
    if (file_size <= 0) {
        throw std::runtime_error(
            "load_policy_weights_npz: empty or unreadable file " + npz_path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> file_bytes(static_cast<size_t>(file_size));
    if (!ifs.read(reinterpret_cast<char*>(file_bytes.data()), file_size)) {
        throw std::runtime_error(
            "load_policy_weights_npz: failed to read " + npz_path.string());
    }

    const std::vector<ZipStoredEntry> zip_entries = read_stored_zip(file_bytes, label);

    std::unordered_map<std::string, NpyView> arrays;
    std::unordered_set<std::string> seen_keys;
    std::string metadata_json;
    bool has_metadata = false;
    for (const auto& entry : zip_entries) {
        const std::string& name = entry.name;
        if (name.size() <= 4 || name.compare(name.size() - 4, 4, ".npy") != 0) {
            throw std::runtime_error(
                label + ": unexpected ZIP entry '" + name +
                "' (expected <key>.npy NumPy array entries)");
        }
        const std::string key = name.substr(0, name.size() - 4);
        if (key.empty()) {
            throw std::runtime_error(label + ": empty .npy entry key");
        }
        if (!seen_keys.insert(key).second) {
            throw std::runtime_error(label + ": duplicate npz array key '" + key + "'");
        }
        NpyView view = parse_npy_entry(entry.data, entry.size, label + " entry '" + name + "'");
        if (key == "metadata") {
            if (!is_uint8_descr(view.descr)) {
                throw std::runtime_error(
                    label + ": metadata array has unsupported dtype '" + view.descr +
                    "' (expected uint8 '|u1')");
            }
            if (view.shape.size() != 1) {
                throw std::runtime_error(
                    label + ": metadata array must be 1-D uint8, got shape " +
                    format_int_vector(view.shape));
            }
            if (view.data_bytes != static_cast<size_t>(view.numel)) {
                throw std::runtime_error(label + ": metadata array byte size mismatch");
            }
            metadata_json.assign(
                reinterpret_cast<const char*>(view.data), view.data_bytes);
            has_metadata = true;
        } else {
            arrays.emplace(key, std::move(view));
        }
    }
    if (!has_metadata) {
        throw std::runtime_error(label + ": missing 'metadata.npy' entry");
    }

    PolicyWeightsMetadata meta = parse_policy_metadata(metadata_json, label);

    if (meta.obs_dim != expected_obs_dim) {
        throw std::runtime_error(
            label + ": metadata obs_dim mismatch: metadata=" +
            std::to_string(meta.obs_dim) + ", expected=" +
            std::to_string(expected_obs_dim));
    }
    if (meta.num_actions != expected_num_actions) {
        throw std::runtime_error(
            label + ": metadata num_actions mismatch: metadata=" +
            std::to_string(meta.num_actions) + ", expected=" +
            std::to_string(expected_num_actions));
    }
    if (!meta.mode.empty() && !expected_mode.empty() && meta.mode != expected_mode) {
        throw std::runtime_error(
            label + ": metadata mode mismatch: metadata='" + meta.mode +
            "', expected='" + expected_mode + "'");
    }
    if (meta.normalize_obs) {
        throw std::runtime_error(
            label + ": metadata normalize_obs=true is not supported by "
            "--init-policy-weights (observation normalization statistics are not "
            "injected; export with normalize_obs=false)");
    }

    Model* const policy = models.get("policy");
    if (policy == nullptr) {
        throw std::runtime_error(label + ": active ModelSet has no 'policy' model");
    }
    Model* const shared = models.get("shared_head");
    const bool has_shared = (shared != nullptr);
    const ModelConfig& pcfg = policy->config();

    if (meta.policy_layer_sizes != pcfg.layer_sizes) {
        throw std::runtime_error(
            label + ": metadata policy_layer_sizes mismatch: metadata=" +
            format_int_vector(meta.policy_layer_sizes) + ", active model=" +
            format_int_vector(pcfg.layer_sizes));
    }
    static constexpr std::array<const char*, 6> kSupportedActivations{
        "relu", "leaky_relu", "sigmoid", "tanh", "silu", "gelu"};
    if (std::find(
            kSupportedActivations.begin(),
            kSupportedActivations.end(),
            meta.activation) == kSupportedActivations.end()) {
        throw std::runtime_error(
            label + ": metadata activation '" + meta.activation +
            "' is not supported (expected relu|leaky_relu|sigmoid|tanh|silu|gelu)");
    }
    const std::string active_activation = activation_type_name(pcfg.activation_type);
    if (meta.activation != active_activation) {
        throw std::runtime_error(
            label + ": metadata activation mismatch: metadata='" + meta.activation +
            "', active policy activation='" + active_activation + "'");
    }
    if (meta.layer_norm != pcfg.add_layer_norm) {
        throw std::runtime_error(
            label + ": metadata layer_norm mismatch: metadata=" +
            std::string(meta.layer_norm ? "true" : "false") +
            ", active policy layer_norm=" +
            std::string(pcfg.add_layer_norm ? "true" : "false"));
    }
    if (meta.residual != pcfg.residual) {
        throw std::runtime_error(
            label + ": metadata residual mismatch: metadata=" +
            std::string(meta.residual ? "true" : "false") +
            ", active policy residual=" +
            std::string(pcfg.residual ? "true" : "false"));
    }
    if (!meta.add_output_layer) {
        throw std::runtime_error(
            label + ": metadata add_output_layer=false is not supported (policy "
            "requires an output layer to produce action logits)");
    }
    if (meta.shared_head != has_shared) {
        if (meta.shared_head) {
            throw std::runtime_error(
                label + ": metadata shared_head=true but active ModelSet has no "
                "'shared_head' model (enable --shared-head to match the export)");
        }
        throw std::runtime_error(
            label + ": metadata shared_head=false but active ModelSet has a "
            "'shared_head' model (remove --shared-head or use an export that "
            "includes shared_head weights)");
    }
    if (has_shared) {
        const ModelConfig& scfg = shared->config();
        if (scfg.activation_type != pcfg.activation_type) {
            throw std::runtime_error(
                label + ": active shared_head activation '" +
                activation_type_name(scfg.activation_type) +
                "' differs from policy activation '" + active_activation + "'");
        }
        if (scfg.add_layer_norm != meta.layer_norm) {
            throw std::runtime_error(
                label + ": metadata layer_norm does not match active shared_head "
                "layer_norm");
        }
        if (scfg.residual != meta.residual) {
            throw std::runtime_error(
                label + ": metadata residual does not match active shared_head residual");
        }
        if (meta.has_shared_head_layers &&
            meta.shared_head_layers != scfg.layer_sizes) {
            throw std::runtime_error(
                label + ": metadata shared_head_layers mismatch: metadata=" +
                format_int_vector(meta.shared_head_layers) + ", active shared_head=" +
                format_int_vector(scfg.layer_sizes));
        }
    }

    struct PendingCopy {
        torch::Tensor param;
        torch::Tensor cpu_tensor;
    };
    std::vector<PendingCopy> pending;
    std::unordered_set<std::string> expected_keys;
    size_t total_params = 0;
    for (const auto& [key, view] : arrays) {
        (void)key;
        (void)view;
        ++total_params;
    }
    pending.reserve(total_params);

    auto prepare_model = [&](Model* model, const char* prefix, size_t& count_out) {
        const auto named = model->seq_named_parameters();
        if (named.empty()) {
            throw std::runtime_error(
                label + ": model '" + model->name() + "' has no parameters to load");
        }
        for (const auto& [param_name, param] : named) {
            const std::string npz_key = std::string(prefix) + param_name;
            expected_keys.insert(npz_key);
            const auto it = arrays.find(npz_key);
            const std::vector<int64_t> pshape(param.sizes().begin(), param.sizes().end());
            if (it == arrays.end()) {
                throw std::runtime_error(
                    label + ": missing parameter tensor '" + npz_key +
                    "' for model '" + model->name() + "' (expected shape " +
                    format_int_vector(pshape) + ")");
            }
            const NpyView& view = it->second;
            if (!is_float32_descr(view.descr)) {
                throw std::runtime_error(
                    label + ": parameter '" + npz_key +
                    "' has unsupported dtype '" + view.descr +
                    "' (expected little-endian float32 '<f4')");
            }
            if (view.shape != pshape) {
                throw std::runtime_error(
                    label + ": parameter '" + npz_key + "' shape mismatch: npz=" +
                    format_int_vector(view.shape) + ", model=" +
                    format_int_vector(pshape));
            }
            const size_t expected_bytes = view.numel * sizeof(float);
            if (view.numel != 0 &&
                expected_bytes / sizeof(float) != view.numel) {
                throw std::runtime_error(
                    label + ": parameter '" + npz_key + "' byte size overflow");
            }
            if (view.data_bytes != expected_bytes) {
                throw std::runtime_error(
                    label + ": parameter '" + npz_key + "' data size mismatch: npz=" +
                    std::to_string(view.data_bytes) + " bytes, expected=" +
                    std::to_string(expected_bytes) + " bytes");
            }
            torch::Tensor cpu = torch::empty(
                view.shape,
                torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
            if (expected_bytes > 0) {
                std::memcpy(cpu.data_ptr<float>(), view.data, expected_bytes);
            }
            const float* vals = cpu.data_ptr<float>();
            for (int64_t i = 0; i < static_cast<int64_t>(view.numel); ++i) {
                if (!std::isfinite(vals[i])) {
                    throw std::runtime_error(
                        label + ": non-finite weight value in parameter '" +
                        npz_key + "' at flat index " + std::to_string(i));
                }
            }
            pending.push_back(PendingCopy{param, std::move(cpu)});
            ++count_out;
        }
    };

    prepare_model(policy, "policy.", meta.policy_tensor_count);
    if (has_shared) {
        prepare_model(shared, "shared_head.", meta.shared_head_tensor_count);
    }

    for (const auto& [key, view] : arrays) {
        (void)view;
        if (expected_keys.find(key) == expected_keys.end()) {
            if (key.rfind("policy.", 0) == 0 ||
                key.rfind("shared_head.", 0) == 0) {
                throw std::runtime_error(
                    label + ": unexpected extra parameter tensor '" + key +
                    "' not present in the active model topology");
            }
            throw std::runtime_error(
                label + ": unexpected npz array key '" + key +
                "' (expected 'policy.<param>' or 'shared_head.<param>')");
        }
    }
    if (meta.policy_tensor_count == 0 ||
        (has_shared && meta.shared_head_tensor_count == 0)) {
        throw std::runtime_error(label + ": no parameter tensors matched active models");
    }

    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (policy->device().is_cuda()) {
        cuda_guard.emplace(policy->device().index());
    }
    torch::NoGradGuard no_grad;
    for (const auto& item : pending) {
        item.param.copy_(item.cpu_tensor);
    }
    return meta;
}

MaskedCategorical masked_log_probs(
    const torch::Tensor& logits,
    const torch::Tensor& action_masks,
    float temperature)
{
    if (!logits.defined() || !action_masks.defined()) {
        throw std::invalid_argument("masked_log_probs received undefined tensor");
    }
    if (logits.dim() != 2 || action_masks.sizes() != logits.sizes()) {
        throw std::invalid_argument("masked_log_probs expects matching 2D [B, A] tensors");
    }
    if (!std::isfinite(temperature) || temperature <= 0.0f) {
        throw std::invalid_argument("masked_log_probs requires finite temperature > 0");
    }

    constexpr float kDisabledLogit = -1e9f;
    torch::Tensor logits_f32 =
        (logits.scalar_type() == torch::kFloat32) ? logits : logits.to(torch::kFloat32);
    torch::Tensor valid_mask = action_masks.to(torch::kBool);
    torch::Tensor scaled_logits =
        (temperature != 1.0f) ? (logits_f32 / temperature) : logits_f32;
    torch::Tensor masked_logits = scaled_logits.masked_fill(~valid_mask, kDisabledLogit);
    torch::Tensor log_probs = torch::log_softmax(masked_logits, -1);
    torch::Tensor probs = log_probs.exp();

    return MaskedCategorical{
        std::move(log_probs),
        std::move(probs),
        std::move(valid_mask)};
}

std::pair<torch::Tensor, torch::Tensor> sample_masked_actions(
    const torch::Tensor& logits,
    const torch::Tensor& action_masks,
    bool deterministic,
    float temperature)
{
    const MaskedCategorical cat = masked_log_probs(logits, action_masks, temperature);
    torch::Tensor actions;
    if (deterministic) {
        actions = cat.log_probs.argmax(-1);
    } else {
        actions = torch::multinomial(cat.probs, 1, /*replacement=*/true).squeeze(-1);
    }
    torch::Tensor selected_log_probs =
        cat.log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1);
    return {std::move(actions), std::move(selected_log_probs)};
}

torch::Tensor masked_entropy(
    const MaskedCategorical& cat,
    bool mask_entropy,
    bool normalize_entropy)
{
    torch::Tensor terms = torch::where(
        cat.valid_mask,
        cat.probs * cat.log_probs,
        torch::zeros_like(cat.probs));
    torch::Tensor ent = -terms.sum(-1);

    if (normalize_entropy) {
        if (mask_entropy) {
            torch::Tensor valid_counts =
                cat.valid_mask.to(torch::kFloat32).sum(-1).clamp_min(2.0f);
            ent = ent / valid_counts.log();
        } else {
            const float denom = std::log(static_cast<float>(cat.probs.size(-1)));
            if (denom > 0.0f) {
                ent = ent / denom;
            }
        }
    }
    return ent;
}

torch::Device normalize_cuda_device(torch::Device device) {
    if (!device.is_cuda()) {
        throw std::invalid_argument("normalize_cuda_device requires a CUDA device");
    }
    if (!device.has_index()) {
        int current = 0;
        GIGALEARN_CUDA_CHECK(cudaGetDevice(&current));
        return torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(current));
    }
    return device;
}

AmpMode parse_amp_mode(const std::string& mode) {
    const std::string upper = to_upper_ascii(mode);
    if (upper == "NONE" || upper == "OFF" || upper == "FP32") {
        return AmpMode::None;
    }
    if (upper == "FP16") {
        return AmpMode::Fp16;
    }
    if (upper == "BF16") {
        return AmpMode::Bf16;
    }
    throw std::invalid_argument(
        "Unknown AMP mode '" + mode + "' (expected none, fp16, or bf16)");
}

const char* amp_mode_name(AmpMode mode) noexcept {
    switch (mode) {
    case AmpMode::None:
        return "none";
    case AmpMode::Fp16:
        return "fp16";
    case AmpMode::Bf16:
        return "bf16";
    }
    return "none";
}

CudaAutocastGuard::CudaAutocastGuard(AmpMode mode, bool cache_enabled) {
    if (mode == AmpMode::None) {
        return;
    }

    at::ScalarType target_dtype = at::kHalf;
    if (mode == AmpMode::Fp16) {
        target_dtype = at::kHalf;
    } else if (mode == AmpMode::Bf16) {
        target_dtype = at::kBFloat16;
    } else {
        throw std::invalid_argument("CudaAutocastGuard: unknown AmpMode");
    }

    prev_enabled_ = at::autocast::is_autocast_enabled(at::kCUDA);
    prev_dtype_ = at::autocast::get_autocast_dtype(at::kCUDA);
    prev_cache_enabled_ = at::autocast::is_autocast_cache_enabled();

    at::autocast::increment_nesting();
    at::autocast::set_autocast_enabled(at::kCUDA, true);
    at::autocast::set_autocast_dtype(at::kCUDA, target_dtype);
    at::autocast::set_autocast_cache_enabled(prev_cache_enabled_ && cache_enabled);
    active_ = true;
}

CudaAutocastGuard::~CudaAutocastGuard() noexcept {
    if (!active_) {
        return;
    }
    at::autocast::set_autocast_enabled(at::kCUDA, prev_enabled_);
    at::autocast::set_autocast_dtype(at::kCUDA, prev_dtype_);
    at::autocast::set_autocast_cache_enabled(prev_cache_enabled_);
    at::autocast::decrement_nesting();
    if (!prev_enabled_) {
        at::autocast::clear_cache();
    }
}

CudaGradScaler::CudaGradScaler(
    torch::Device device,
    float init_scale,
    double growth_factor,
    double backoff_factor,
    int64_t growth_interval,
    bool enabled)
    : device_(device.is_cuda() ? normalize_cuda_device(device) : device)
    , enabled_(enabled)
    , growth_factor_(growth_factor)
    , backoff_factor_(backoff_factor)
    , growth_interval_(growth_interval)
{
    if (!std::isfinite(init_scale) || init_scale <= 0.0f) {
        throw std::invalid_argument("CudaGradScaler: init_scale must be finite and > 0");
    }
    if (!std::isfinite(growth_factor_) || growth_factor_ <= 1.0) {
        throw std::invalid_argument("CudaGradScaler: growth_factor must be finite and > 1");
    }
    if (!std::isfinite(backoff_factor_) || backoff_factor_ <= 0.0 || backoff_factor_ >= 1.0) {
        throw std::invalid_argument("CudaGradScaler: backoff_factor must be in (0, 1)");
    }
    if (growth_interval_ <= 0) {
        throw std::invalid_argument("CudaGradScaler: growth_interval must be > 0");
    }

    if (enabled_) {
        if (!device_.is_cuda()) {
            throw std::invalid_argument("CudaGradScaler: enabled scaler requires a CUDA device");
        }
        c10::cuda::CUDAGuard cuda_guard(device_.index());
        const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
        const auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(device_);
        scale_ = torch::full({}, init_scale, f32_opts);
        growth_tracker_ = torch::zeros({}, i32_opts);
        found_inf_ = torch::zeros({}, f32_opts);
    }
}

float CudaGradScaler::current_scale() const {
    if (!enabled_ || !scale_.defined()) {
        return 1.0f;
    }
    c10::cuda::CUDAGuard cuda_guard(device_.index());
    return scale_.item<float>();
}

torch::Tensor CudaGradScaler::scale_loss(const torch::Tensor& loss) const {
    if (!enabled_) {
        return loss;
    }
    return loss * scale_;
}

bool CudaGradScaler::unscale_and_check(const std::vector<torch::Tensor>& params) {
    if (!enabled_) {
        return true;
    }
    torch::NoGradGuard no_grad;
    c10::cuda::CUDAGuard cuda_guard(device_.index());

    std::vector<torch::Tensor> grads;
    grads.reserve(params.size());
    for (const auto& param : params) {
        const auto& grad = param.grad();
        if (grad.defined()) {
            grads.push_back(grad);
        }
    }

    found_inf_.zero_();
    has_unscaled_ = !grads.empty();
    if (grads.empty()) {
        return true;
    }

    const torch::Tensor inv_scale = 1.0f / scale_;
    at::_amp_foreach_non_finite_check_and_unscale_(grads, found_inf_, inv_scale);
    return found_inf_.item<float>() == 0.0f;
}

void CudaGradScaler::update() {
    if (!enabled_ || !has_unscaled_) {
        return;
    }
    torch::NoGradGuard no_grad;
    c10::cuda::CUDAGuard cuda_guard(device_.index());
    at::_amp_update_scale_(
        scale_,
        growth_tracker_,
        found_inf_,
        growth_factor_,
        backoff_factor_,
        growth_interval_);
    has_unscaled_ = false;
}

torch::Tensor clip_grad_norm_device(
    const std::vector<torch::Tensor>& params,
    float max_norm)
{
    torch::NoGradGuard no_grad;
    if (max_norm <= 0.0f) {
        throw std::invalid_argument("clip_grad_norm_device requires max_norm > 0");
    }

    std::vector<torch::Tensor> grads;
    grads.reserve(params.size());
    for (const auto& param : params) {
        const auto& grad = param.grad();
        if (grad.defined()) {
            grads.push_back(grad);
        }
    }
    if (grads.empty()) {
        return {};
    }

    std::vector<torch::Tensor> norms;
    norms.reserve(grads.size());
    for (const auto& grad : grads) {
        norms.push_back(grad.detach().norm(2));
    }

    torch::Tensor total_norm =
        (norms.size() == 1) ? norms[0] : torch::stack(norms).norm(2);
    torch::Tensor clip_coef = (max_norm / (total_norm + 1e-6f)).clamp_max(1.0f);
    for (auto& grad : grads) {
        grad.mul_(clip_coef);
    }
    return total_norm;
}

} // namespace gigalearn_cuda
