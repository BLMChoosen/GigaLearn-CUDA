#include "gigalearn_cuda/welford_stat.hpp"
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/welford_kernel.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace gigalearn_cuda {
namespace {

cudaStream_t resolve_stream(const torch::Device& device, cudaStream_t stream) {
    if (stream != nullptr) {
        return stream;
    }
    return c10::cuda::getCurrentCUDAStream(device.index()).stream();
}

torch::Device normalize_cuda_device(torch::Device device) {
    if (!device.is_cuda()) {
        throw std::invalid_argument("WelfordStat requires a CUDA device");
    }
    if (!device.has_index()) {
        int current = 0;
        GIGALEARN_CUDA_CHECK(cudaGetDevice(&current));
        return torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(current));
    }
    return device;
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
                const char esc = sv_[pos_++];
                out.push_back(esc);
            } else {
                out.push_back(ch);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    double parse_double() {
        skip_ws();
        if (pos_ >= sv_.size()) {
            throw std::runtime_error("Expected number in JSON");
        }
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
        if (pos_ >= sv_.size()) {
            throw std::runtime_error("Expected integer in JSON");
        }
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

    std::vector<double> parse_double_array() {
        expect('[');
        std::vector<double> result;
        if (peek() == ']') {
            expect(']');
            return result;
        }
        while (true) {
            result.push_back(parse_double());
            if (peek() == ',') {
                expect(',');
            } else {
                break;
            }
        }
        expect(']');
        return result;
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

} // namespace

WelfordStat::WelfordStat(torch::Device device)
    : device_(normalize_cuda_device(device))
{
    c10::cuda::CUDAGuard device_guard(device_.index());
    const auto f64_opts = torch::TensorOptions().dtype(torch::kFloat64).device(device_);
    const auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device_);
    d_mean_ = torch::zeros({1}, f64_opts);
    d_m2_ = torch::zeros({1}, f64_opts);
    d_count_ = torch::zeros({1}, i64_opts);
}

void WelfordStat::update_async(const torch::Tensor& samples, cudaStream_t stream) {
    if (!samples.defined() || !samples.is_cuda() || samples.device() != device_) {
        throw std::invalid_argument("WelfordStat::update_async: samples must be on WelfordStat CUDA device");
    }
    if (samples.scalar_type() != torch::kFloat32) {
        throw std::invalid_argument("WelfordStat::update_async: samples must be float32");
    }
    if (samples.numel() == 0) {
        return;
    }

    const torch::Tensor contig = samples.contiguous();
    const int64_t n = contig.numel();
    const cudaStream_t s = resolve_stream(device_, stream);

    sync_count(s);
    c10::cuda::CUDAGuard device_guard(device_.index());
    launch_scalar_welford_update(
        contig.data_ptr<float>(),
        n,
        count_,
        d_mean_.data_ptr<double>(),
        d_m2_.data_ptr<double>(),
        s);
    count_ += n;
    launch_add_i64(d_count_.data_ptr<int64_t>(), n, s);
}

void WelfordStat::update_devcount_async(const torch::Tensor& samples, cudaStream_t stream) {
    if (!samples.defined() || !samples.is_cuda() || samples.device() != device_) {
        throw std::invalid_argument("WelfordStat::update_devcount_async: samples must be on WelfordStat CUDA device");
    }
    if (samples.scalar_type() != torch::kFloat32) {
        throw std::invalid_argument("WelfordStat::update_devcount_async: samples must be float32");
    }
    if (samples.numel() == 0) {
        return;
    }

    const torch::Tensor contig = samples.contiguous();
    const int64_t n = contig.numel();
    const cudaStream_t s = resolve_stream(device_, stream);

    c10::cuda::CUDAGuard device_guard(device_.index());
    launch_scalar_welford_update_devcount(
        contig.data_ptr<float>(),
        n,
        d_count_.data_ptr<int64_t>(),
        d_mean_.data_ptr<double>(),
        d_m2_.data_ptr<double>(),
        s);
    devcount_dirty_ = true;
}

void WelfordStat::reset(cudaStream_t stream) {
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_mean_.data_ptr<double>(), 0, sizeof(double), s));
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_m2_.data_ptr<double>(), 0, sizeof(double), s));
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_count_.data_ptr<int64_t>(), 0, sizeof(int64_t), s));
    count_ = 0;
    devcount_dirty_ = false;
}

void WelfordStat::sync_count(cudaStream_t stream, bool force) const {
    if (!force && !devcount_dirty_) {
        return;
    }
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    int64_t host_count = 0;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        &host_count, d_count_.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    count_ = host_count;
    devcount_dirty_ = false;
}

void WelfordStat::sync_devcount_from_host(cudaStream_t stream) {
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    const int64_t host_count = count_;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_count_.data_ptr<int64_t>(), &host_count, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    devcount_dirty_ = false;
}

int64_t WelfordStat::count_sync(cudaStream_t stream, bool force) const {
    sync_count(stream, force);
    return count_;
}

double WelfordStat::mean_value_sync(cudaStream_t stream) const {
    sync_count(stream);
    if (count_ < 2) {
        return 0.0;
    }
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    double host_mean = 0.0;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        &host_mean, d_mean_.data_ptr<double>(), sizeof(double), cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return host_mean;
}

float WelfordStat::std_value_sync(cudaStream_t stream) const {
    sync_count(stream);
    if (count_ < 2) {
        return 1.0f;
    }
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    double host_m2 = 0.0;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        &host_m2, d_m2_.data_ptr<double>(), sizeof(double), cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    const double cur_var = host_m2 / static_cast<double>(count_ - 1);
    if (!std::isfinite(cur_var) || cur_var <= 1e-12) {
        return 1.0f;
    }
    return static_cast<float>(std::sqrt(cur_var));
}

torch::Tensor WelfordStat::std_tensor(cudaStream_t stream) const {
    const float std_val = std_value_sync(stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    return torch::full(
        {},
        std_val,
        torch::TensorOptions().dtype(torch::kFloat32).device(device_));
}

std::string WelfordStat::to_json(cudaStream_t stream) const {
    sync_count(stream);
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    double host_mean = 0.0;
    double host_m2 = 0.0;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        &host_mean, d_mean_.data_ptr<double>(), sizeof(double), cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        &host_m2, d_m2_.data_ptr<double>(), sizeof(double), cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));

    std::ostringstream oss;
    oss << std::setprecision(17)
        << "{\"mean\": " << host_mean
        << ", \"var\": " << host_m2
        << ", \"count\": " << count_ << "}\n";
    return oss.str();
}

void WelfordStat::from_json(const std::string& json_str, cudaStream_t stream) {
    JsonCursor cur(json_str);
    cur.expect('{');
    double loaded_mean = 0.0;
    double loaded_m2 = 0.0;
    int64_t loaded_count = 0;
    bool has_mean = false;
    bool has_var = false;
    bool has_count = false;

    if (cur.peek() != '}') {
        while (true) {
            const std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "mean") {
                loaded_mean = cur.parse_double();
                has_mean = true;
            } else if (key == "var" || key == "m2") {
                loaded_m2 = cur.parse_double();
                has_var = true;
            } else if (key == "count") {
                loaded_count = cur.parse_int64();
                has_count = true;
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

    if (!has_mean || !has_var || !has_count || loaded_count < 0) {
        throw std::runtime_error("WelfordStat::from_json: invalid or incomplete JSON");
    }

    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_mean_.data_ptr<double>(), &loaded_mean, sizeof(double), cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_m2_.data_ptr<double>(), &loaded_m2, sizeof(double), cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_count_.data_ptr<int64_t>(), &loaded_count, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    count_ = loaded_count;
    devcount_dirty_ = false;
}

void WelfordStat::save(const std::filesystem::path& path, cudaStream_t stream) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) {
        throw std::runtime_error("WelfordStat::save: failed to open " + path.string());
    }
    ofs << to_json(stream);
    if (!ofs.good()) {
        throw std::runtime_error("WelfordStat::save: failed writing " + path.string());
    }
}

void WelfordStat::load(const std::filesystem::path& path, cudaStream_t stream) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.good()) {
        throw std::runtime_error("WelfordStat::load: failed to open " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    from_json(oss.str(), stream);
}

BatchedWelfordStat::BatchedWelfordStat(int64_t dim, torch::Device device)
    : dim_(dim)
    , device_(normalize_cuda_device(device))
{
    if (dim_ <= 0) {
        throw std::invalid_argument("BatchedWelfordStat requires dim > 0");
    }
    c10::cuda::CUDAGuard device_guard(device_.index());
    const auto f64_opts = torch::TensorOptions().dtype(torch::kFloat64).device(device_);
    const auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device_);
    d_mean_ = torch::zeros({dim_}, f64_opts);
    d_m2_ = torch::zeros({dim_}, f64_opts);
    d_count_ = torch::zeros({1}, i64_opts);
}

void BatchedWelfordStat::update_async(const torch::Tensor& obs_batch, cudaStream_t stream) {
    if (!obs_batch.defined() || !obs_batch.is_cuda() || obs_batch.device() != device_) {
        throw std::invalid_argument(
            "BatchedWelfordStat::update_async: obs_batch must reside on BatchedWelfordStat CUDA device");
    }
    if (obs_batch.scalar_type() != torch::kFloat32) {
        throw std::invalid_argument("BatchedWelfordStat::update_async: obs_batch must be float32");
    }
    if (obs_batch.dim() < 1 || obs_batch.size(-1) != dim_) {
        throw std::invalid_argument(
            "BatchedWelfordStat::update_async: obs_batch last dimension must match dim");
    }
    if (obs_batch.numel() == 0) {
        return;
    }

    const torch::Tensor contig = obs_batch.contiguous();
    const int64_t num_rows = contig.numel() / dim_;
    const cudaStream_t s = resolve_stream(device_, stream);

    sync_count(s);
    c10::cuda::CUDAGuard device_guard(device_.index());
    launch_batched_welford_update(
        contig.data_ptr<float>(),
        num_rows,
        dim_,
        count_,
        d_mean_.data_ptr<double>(),
        d_m2_.data_ptr<double>(),
        s);
    count_ += num_rows;
    launch_add_i64(d_count_.data_ptr<int64_t>(), num_rows, s);
}

void BatchedWelfordStat::update_devcount_async(const torch::Tensor& obs_batch, cudaStream_t stream) {
    if (!obs_batch.defined() || !obs_batch.is_cuda() || obs_batch.device() != device_) {
        throw std::invalid_argument(
            "BatchedWelfordStat::update_devcount_async: obs_batch must reside on BatchedWelfordStat CUDA device");
    }
    if (obs_batch.scalar_type() != torch::kFloat32) {
        throw std::invalid_argument("BatchedWelfordStat::update_devcount_async: obs_batch must be float32");
    }
    if (obs_batch.dim() < 1 || obs_batch.size(-1) != dim_) {
        throw std::invalid_argument(
            "BatchedWelfordStat::update_devcount_async: obs_batch last dimension must match dim");
    }
    if (obs_batch.numel() == 0) {
        return;
    }

    const torch::Tensor contig = obs_batch.contiguous();
    const int64_t num_rows = contig.numel() / dim_;
    const cudaStream_t s = resolve_stream(device_, stream);

    c10::cuda::CUDAGuard device_guard(device_.index());
    launch_batched_welford_update_devcount(
        contig.data_ptr<float>(),
        num_rows,
        dim_,
        d_count_.data_ptr<int64_t>(),
        d_mean_.data_ptr<double>(),
        d_m2_.data_ptr<double>(),
        s);
    devcount_dirty_ = true;
}

void BatchedWelfordStat::normalize_async(
    const torch::Tensor& obs_in,
    torch::Tensor& obs_out,
    float min_std,
    float max_mean_range,
    cudaStream_t stream) const
{
    if (!obs_in.defined() || !obs_in.is_cuda() || obs_in.device() != device_) {
        throw std::invalid_argument(
            "BatchedWelfordStat::normalize_async: obs_in must reside on BatchedWelfordStat CUDA device");
    }
    if (obs_in.scalar_type() != torch::kFloat32) {
        throw std::invalid_argument("BatchedWelfordStat::normalize_async: obs_in must be float32");
    }
    if (obs_in.dim() < 1 || obs_in.size(-1) != dim_) {
        throw std::invalid_argument(
            "BatchedWelfordStat::normalize_async: obs_in last dimension must match dim");
    }
    if (!obs_out.defined()) {
        obs_out = torch::empty_like(obs_in);
    } else if (!obs_out.is_cuda() || obs_out.device() != device_ ||
               obs_out.scalar_type() != torch::kFloat32 ||
               obs_out.sizes() != obs_in.sizes() || !obs_out.is_contiguous()) {
        throw std::invalid_argument(
            "BatchedWelfordStat::normalize_async: obs_out must be contiguous float32 matching obs_in");
    }
    if (min_std <= 0.0f || max_mean_range < 0.0f) {
        throw std::invalid_argument(
            "BatchedWelfordStat::normalize_async: require min_std > 0 and max_mean_range >= 0");
    }
    if (obs_in.numel() == 0) {
        return;
    }

    const torch::Tensor contig_in = obs_in.contiguous();
    const int64_t num_rows = contig_in.numel() / dim_;
    const cudaStream_t s = resolve_stream(device_, stream);

    sync_count(s);
    c10::cuda::CUDAGuard device_guard(device_.index());
    launch_batched_welford_normalize(
        contig_in.data_ptr<float>(),
        obs_out.data_ptr<float>(),
        num_rows,
        dim_,
        count_,
        d_mean_.data_ptr<double>(),
        d_m2_.data_ptr<double>(),
        min_std,
        max_mean_range,
        s);
}

void BatchedWelfordStat::normalize_devcount_async(
    const torch::Tensor& obs_in,
    torch::Tensor& obs_out,
    float min_std,
    float max_mean_range,
    cudaStream_t stream) const
{
    if (!obs_in.defined() || !obs_in.is_cuda() || obs_in.device() != device_) {
        throw std::invalid_argument(
            "BatchedWelfordStat::normalize_devcount_async: obs_in must reside on BatchedWelfordStat CUDA device");
    }
    if (obs_in.scalar_type() != torch::kFloat32) {
        throw std::invalid_argument("BatchedWelfordStat::normalize_devcount_async: obs_in must be float32");
    }
    if (obs_in.dim() < 1 || obs_in.size(-1) != dim_) {
        throw std::invalid_argument(
            "BatchedWelfordStat::normalize_devcount_async: obs_in last dimension must match dim");
    }
    if (!obs_out.defined()) {
        obs_out = torch::empty_like(obs_in);
    } else if (!obs_out.is_cuda() || obs_out.device() != device_ ||
               obs_out.scalar_type() != torch::kFloat32 ||
               obs_out.sizes() != obs_in.sizes() || !obs_out.is_contiguous()) {
        throw std::invalid_argument(
            "BatchedWelfordStat::normalize_devcount_async: obs_out must be contiguous float32 matching obs_in");
    }
    if (min_std <= 0.0f || max_mean_range < 0.0f) {
        throw std::invalid_argument(
            "BatchedWelfordStat::normalize_devcount_async: require min_std > 0 and max_mean_range >= 0");
    }
    if (obs_in.numel() == 0) {
        return;
    }

    const torch::Tensor contig_in = obs_in.contiguous();
    const int64_t num_rows = contig_in.numel() / dim_;
    const cudaStream_t s = resolve_stream(device_, stream);

    c10::cuda::CUDAGuard device_guard(device_.index());
    launch_batched_welford_normalize_devcount(
        contig_in.data_ptr<float>(),
        obs_out.data_ptr<float>(),
        num_rows,
        dim_,
        d_count_.data_ptr<int64_t>(),
        d_mean_.data_ptr<double>(),
        d_m2_.data_ptr<double>(),
        min_std,
        max_mean_range,
        s);
}

void BatchedWelfordStat::reset(cudaStream_t stream) {
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    const size_t bytes = static_cast<size_t>(dim_) * sizeof(double);
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_mean_.data_ptr<double>(), 0, bytes, s));
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_m2_.data_ptr<double>(), 0, bytes, s));
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_count_.data_ptr<int64_t>(), 0, sizeof(int64_t), s));
    count_ = 0;
    devcount_dirty_ = false;
}

void BatchedWelfordStat::sync_count(cudaStream_t stream, bool force) const {
    if (!force && !devcount_dirty_) {
        return;
    }
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    int64_t host_count = 0;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        &host_count, d_count_.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    count_ = host_count;
    devcount_dirty_ = false;
}

void BatchedWelfordStat::sync_devcount_from_host(cudaStream_t stream) {
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    const int64_t host_count = count_;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_count_.data_ptr<int64_t>(), &host_count, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    devcount_dirty_ = false;
}

int64_t BatchedWelfordStat::count_sync(cudaStream_t stream, bool force) const {
    sync_count(stream, force);
    return count_;
}

std::vector<double> BatchedWelfordStat::mean_values_sync(cudaStream_t stream) const {
    sync_count(stream);
    if (count_ < 2) {
        return std::vector<double>(static_cast<size_t>(dim_), 0.0);
    }
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    std::vector<double> host_mean(static_cast<size_t>(dim_), 0.0);
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        host_mean.data(),
        d_mean_.data_ptr<double>(),
        static_cast<size_t>(dim_) * sizeof(double),
        cudaMemcpyDeviceToHost,
        s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return host_mean;
}

std::vector<double> BatchedWelfordStat::std_values_sync(cudaStream_t stream) const {
    sync_count(stream);
    if (count_ < 2) {
        return std::vector<double>(static_cast<size_t>(dim_), 1.0);
    }
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    std::vector<double> host_m2(static_cast<size_t>(dim_), 0.0);
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        host_m2.data(),
        d_m2_.data_ptr<double>(),
        static_cast<size_t>(dim_) * sizeof(double),
        cudaMemcpyDeviceToHost,
        s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<double> result(static_cast<size_t>(dim_), 1.0);
    for (int64_t d = 0; d < dim_; ++d) {
        const double var = host_m2[static_cast<size_t>(d)] / static_cast<double>(count_ - 1);
        result[static_cast<size_t>(d)] =
            (!std::isfinite(var) || var <= 1e-12) ? 1.0 : std::sqrt(var);
    }
    return result;
}

std::string BatchedWelfordStat::to_json(cudaStream_t stream) const {
    sync_count(stream);
    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    std::vector<double> host_mean(static_cast<size_t>(dim_), 0.0);
    std::vector<double> host_m2(static_cast<size_t>(dim_), 0.0);
    const size_t bytes = static_cast<size_t>(dim_) * sizeof(double);
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        host_mean.data(), d_mean_.data_ptr<double>(), bytes, cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        host_m2.data(), d_m2_.data_ptr<double>(), bytes, cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));

    std::ostringstream oss;
    oss << std::setprecision(17);
    oss << "{\"means\": [";
    for (int64_t i = 0; i < dim_; ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << host_mean[static_cast<size_t>(i)];
    }
    oss << "], \"vars\": [";
    for (int64_t i = 0; i < dim_; ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << host_m2[static_cast<size_t>(i)];
    }
    oss << "], \"count\": " << count_ << "}\n";
    return oss.str();
}

void BatchedWelfordStat::from_json(const std::string& json_str, cudaStream_t stream) {
    JsonCursor cur(json_str);
    cur.expect('{');
    std::vector<double> loaded_means;
    std::vector<double> loaded_vars;
    int64_t loaded_count = 0;
    bool has_means = false;
    bool has_vars = false;
    bool has_count = false;

    if (cur.peek() != '}') {
        while (true) {
            const std::string key = cur.parse_string();
            cur.expect(':');
            if (key == "means" || key == "mean") {
                loaded_means = cur.parse_double_array();
                has_means = true;
            } else if (key == "vars" || key == "var" || key == "m2") {
                loaded_vars = cur.parse_double_array();
                has_vars = true;
            } else if (key == "count") {
                loaded_count = cur.parse_int64();
                has_count = true;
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

    if (!has_means || !has_vars || !has_count || loaded_count < 0 ||
        static_cast<int64_t>(loaded_means.size()) != dim_ ||
        static_cast<int64_t>(loaded_vars.size()) != dim_) {
        throw std::runtime_error("BatchedWelfordStat::from_json: invalid JSON or dim mismatch");
    }

    const cudaStream_t s = resolve_stream(device_, stream);
    c10::cuda::CUDAGuard device_guard(device_.index());
    const size_t bytes = static_cast<size_t>(dim_) * sizeof(double);
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_mean_.data_ptr<double>(), loaded_means.data(), bytes, cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_m2_.data_ptr<double>(), loaded_vars.data(), bytes, cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_count_.data_ptr<int64_t>(), &loaded_count, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    count_ = loaded_count;
    devcount_dirty_ = false;
}

void BatchedWelfordStat::save(const std::filesystem::path& path, cudaStream_t stream) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) {
        throw std::runtime_error("BatchedWelfordStat::save: failed to open " + path.string());
    }
    ofs << to_json(stream);
    if (!ofs.good()) {
        throw std::runtime_error("BatchedWelfordStat::save: failed writing " + path.string());
    }
}

void BatchedWelfordStat::load(const std::filesystem::path& path, cudaStream_t stream) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.good()) {
        throw std::runtime_error("BatchedWelfordStat::load: failed to open " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    from_json(oss.str(), stream);
}

} // namespace gigalearn_cuda
