// Phase 4A/4B torch tests: configurable network (hidden-dim / layers / layer-norm),
// distributed single-GPU no-op layer, device_id parametrization.
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/distributed.hpp"
#include "gigalearn_cuda/models.hpp"

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <cmath>
#include <iostream>
#include <memory>

using namespace gigalearn_cuda;

namespace {
int g_failures = 0;
#define T_CHECK(cond)                                                                   \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ << " : " #cond  \
                      << "\n";                                                          \
            ++g_failures;                                                               \
        }                                                                               \
    } while (false)

std::unique_ptr<Model> make_model(const char* name, int64_t in, int64_t out, int64_t hidden,
                                  int layers, bool ln, torch::Device dev) {
    ModelConfig cfg;
    cfg.layer_sizes.assign(static_cast<std::size_t>(layers), hidden);
    cfg.add_layer_norm = ln;
    cfg.num_inputs = in;
    cfg.num_outputs = out;
    return std::make_unique<Model>(name, cfg, dev);
}
}  // namespace

int main() {
    try {
        int count = 0;
        GIGALEARN_CUDA_CHECK(cudaGetDeviceCount(&count));
        T_CHECK(count >= 1);
        GIGALEARN_CUDA_CHECK(cudaSetDevice(0));
        const torch::Device dev(torch::kCUDA, 0);

        // Default 256x256 vs 512 + layer norm, 3 layers, 1024.
        auto base = make_model("base", 107, 90, 256, 2, false, dev);
        auto big = make_model("big", 107, 90, 512, 2, true, dev);
        auto huge = make_model("huge", 107, 90, 1024, 3, true, dev);
        T_CHECK(base->param_count() < big->param_count());
        T_CHECK(big->param_count() < huge->param_count());
        // Layer norm adds 2*hidden params per hidden layer.
        auto big_nl = make_model("big_nl", 107, 90, 512, 2, false, dev);
        T_CHECK(big->param_count() == big_nl->param_count() + 2ULL * 512ULL * 2ULL);

        auto x = torch::randn({32, 107}, torch::TensorOptions().device(dev));
        for (Model* m : {base.get(), big.get(), huge.get()}) {
            auto y = m->forward(x);
            T_CHECK(y.size(0) == 32 && y.size(1) == 90);
            T_CHECK(torch::isfinite(y).all().item<bool>());
            T_CHECK(y.device().index() == 0);
        }

        // Checkpoint round trip of the big net (hidden 512 + LN).
        const auto dir = std::filesystem::temp_directory_path() / "gigalearn_p4_ckpt";
        std::filesystem::create_directories(dir);
        big->save(dir);
        auto big2 = make_model("big", 107, 90, 512, 2, true, dev);
        big2->load(dir);
        auto y1 = big->forward(x);
        auto y2 = big2->forward(x);
        T_CHECK((y1 - y2).abs().max().item<float>() < 1e-5f);
        std::filesystem::remove_all(dir);

        // Distributed: single GPU no-op.
        cudaStream_t stream = nullptr;
        GIGALEARN_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        {
            ModelSet set;
            set.add(make_model("policy", 107, 90, 256, 2, false, dev));
            DistributedContext ctx(DistributedConfig{});
            T_CHECK(!ctx.is_distributed());
            T_CHECK(ctx.rank() == 0 && ctx.world_size() == 1 && ctx.local_rank() == 0);
            const auto params = set.all_parameters();
            auto before = params[0].clone();
            ctx.broadcast_models(set, stream);
            ctx.allreduce_gradients(params, stream);
            ctx.barrier(stream);
            GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));
            T_CHECK((params[0] - before).abs().max().item<float>() == 0.0f);
            ctx.shutdown(stream);
        }
        GIGALEARN_CUDA_CHECK(cudaStreamDestroy(stream));

        // normalize_cuda_device fills the current index and keeps explicit ones.
        GIGALEARN_CUDA_CHECK(cudaSetDevice(0));
        T_CHECK(normalize_cuda_device(torch::Device(torch::kCUDA)).index() == 0);
        T_CHECK(normalize_cuda_device(torch::Device(torch::kCUDA, 0)).index() == 0);
        if (count >= 2) {
            auto m1 = make_model("d1", 16, 4, 64, 2, false, torch::Device(torch::kCUDA, 1));
            T_CHECK(m1->device().index() == 1);
        }
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 2;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "phase4 torch tests passed\n";
    return 0;
}
