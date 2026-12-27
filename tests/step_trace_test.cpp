// SPDX-License-Identifier: MIT
// Consumer test: only the abstraction, the engine factory and the public trace file.
#include <neuralnet.cpp/compute_engine.hpp>
#include <exstl/error_macros.hpp>

#include <array>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

int main()
{
#ifdef NN_TEST_GPU
    auto engine = nn::create_gpu_engine(nullptr);
    if (!engine) return 77;
#else
    auto engine = nn::create_cpu_engine();
#endif
    constexpr std::array<float, 6> values{1, 2, 3, 4, 5, 6};
    auto a = EX_UNWRAP(nn::upload_span(*engine, 2, 3, nn::Precision::F32, values));
    EX_UNWRAP(engine->begin_batch());
    auto view = EX_UNWRAP(engine->reshape(a, 3, 2));
    auto product = EX_UNWRAP(engine->matmul(a, view));
    EX_UNWRAP(engine->scale_inplace(product, 2));
    EX_UNWRAP(engine->end_batch());
    const auto data = EX_UNWRAP(nn::download_vector(*engine, product));
    if (data != std::vector<float>{44, 56, 98, 128}) return 1;
    nn::prof::dump(stderr);
    std::ifstream file(nn::prof::g_trace_path);
    const std::string trace{std::istreambuf_iterator<char>{file}, {}};
    const auto x = std::to_string(a.storage_id()) + ":2x3:f32";
    const auto y = std::to_string(view.storage_id()) + ":3x2:f32";
    const auto z = std::to_string(product.storage_id()) + ":2x2:f32";
    const auto upload = trace.find("w" + x + " i=1@write");
    const auto reshape = trace.find("r" + x + " o" + y + "@reshape");
    const auto mm = trace.find("r" + x + " r" + y + " i=0 i=0 o" + z + "@matmul");
    const auto scale = trace.find("r" + z + " w" + z + " f=1073741824@scale_inplace");
    if (!(upload < reshape && reshape < mm && mm < scale && scale != std::string::npos)) return 2;
    if (!trace.contains("r" + z + "@to_matrix")) return 3;
#ifdef NN_TEST_GPU
    const auto copy = trace.find("w" + x + " i=1@copy_from");
    if (!(upload < copy && copy < reshape)) return 6;
    if (a.storage_id() != view.storage_id() || !trace.contains("@dispatch") ||
        !trace.contains("@device_alloc"))
        return 4;
#else
    if (a.storage_id() == view.storage_id() || trace.contains("@dispatch")) return 5;
#endif
    return 0;
}
