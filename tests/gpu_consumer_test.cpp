// ═══════════════════════════════════════════════════════════════════════════
//  gpu_consumer_test.cpp — GPU 引擎消费方验证（只 include 抽象层 MIT + 链 libnn-gpu.so）
// ═══════════════════════════════════════════════════════════════════════════
#include <neuralnet.cpp/compute_engine.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace nn;

int main()
{
    auto e = create_gpu_engine(nullptr);
    if (!e)
    {
        // 无可用 Vulkan 设备：退出 77，由 CTest 记录为跳过。
        std::printf("SKIP: create_gpu_engine 返回 nullptr：%s\n",
                    last_error() ? last_error() : "(无错误信息)");
        return 77;
    }
    std::printf("gpu engine: %s\n", e->describe().text().c_str());

    Matrix mA(2, 3), mB(3, 2);
    const float Ad[6] = {1, 2, 3, 4, 5, 6};
    const float Bd[6] = {7, 8, 9, 10, 11, 12};
    std::memcpy(mA.span().data(), Ad, 6 * sizeof(float));
    std::memcpy(mB.span().data(), Bd, 6 * sizeof(float));
    auto rA = e->from_matrix(mA, Precision::F32);
    auto rB = e->from_matrix(mB, Precision::F32);
    if (!rA.has_value() || !rB.has_value()) { std::printf("FAIL from_matrix: %s\n", last_error()); return 1; }
    Tensor A = *rA, B = *rB;
    std::printf("A: valid=%d gpu=%d prec=%d shape=%zux%zu\n", A.valid(), A.is_gpu(),
                (int)A.precision(), A.rows(), A.cols());
    auto begin = e->begin_batch();
    if (!begin) { std::printf("FAIL begin_batch: %s\n", begin.error().message.c_str()); return 1; }
    auto rC = e->matmul(A, B, false, false, Precision::F32);
    auto end = e->end_batch();
    if (!end) { std::printf("FAIL end_batch: %s\n", end.error().message.c_str()); return 1; }
    if (!rC.has_value()) { std::printf("FAIL matmul: %s\n", rC.error().message.c_str()); return 1; }
    auto rCm = e->to_matrix(*rC);
    if (!rCm.has_value()) { std::printf("FAIL to_matrix: %s\n", last_error()); return 1; }
    const float expC[4] = {58, 64, 139, 154};
    bool ok = true;
    for (int i = 0; i < 4; ++i)
        if (std::fabs(rCm->span().data()[i] - expC[i]) > 1e-3f)
        { ok = false; std::printf("  C[%d]=%f exp %f\n", i, rCm->span().data()[i], expC[i]); }
    if (!ok) { std::printf("FAIL matmul values\n"); return 1; }
    std::printf("GPU matmul PASS (C=[58,64,139,154])\n");
    // Reshaping shares the buffer, but the backend must consume the new dimensions.
    for (const auto precision : {Precision::F32, Precision::F16})
    {
        auto source = e->from_matrix(mA, precision);
        if (!source) return 1;
        auto view = e->reshape(*source, 3, 2);
        if (!view || view->storage_id() != source->storage_id() || view->same_storage(*source))
            return 1;
        auto restored = e->reshape(*view, 2, 3);
        if (!restored || !restored->same_storage(*source)) return 1;
        auto product = e->matmul(*source, *view, false, false, precision);
        if (!product) return 1;
        auto values = download_vector(*e, *product);
        if (!values || *values != std::vector<float>{22, 28, 49, 64}) return 1;
        auto copy = e->to_matrix(*view);
        if (!copy || copy->rows() != 3 || copy->cols() != 2) return 1;
    }
    return 0;
}
