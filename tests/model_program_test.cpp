// SPDX-License-Identifier: MIT
#include <neuralnet.cpp/model_program.hpp>
#include <exstl/error_macros.hpp>
#include <array>

int main()
{
#ifdef NN_TEST_GPU
    auto engine = nn::create_gpu_engine(nullptr);
    if (!engine) return 77;
#else
    auto engine = nn::create_cpu_engine();
#endif
    {
        auto probe = std::make_shared<nn::ModelRecorder>();
        auto x = probe->create_tensor(1, 1);
        EX_UNWRAP(probe->begin(x, {}, {}));
        auto alias = x;
        constexpr std::array<float, 1> data{17};
        EX_UNWRAP(probe->write(alias, std::span<const float>(data)));
        if (probe->clone(x)) return 13;
    }
    auto capture = std::make_shared<nn::ModelRecorder>();
    auto ids = capture->create_tensor(3, 1);
    auto table = capture->create_tensor(3, 2);
    auto grad = capture->create_tensor(3, 2);
    const nn::TensorRef params[]{table}, grads[]{grad};
    EX_UNWRAP(capture->begin(ids, params, grads));
    if (capture->slice_rows(table, 0, 1)) return 1;
    if (capture->clone(capture->create_tensor(1, 1))) return 2;
    auto logits = EX_UNWRAP(capture->gather_rows(table, ids));
    auto saved = EX_UNWRAP(capture->clone(ids));
    auto upstream = EX_UNWRAP(capture->split(logits));
    EX_UNWRAP(capture->scatter_add_rows(grad, saved, upstream));
    auto dx = capture->create_tensor(3, 1, nn::Precision::F32, nn::InitSpec::zero());
    auto plan = EX_UNWRAP(capture->seal(dx));
    if (plan->saved_slots().size() != 1 || plan->scatter_count() != 1) return 3;
    capture.reset();

    constexpr std::array<float, 6> weights{1, 2, 3, 4, 5, 6};
    constexpr std::array<float, 3> repeated{1, 1, 0};
    auto w = EX_UNWRAP(nn::upload_span(*engine, 3, 2, nn::Precision::F32, weights));
    auto idx = EX_UNWRAP(nn::upload_span(*engine, 3, 1, nn::Precision::F32, repeated));
    auto g = EX_UNWRAP(engine->clone(w));
    nn::Tensor bindings[]{idx, w, g};
    if (nn::ModelFrame::bind(plan, *engine, {bindings, 2})) return 4;
    nn::Tensor alias[]{idx, w, w};
    if (nn::ModelFrame::bind(plan, *engine, alias)) return 5;
    auto invalid = EX_UNWRAP(nn::ModelFrame::bind(plan, *engine, bindings));
    if (!invalid.forward() || invalid.backward(g)) return 11;
    auto wrong_shape = EX_UNWRAP(nn::ModelFrame::bind(plan, *engine, bindings));
    if (!wrong_shape.forward() || wrong_shape.backward(idx)) return 12;
    auto frame = EX_UNWRAP(nn::ModelFrame::bind(plan, *engine, bindings));
    if (frame.backward(w)) return 6;
    EX_UNWRAP(engine->begin_batch());
    auto out = EX_UNWRAP(frame.forward());
    if (engine->device() == nn::Device::GPU && !engine->batch_active()) return 14;
    EX_UNWRAP(engine->end_batch());
    if (EX_UNWRAP(nn::download_vector(*engine, out)) != std::vector<float>{3, 4, 3, 4, 1, 2})
        return 7;
    auto upstream_real = EX_UNWRAP(engine->clone(w));
    if (EX_UNWRAP(frame.backward(upstream_real)).rows() != 3) return 10;
    if (frame.backward(w)) return 8;
    if (EX_UNWRAP(nn::download_vector(*engine, g)) != std::vector<float>{6, 8, 7, 10, 5, 6})
        return 9;
    return 0;
}
