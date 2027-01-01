// SPDX-License-Identifier: MIT
#include <neuralnet.cpp/model_program.hpp>
#include <neuralnet.cpp/expr_dsl.hpp>
#include <exstl/error_macros.hpp>
#include <array>
#include <cstdio>
#include <string>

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
    // Compile a mutable region once. The second replay must use the new
    // coefficient, existing destination and a different input allocation.
    {
        auto rec = std::make_shared<nn::ModelRecorder>();
        auto a = rec->create_tensor(2, 1);
        auto b = rec->create_tensor(2, 1);
        auto c = rec->create_tensor(2, 1);
        const nn::Tensor writable[]{b,c};
        EX_UNWRAP(rec->begin_kernel({&a, 1}, writable, 2));
        auto view = EX_UNWRAP(rec->reshape(a, 1, 2));
        auto column = EX_UNWRAP(rec->reshape(view, 2, 1));
        nn::ComputeEngine& recorder = *rec;
        EX_UNWRAP(recorder.begin_expr());
        if (recorder.begin_expr()) return 20;
        EX_UNWRAP(nn::dsl::compute_into(*rec, nn::dsl::leaf(b) * nn::dsl::rparam(rec->argument(0)) +
                                               nn::dsl::leaf(column) * nn::dsl::rparam(rec->argument(1)), b));
        EX_UNWRAP(rec->end_expr());
        EX_UNWRAP(rec->zero(c));
        auto kernel = EX_UNWRAP(rec->seal_kernel({&b, 1}));
        rec.reset();
        constexpr std::array<float, 2> numbers{2, 3};
        auto input = EX_UNWRAP(nn::upload_span(*engine, 2, 1, nn::Precision::F32, numbers));
        auto state = EX_UNWRAP(engine->clone(input));
        auto scratch = EX_UNWRAP(engine->clone(input));
        nn::Tensor slots[]{input, state, scratch};
        if (nn::ModelFrame::bind(kernel, *engine, slots)) return 21;
        for (int step = 0; step < 2; ++step)
        {
            const nn::Scalar args[]{1.f, 1.f + step};
            auto frame = EX_UNWRAP(nn::ModelFrame::bind(kernel, *engine, slots, args));
            if (frame.forward()) return 22;
            auto result = EX_UNWRAP(frame.execute());
            if (result.size() != 1 || !result[0].same_storage(state) || frame.execute()) return 23;
            slots[0] = EX_UNWRAP(engine->clone(state));
        }
        if (EX_UNWRAP(nn::download_vector(*engine, state)) != std::vector<float>{12, 18}) return 24;
        if (EX_UNWRAP(nn::download_vector(*engine, scratch)) != std::vector<float>{0, 0}) return 25;
    }
    auto twice = [](nn::ComputeEngine& e, const nn::Tensor& t)
    {
        return EX_UNWRAP(nn::dsl::compute(e, nn::dsl::leaf(t) + nn::dsl::leaf(t), 2, 1));
    };
    // A duplicate input is still live during the consumer. Only the next
    // expression may take its storage. Keep the first result across replays.
    using Scratch = nn::ModelProgram::Scratch;
    for (auto policy : {Scratch::Separate, Scratch::Reuse, Scratch::FrameLocal})
    {
        auto rec = std::make_shared<nn::ModelRecorder>(policy);
        auto x = rec->create_tensor(2, 1);
        EX_UNWRAP(rec->begin_kernel({&x, 1}, {}, 0));
        auto a = twice(*rec, x);
        auto b = twice(*rec, a);
        auto c = twice(*rec, b);
        auto d = twice(*rec, c);
        auto out = twice(*rec, d);
        auto kernel = EX_UNWRAP(rec->seal_kernel({&out, 1}));
        const auto& memory = kernel->workspace();
        const auto expected = policy == Scratch::Separate ? 0u : 2u;
        const auto stable = policy == Scratch::FrameLocal ? 2u : 0u;
        if (memory.frame_slots != stable || memory.frame_bytes != stable * 8) return 33;
        if (memory.reuses != expected || memory.reused_bytes != expected * 8 ||
            memory.peak_live_bytes != 16) return 26;

        constexpr std::array<float, 2> numbers{1, 3};
        auto input = EX_UNWRAP(nn::upload_span(*engine, 2, 1, nn::Precision::F32, numbers));
        nn::Tensor old;
        for (int step = 0; step < 12; ++step)
        {
            auto frame = EX_UNWRAP(nn::ModelFrame::bind(kernel, *engine, {&input, 1}));
            auto result = EX_UNWRAP(frame.execute());
            if (result[0].same_storage(input)) return 27;
            // Synchronous readback outside a batch does not necessarily retire
            // the backend's frame records. Drain them through the batch path.
            if (policy == Scratch::FrameLocal)
            {
                EX_UNWRAP(engine->begin_batch());
                (void)EX_UNWRAP(nn::download_vector(*engine, result[0]));
                EX_UNWRAP(engine->end_batch());
            }
            if (step == 0) old = result[0];
            input = std::move(result[0]);
        }
        if (EX_UNWRAP(nn::download_vector(*engine, old)) != std::vector<float>{32, 96}) return 28;
        constexpr float scale = 0x1p60f;
        if (EX_UNWRAP(nn::download_vector(*engine, input)) != std::vector<float>{scale, 3 * scale})
            return 29;
#ifdef NN_TEST_GPU
        if (policy == Scratch::FrameLocal)
        {
            {
                const std::string st = engine->pool_stats();
                // D05: the host-side wait/reap counters must have an exit at all.
                if (st.find("frames{fences=") == std::string::npos ||
                    st.find("allocations=2 hits=22 busy=") == std::string::npos)
                {
                    std::fprintf(stderr, "[scratch0] %s\n", st.c_str());
                    return 34;
                }
            }
            // The second execution cannot claim the same slots before submission.
            EX_UNWRAP(engine->begin_batch());
            for (int i = 0; i < 2; ++i)
            {
                auto frame = EX_UNWRAP(nn::ModelFrame::bind(kernel, *engine, {&input, 1}));
                auto output = EX_UNWRAP(frame.execute());
                input = std::move(output.front());
            }
            EX_UNWRAP(engine->end_batch());
            {
                const std::string st = engine->pool_stats();
                if (st.find("allocations=2 hits=24 busy=") == std::string::npos)
                {
                    std::fprintf(stderr, "[scratch1] %s\n", st.c_str());
                    return 35;
                }
                // Two executions inside one batch cannot both claim the slots: the
                // first one's frame is still in flight, so the busy-slot fallback
                // must have fired and been counted. A zero here means the fallback
                // is silent again.
                if (st.find("busy=0}") != std::string::npos)
                {
                    std::fprintf(stderr, "[scratch1-busy] %s\n", st.c_str());
                    return 42;
                }
                // The ring has been cycled many times by now, so the fence poll
                // counter cannot still read zero: a zero means polling is silent.
                if (st.find("frames{fences=0 ") != std::string::npos)
                {
                    std::fprintf(stderr, "[scratch1-fence] %s\n", st.c_str());
                    return 43;
                }
            }
            // Coverage matrix: a second program of identical layout must not
            // alias the first one's slots. The slot key is the program
            // instance (a weak ownership handle), not the shape - two models of
            // the same size are different slot owners.
            {
                auto rec2 = std::make_shared<nn::ModelRecorder>(Scratch::FrameLocal);
                auto seed2 = rec2->create_tensor(2, 1);
                EX_UNWRAP(rec2->begin_kernel({&seed2, 1}, {}, 0));
                auto a2 = twice(*rec2, seed2);
                auto b2 = twice(*rec2, a2);
                auto sealed2 = rec2->seal_kernel({&b2, 1});
                if (!sealed2) return 44;
                auto kernel2 = *sealed2;
                auto input2 =
                    EX_UNWRAP(nn::upload_span(*engine, 2, 1, nn::Precision::F32, numbers));
                auto frame2 = EX_UNWRAP(nn::ModelFrame::bind(kernel2, *engine, {&input2, 1}));
                (void)EX_UNWRAP(frame2.execute());
                const std::string two = engine->pool_stats();
                if (two.find("scratch{plans=2 ") == std::string::npos)
                {
                    std::fprintf(stderr, "[scratch2-plans] %s\n", two.c_str());
                    return 45;
                }
            }
            if (EX_UNWRAP(nn::download_vector(*engine, input))[0] != 0x1p70f) return 36;
            kernel.reset();
            EX_UNWRAP(engine->release_idle_pool_blocks());
            if (engine->pool_stats().find("scratch{plans=0 ") == std::string::npos) return 37;
        }
#endif
    }
    // An escaping view keeps the old data alive even after its parent dies.
    {
        auto rec = std::make_shared<nn::ModelRecorder>();
        auto x = rec->create_tensor(2, 1);
        EX_UNWRAP(rec->begin_kernel({&x, 1}, {}, 0));
        auto a = twice(*rec, x);
        auto view = EX_UNWRAP(rec->reshape(a, 1, 2));
        auto b = twice(*rec, x);
        auto c = twice(*rec, b);
        auto d = twice(*rec, c);
        const nn::Tensor outputs[]{view, d};
        auto kernel = EX_UNWRAP(rec->seal_kernel(outputs));
        if (kernel->workspace().reuses) return 30;
        constexpr std::array<float, 2> numbers{1, 3};
        auto input = EX_UNWRAP(nn::upload_span(*engine, 2, 1, nn::Precision::F32, numbers));
        auto frame = EX_UNWRAP(nn::ModelFrame::bind(kernel, *engine, {&input, 1}));
        auto result = EX_UNWRAP(frame.execute());
        if (EX_UNWRAP(nn::download_vector(*engine, result[0])) != std::vector<float>{2, 6}) return 31;
        if (EX_UNWRAP(nn::download_vector(*engine, result[1])) != std::vector<float>{8, 24}) return 32;
    }
    // Two reuse chains alternate. Only the chain ending in a saved activation
    // must be private to this invocation, even when it started much earlier.
    {
        auto rec = std::make_shared<nn::ModelRecorder>(Scratch::FrameLocal);
        auto x = rec->create_tensor(2, 1);
        EX_UNWRAP(rec->begin(x, {}, {}));
        auto a = twice(*rec, x);
        auto b = twice(*rec, a);
        auto c = twice(*rec, b);
        auto d = twice(*rec, c);
        auto saved = twice(*rec, d);
        auto logits = twice(*rec, saved);
        auto grad = EX_UNWRAP(rec->split(logits));
        auto dx = EX_UNWRAP(nn::dsl::compute(*rec, nn::dsl::leaf(saved) + nn::dsl::leaf(grad), 2, 1));
        auto graph = EX_UNWRAP(rec->seal(dx));
        if (graph->workspace().frame_slots != 1 || graph->workspace().reuses != 3) return 38;
        constexpr std::array<float, 2> numbers{1, 3};
        auto input = EX_UNWRAP(nn::upload_span(*engine, 2, 1, nn::Precision::F32, numbers));
        auto first = EX_UNWRAP(nn::ModelFrame::bind(graph, *engine, {&input, 1}));
        auto output = EX_UNWRAP(first.forward());
        for (int i = 0; i < 8; ++i)
        {
            auto next = EX_UNWRAP(nn::ModelFrame::bind(graph, *engine, {&output, 1}));
            (void)EX_UNWRAP(next.forward());
        }
        auto result = EX_UNWRAP(first.backward(output));
        if (EX_UNWRAP(nn::download_vector(*engine, result)) != std::vector<float>{96, 288}) return 39;
    }
    auto capture = std::make_shared<nn::ModelRecorder>();
    auto ids = capture->create_tensor(3, 1);
    auto table = capture->create_tensor(3, 2);
    auto grad = capture->create_tensor(3, 2);
    const nn::TensorRef params[]{table}, grads[]{grad};
    EX_UNWRAP(capture->begin(ids, params, grads));
    // Slicing a parameter is a supported capture op (Op::Slice): the plan keeps
    // the interval and every frame re-checks the result shape like any other
    // producer. What must fail is an op on a tensor the recorder never
    // classified - that is what the clone line below pins down.
    if (!capture->slice_rows(table, 0, 1)) return 1;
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
    // Two contributions to the same row in different workgroups. Adding
    // the small value to the existing gradient first would round it away.
    constexpr std::size_t width = 257;
    std::array<float, width> initial;
    initial.fill(1.f);
    std::array<float, 3 * width> contributions{};
    for (std::size_t i = 0; i < width; ++i)
    {
        contributions[i] = -1.f;
        contributions[2 * width + i] = 0x1p-25f;
    }
    constexpr std::array<float, 3> rows{0, 1, 0};
    auto dst = EX_UNWRAP(nn::upload_span(*engine, 1, width, nn::Precision::F32, initial));
    auto indices = EX_UNWRAP(nn::upload_span(*engine, 3, 1, nn::Precision::F32, rows));
    auto values = EX_UNWRAP(nn::upload_span(*engine, 3, width, nn::Precision::F32, contributions));
    EX_UNWRAP(engine->scatter_add_rows(dst, indices, values));
    if (EX_UNWRAP(nn::download_vector(*engine, dst)) != std::vector<float>(width, 0x1p-25f))
        return 40;
    return 0;
}
