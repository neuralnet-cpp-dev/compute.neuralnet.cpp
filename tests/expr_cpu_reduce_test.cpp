// Non-aligned row reductions exercised through the public CPU DSL.
// Regression: the prebound reduction's conditional pointer read and i/cols
// indexing must not be folded into a single row index for all SIMD lanes.
#include <neuralnet.cpp/compute_engine.hpp>
#include <neuralnet.cpp/expr_dsl.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace {
bool check_shape(nn::ComputeEngine& engine, std::size_t rows, std::size_t cols)
{
    using namespace nn;
    using namespace nn::dsl;
    Matrix g(rows, cols), y(rows, cols), r(rows, 1);
    std::vector<Scalar> expected(rows * cols);
    std::vector<Scalar> expected_broadcast(rows * cols);
    // Small integral values keep both reduction and subtraction exact.
    // Independent nested loops, not the DSL or its flattening logic.
    for (std::size_t row = 0; row < rows; ++row)
    {
        const auto v = static_cast<Scalar>(row % 127 + 1);
        r.span()[row] = v;
        Scalar sum = 0;
        for (std::size_t col = 0; col < cols; ++col)
        {
            const auto i = row * cols + col;
            g.span()[i] = static_cast<Scalar>((row + col) % 17 + 1);
            y.span()[i] = col == 0 ? v : Scalar{0};
            sum += y.span()[i] * g.span()[i];
        }
        for (std::size_t col = 0; col < cols; ++col)
        {
            const auto i = row * cols + col;
            expected[i] = g.span()[i] - sum;
            expected_broadcast[i] = g.span()[i] - v;
        }
    }
    auto gt = engine.from_matrix(g, Precision::F32);
    auto yt = engine.from_matrix(y, Precision::F32);
    auto rt = engine.from_matrix(r, Precision::F32);
    if (!gt || !yt || !rt) return false;

    auto result = compute(engine, leaf(*gt) - row_reduce_sum(leaf(*yt) * leaf(*gt)),
                          rows, cols, Precision::F32);
    if (!result) return false;
    auto out = engine.to_matrix(*result);
    if (!out) return false;
    auto verify = [&](const Matrix& m, const std::vector<Scalar>& reference, const char* path) {
        for (std::size_t i = 0; i < reference.size(); ++i)
        {
            if (m.span()[i] != reference[i])
            {
                std::printf("FAIL %s %zux%zu [%zu]: got %g expected %g\n",
                            path, rows, cols, i, static_cast<double>(m.span()[i]),
                            static_cast<double>(reference[i]));
                return false;
            }
        }
        return true;
    };
    bool ok = verify(*out, expected, "compute");
    // Destination-passing map hits the same evaluator, with aliasing to input.
    auto in_place = compute_into(engine, leaf(*gt) - row_broadcast(*rt), *gt);
    if (!in_place) return false;
    auto into_out = engine.to_matrix(*gt);
    if (!into_out) return false;
    return verify(*into_out, expected_broadcast, "compute_into") && ok;
}
} // namespace

int main()
{
    auto engine = nn::create_cpu_engine();
    if (!engine) return 1;
    // Include the original 16x4 repro, aligned control, uneven widths and
    // more than 131072 elements to reach the parallel chunked evaluator.
    constexpr std::array<std::pair<std::size_t, std::size_t>, 10> shapes{{
        {16, 4}, {17, 3}, {19, 7}, {33, 9}, {21, 15}, {16, 16},
        {13, 17}, {11, 31}, {32769, 5}, {8193, 17}
    }};
    bool ok = true;
    for (const auto& [rows, cols] : shapes)
        ok = check_shape(*engine, rows, cols) && ok;
    if (ok) std::printf("PASS: %zu CPU DSL reduction/broadcast shapes\n", shapes.size());
    return ok ? 0 : 1;
}
