// SPDX-License-Identifier: MIT
#pragma once
#include "compute_engine.hpp"

namespace nn
{
// Optional host bridges for detached capture. A stream repeats each row the
// specified number of times. The caller supplies fresh data on every replay.
struct ProgramInputs
{
    virtual ~ProgramInputs() = default;
    virtual exstl::Result<Tensor> stream(std::size_t rows, std::size_t copies,
                                         std::size_t cols) = 0;
    virtual exstl::Result<Tensor> literal(std::size_t rows, std::size_t cols,
                                          std::span<const Scalar> values) = 0;
};
} // namespace nn
