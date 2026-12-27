// SPDX-License-Identifier: MIT
#pragma once

#include "core_config.hpp"

// 整步清单只记录成功运行的元数据，不持有 Tensor，不读回数据。
// 与 Chrome trace 共用帧栈、跨 DLL 路由和输出顺序。默认构建连参数也不求值。
#if NN_PROBES_ENABLED
#include "core_profile.hpp"
#include "core_env.hpp"
#include "compute_tensor.hpp"
#include "expr_spec.hpp"

#include <bit>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

namespace nn::detail::step_trace
{
[[nodiscard]] inline bool enabled()
{
    static const bool active = !prof::g_trace_path.empty() && probe_flag_raw("NN_STEP_TRACE");
    return active;
}

// 时间线里只保留一次进程内可比的存储标记。分析端按每次新分配重新编号，
// 不能把分配器复用地址当成跨生命周期的别名。
inline void append_tensor(std::string& s, char mode, const Tensor& t)
{
    s += ' ';
    s += mode;
    s += std::to_string(t.storage_id()) + ":" + std::to_string(t.rows()) + "x" +
         std::to_string(t.cols()) + ":" + std::string(precision_name(t.precision()));
}

struct Writes
{
    std::span<const Tensor> values;
    explicit Writes(const Tensor& t) : values(&t, 1) {}
    explicit Writes(std::span<Tensor> ts) : values(ts) {}
};

inline void append(std::string& s, const Tensor& t)
{ append_tensor(s, 'r', t); }
inline void append(std::string& s, std::span<const Tensor> ts)
{
    for (const auto& t : ts)
        append(s, t);
}
inline void append(std::string& s, Writes ts)
{
    for (const auto& t : ts.values)
        append_tensor(s, 'w', t);
}
inline void append_matmul(std::string& s, const MatmulSpec& mm)
{
    s += " mm=" + std::to_string(mm.a_input) + "," + std::to_string(mm.b_input) + "," +
         std::to_string(mm.transA) + "," + std::to_string(mm.transB) + "," + std::to_string(mm.k) +
         "," + std::to_string(mm.batch);
}
inline void append(std::string& s, const ExprSpec& spec)
{
    s += " key=" + expr_spec_key(spec);
    for (const auto& view : spec.views)
        s += " view=" + std::to_string(view.kind) + "," + std::to_string(view.param) + "," +
             std::to_string(view.param2) + "," + std::to_string(view.negate_first_half);
    if (spec.matmul) append_matmul(s, *spec.matmul);
    if (spec.fold)
    {
        s += " fold=" + std::to_string(spec.fold->k) + "," +
             std::to_string(spec.fold->vec_state_len);
        if (spec.fold->matmul) append_matmul(s, *spec.fold->matmul);
        if (spec.fold->matmul_b) append_matmul(s, *spec.fold->matmul_b);
    }
    for (Scalar value : spec.rparams)
        s += " rp=" + std::to_string(std::bit_cast<std::uint32_t>(value));
}
template <class T> inline void append(std::string& s, T value)
{
    if constexpr (std::is_same_v<T, Scalar>)
        s += " f=" + std::to_string(std::bit_cast<std::uint32_t>(value));
    else s += " i=" + std::to_string(value);
}

inline void emit(const char* name, const std::string& args)
{
    const auto* label = prof::interned_detail(args, nullptr, name, prof::current_stage());
    prof::detail::trace_event(label, "nn.step", prof::detail::now_ns() / 1000, 0);
}

template <class... Args> inline void note(const char* name, const Args&... args)
{
    std::string data;
    (append(data, args), ...);
    emit(name, data);
}

template <class... Args>
[[nodiscard]] inline exstl::Result<Tensor> output(const char* name, exstl::Result<Tensor> result,
                                                  const Args&... args)
{
    if (result && enabled())
    {
        std::string data;
        (append(data, args), ...);
        append_tensor(data, 'o', *result);
        emit(name, data);
    }
    return result;
}
} // namespace nn::detail::step_trace

#define NN_STEP_NOTE(...)                                                                     \
    do                                                                                        \
    {                                                                                         \
        if (::nn::detail::step_trace::enabled()) ::nn::detail::step_trace::note(__VA_ARGS__); \
    } while (false)
#define NN_STEP_OUTPUT(...) ::nn::detail::step_trace::output(__VA_ARGS__)
#define NN_STEP_WRITE(x) ::nn::detail::step_trace::Writes(x)
#else
#define NN_STEP_NOTE(...) ((void)0)
#define NN_STEP_OUTPUT(name, expr, ...) (expr)
#endif
