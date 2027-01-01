// SPDX-License-Identifier: MIT
#pragma once
// ── 归约链识别：把"普通 dsl 表达式写的稳定 logsumexp"认出来 ──────────────────
//
// 目的（42 号 D03）：在线（单趟）归约形式必须是**从用户写的普通表达式自动得出**
// 的降低产物，不能按形状/层名/文件名建表。本头只做"识别 + 降低到通用 FoldSpec"
// 这一件事：
//   chain[0]  m = max_axis(x)
//   chain[1]  s = sum_axis(exp(x − broadcast(m)))
//   chain[2]  lse = m + log(s)
// 识别判据全部来自**原语级代数律**：三条 spec 的归约种类必须同轴、中间那条必须
// 是"指数 / 平移 / 求和"的组合、最后一条必须是 log 再相加。不看任何名字与尺寸。
//
// 注意两件事：
//   · K（归约长度）是运行期量、不进结构 key，所以识别入口要求调用方传入 K；
//   · 本头**不接入**默认执行路径：默认路径仍是普通两遍表达式，识别结果目前只供
//     验收与后续融合 pass 使用（D03 的接线属于单独一步）。
#include <cstdint>
#include <optional>
#include <span>

#include "expr_fold.hpp"
#include "expr_spec.hpp"

namespace nn::expr
{

// 归约轴：Rows = 每行独立归约（(rows,K) 直读），Cols = 每列独立归约（(K,cols) 存储）。
enum class ReduceAxis : std::uint8_t
{
    Rows,
    Cols
};

struct StableLseMatch
{
    ReduceAxis axis = ReduceAxis::Rows;
    // 被合并的 spec 条数（固定 3；留字段是为了将来允许"缺省 finalize"的变体时可比）。
    std::size_t merged_specs = 3;
};

namespace detail
{
[[nodiscard]] inline bool is_max_of(ExprOp op, ReduceAxis axis) noexcept
{
    return axis == ReduceAxis::Rows ? op == ExprOp::RowMax : op == ExprOp::ColMax;
}

[[nodiscard]] inline bool is_sum_of(ExprOp op, ReduceAxis axis) noexcept
{
    return axis == ReduceAxis::Rows ? op == ExprOp::RowSum : op == ExprOp::ColSum;
}

[[nodiscard]] inline bool has_op(const ExprSpec& s, ExprOp op) noexcept
{
    for (const ExprInstr& i : s.instrs)
        if (static_cast<ExprOp>(i.op) == op) return true;
    return false;
}

[[nodiscard]] inline std::size_t count_op(const ExprSpec& s, ExprOp op) noexcept
{
    std::size_t n = 0;
    for (const ExprInstr& i : s.instrs)
        if (static_cast<ExprOp>(i.op) == op) ++n;
    return n;
}
} // namespace detail

// ── 结构匹配 ──────────────────────────────────────────────────────────────
// 只做保守匹配：任何一条不满足就返回 nullopt（宁可不识别，也不误合并）。
[[nodiscard]] inline std::optional<StableLseMatch> match_stable_lse(std::span<const ExprSpec> chain)
{
    if (chain.size() != 3) return std::nullopt;
    const ExprSpec& max_spec = chain[0];
    const ExprSpec& shift_spec = chain[1];
    const ExprSpec& final_spec = chain[2];

    // 折叠段本身不参与识别（已经是降低产物，不做二次降低）。
    for (const ExprSpec* s : {&max_spec, &shift_spec, &final_spec})
        if (s->fold || !s->extras.empty()) return std::nullopt;

    // [0] 纯 max 归约：一条指令、一个输入。
    if (max_spec.instrs.size() != 1 || max_spec.views.size() != 1) return std::nullopt;
    const auto max_op = static_cast<ExprOp>(max_spec.instrs.front().op);
    ReduceAxis axis;
    if (max_op == ExprOp::RowMax) axis = ReduceAxis::Rows;
    else if (max_op == ExprOp::ColMax) axis = ReduceAxis::Cols;
    else return std::nullopt;

    // [1] 移位指数求和：必须有且只有一个同轴归约、一个 exp、一个 sub，输入两个
    //     （原张量 + 已广播的 max）。
    if (shift_spec.views.size() != 2) return std::nullopt;
    if (detail::count_op(shift_spec, ExprOp::Exp) != 1) return std::nullopt;
    if (!detail::has_op(shift_spec, ExprOp::Sub)) return std::nullopt;
    if (false) return std::nullopt;
    const std::size_t sums = detail::count_op(shift_spec, ExprOp::RowSum) +
                             detail::count_op(shift_spec, ExprOp::ColSum);
    if (sums != 1) return std::nullopt;
    const auto sum_op = detail::has_op(shift_spec, ExprOp::RowSum) ? ExprOp::RowSum : ExprOp::ColSum;
    if (!detail::is_sum_of(sum_op, axis)) return std::nullopt;

    // [2] 收尾：log 后相加（lse = m + log s），两个输入。
    if (final_spec.views.size() != 2 || final_spec.instrs.size() != 2) return std::nullopt;
    if (static_cast<ExprOp>(final_spec.instrs[0].op) != ExprOp::Log) return std::nullopt;
    if (static_cast<ExprOp>(final_spec.instrs[1].op) != ExprOp::Add) return std::nullopt;

    return StableLseMatch{.axis = axis, .merged_specs = 3};
}

// ── 降低到单趟折叠 ────────────────────────────────────────────────────────
// 匹配成功时返回等价的 FoldSpec 承载 spec（复用 expr_fold.hpp 的通用构造；
// K 走运行期参数、不进 key）。数值等价性由调用方按实数语义验收（声明容差），
// 不要求与两遍式逐位相同。
[[nodiscard]] inline std::optional<ExprSpec> lower_stable_lse(std::span<const ExprSpec> chain,
                                                              std::uint32_t k,
                                                              std::uint32_t col_stride = 1)
{
    const auto match = match_stable_lse(chain);
    if (!match || k == 0) return std::nullopt;
    if (match->axis == ReduceAxis::Rows) return make_fold_logsumexp(k, linear());
    return make_fold_logsumexp(k, trans(col_stride));
}

} // namespace nn::expr
