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
#include <vector>
#include <span>

#include "expr_fold.hpp"
#include "expr_graph.hpp"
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
    // 被合并的 spec 条数（固定 3）。
    std::size_t merged_specs = 3;
    // 收尾形态：true = `m + log(s)`（完整 lse）；false = 只有 `log(s)`（分母形态，
    // 最大值由别的消费者单独持有——交叉熵就是这一种：它还要用 `x − m` 算 shifted）。
    // 两种形态都从同一条"同轴 max → 移位指数求和"链得出，差别只在最后一步。
    bool adds_max_bias = true;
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

    // [2] 收尾两种合法形态：
    //   · `m + log(s)`（两个输入，Log 后 Add）——完整 lse；
    //   · `log(s)`（一个输入，单条 Log）——分母形态（交叉熵：最大值另有消费者）。
    bool adds_max_bias = false;
    if (final_spec.views.size() == 2 && final_spec.instrs.size() == 2)
    {
        if (static_cast<ExprOp>(final_spec.instrs[0].op) != ExprOp::Log) return std::nullopt;
        if (static_cast<ExprOp>(final_spec.instrs[1].op) != ExprOp::Add) return std::nullopt;
        adds_max_bias = true;
    }
    else if (final_spec.views.size() == 1 && final_spec.instrs.size() == 1)
    {
        if (static_cast<ExprOp>(final_spec.instrs[0].op) != ExprOp::Log) return std::nullopt;
    }
    else return std::nullopt;

    return StableLseMatch{.axis = axis, .merged_specs = 3, .adds_max_bias = adds_max_bias};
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
    // 分母形态只降低到 l = Σexp(x−m)（`make_fold_softmax_denom`），log 由调用方按
    // 逐元素尾链补上——这样上层的 `m` 与 `x − m` 消费者都不用改。
    if (!match->adds_max_bias)
    {
        // 分母形态：body/finalize 与视图无关（只引用 input(0)），列方向只换寻址视图。
        ExprSpec denom = make_fold_softmax_denom(k);
        if (match->axis == ReduceAxis::Cols) denom.views = {trans(col_stride)};
        return denom;
    }
    if (match->axis == ReduceAxis::Rows) return make_fold_logsumexp(k, linear());
    return make_fold_logsumexp(k, trans(col_stride));
}

// ── 图级识别：在录制出来的节点表里找出 lse 链（D03 图重写的前置）───────────
// 只读：不改节点、不改依赖，返回三元组下标与归约长度 K（K 从链首的外部输入
// 张量形状取，因为归约长度是运行期量、不在 spec 里）。重写（替换节点、改下游
// 引用）由融合阶段单独做，本函数不参与。
struct LseChainNodes
{
    std::size_t max_node = 0;
    std::size_t sum_node = 0;
    std::size_t lse_node = 0;
    ReduceAxis axis = ReduceAxis::Rows;
    std::uint32_t k = 0;
};

[[nodiscard]] inline std::vector<LseChainNodes>
find_lse_chains(const std::vector<ExprGraphNode>& nodes)
{
    std::vector<LseChainNodes> out;
    for (std::size_t lse = 0; lse < nodes.size(); ++lse)
    {
        const ExprGraphNode& final_node = nodes[lse];
        if (final_node.dep_of_input.size() != 2) continue;
        if (final_node.spec.views.size() != 2) continue;
        const int max_idx = final_node.dep_of_input[0];
        const int sum_idx = final_node.dep_of_input[1];
        if (max_idx < 0 || sum_idx < 0) continue;
        if (static_cast<std::size_t>(max_idx) >= nodes.size() ||
            static_cast<std::size_t>(sum_idx) >= nodes.size())
            continue;
        const ExprGraphNode& sum_node = nodes[static_cast<std::size_t>(sum_idx)];
        if (sum_node.dep_of_input.size() != 2) continue;
        if (sum_node.dep_of_input[1] != max_idx) continue;
        const ExprGraphNode& max_node = nodes[static_cast<std::size_t>(max_idx)];
        const ExprSpec chain[3] = {max_node.spec, sum_node.spec, final_node.spec};
        const auto match = match_stable_lse(chain);
        if (!match) continue;
        // K 从链首的输入张量取：归约长度是运行期量，spec 里只有视图参数。
        std::uint32_t k = 0;
        if (!max_node.input_tensors.empty() && max_node.input_tensors.front().valid())
        {
            const Tensor& src = max_node.input_tensors.front();
            const std::size_t extent =
                match->axis == ReduceAxis::Rows ? src.rows() : src.cols();
            k = static_cast<std::uint32_t>(extent);
        }
        out.push_back(LseChainNodes{.max_node = static_cast<std::size_t>(max_idx),
                                    .sum_node = static_cast<std::size_t>(sum_idx),
                                    .lse_node = lse,
                                    .axis = match->axis,
                                    .k = k});
    }
    return out;
}

} // namespace nn::expr
