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
//   · 降低由 `rewrite_lse_chains`（本头尾部）在**录制图的融合之前**执行：图里有
//     完整的链才谈得上替换，单条表达式无法自证它是链的一部分。
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>
#include <span>

#include <exstl/assert.hpp>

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
        // 收尾两种合法形态都要定位到：完整 lse（`m + log(s)`，两个输入）与分母
        // 形态（`log(s)`，一个输入，max 只被 sum 读）。只认前者会让分母形态的链
        // 永远拿不到重写机会——稀疏 CE 用的正是后者。
        int max_idx = -1;
        int sum_idx = -1;
        if (final_node.dep_of_input.size() == 2 && final_node.spec.views.size() == 2)
        {
            max_idx = final_node.dep_of_input[0];
            sum_idx = final_node.dep_of_input[1];
        }
        else if (final_node.dep_of_input.size() == 1 && final_node.spec.views.size() == 1)
        {
            sum_idx = final_node.dep_of_input[0];
        }
        else continue;
        if (sum_idx < 0 || static_cast<std::size_t>(sum_idx) >= nodes.size()) continue;
        const ExprGraphNode& sum_node = nodes[static_cast<std::size_t>(sum_idx)];
        if (sum_node.dep_of_input.size() != 2) continue;
        if (max_idx < 0) max_idx = sum_node.dep_of_input[1]; // 分母形态：max 从 sum 的第二入边取
        else if (sum_node.dep_of_input[1] != max_idx) continue;
        if (max_idx < 0 || static_cast<std::size_t>(max_idx) >= nodes.size()) continue;
        const ExprGraphNode& max_node = nodes[static_cast<std::size_t>(max_idx)];
        const ExprSpec chain[3] = {max_node.spec, sum_node.spec, final_node.spec};
        const auto match = match_stable_lse(chain);
        if (!match) continue;
        // K 从链首的输入张量取：归约长度是运行期量，spec 里只有视图参数。
        // 归约长度 = 被归约的那条轴的长度，与 fold 的输入布局恰好相反：
        //   Rows（row_reduce：每行独立，存储 (rows, K)）→ K = 列数；
        //   Cols（col_reduce：每列独立，存储 (K, cols)）→ K = 行数。
        std::uint32_t k = 0;
        if (!max_node.input_tensors.empty() && max_node.input_tensors.front().valid())
        {
            const Tensor& src = max_node.input_tensors.front();
            const std::size_t extent = match->axis == ReduceAxis::Rows ? src.cols() : src.rows();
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

// ── 图重写：把识别出的链换成单趟折叠节点（D03 接线）───────────────────────
// 纯图变换：不给任何模型/层/尺寸建表，只看两个**结构**事实是否成立
//
//   · 链中间值在链外有没有消费者——有，就说明它的值仍被需要，换掉等于丢值；
//   · 归约长度能不能从链首的外部输入张量取到——取不到就不降低（K 是运行期量）。
//
// 保持原图是**正常结果**而不是失败：每一处跳过都进报告，避免"识别到了但没动静"
// 这种不可观测状态。
struct LseRewriteReport
{
    std::size_t chains = 0; // 图里识别出的链数
    std::size_t rewritten = 0; // 实际替换成折叠的链数
    std::size_t skipped_external_consumer = 0; // 中间值被链外读取
    std::size_t skipped_unknown_k = 0; // 链首输入不是外部张量（K 不可得）
    std::size_t skipped_unsupported = 0; // 结构重叠 / 降低器拒绝
    std::size_t skipped_saved_outputs = 0; // 图要求保留全部中间输出
    std::size_t nodes_before = 0;
    std::size_t nodes_after = 0;
};

namespace detail
{
struct LseRewritePlan
{
    std::size_t max_node = 0;
    std::size_t sum_node = 0;
    std::size_t anchor = 0; // 保留原下标、原 tag 的节点（承载折叠后的值）
    bool drop_sum = false;
    ExprSpec spec; // 折叠 spec
};
} // namespace detail

// 图的节点表、tag 表与占位输出按新下标整体重建：调用方持有的占位 Tensor 靠
// tag 找节点，所以 anchor 必须继承原 tag，下游节点的依赖边也要同步重编号。
[[nodiscard]] inline LseRewriteReport rewrite_lse_chains(ExprGraph& g)
{
    LseRewriteReport rep;
    rep.nodes_before = g.nodes.size();
    rep.nodes_after = rep.nodes_before;
    if (g.nodes.empty()) return rep;

    const std::vector<LseChainNodes> chains = find_lse_chains(g.nodes);
    rep.chains = chains.size();
    if (chains.empty()) return rep;

    // 保存中间输出的图（saved_forward）：链内的 m / s 可能被反向读取。
    if (g.saves_outputs())
    {
        rep.skipped_saved_outputs = chains.size();
        return rep;
    }

    // 消费者计数（链内边也计）：只有链自己读的中间值才能被折叠吃掉。
    std::vector<std::size_t> consumers(g.nodes.size(), 0);
    for (const ExprGraphNode& n : g.nodes)
        for (const int d : n.dep_of_input)
            if (d >= 0 && static_cast<std::size_t>(d) < consumers.size())
                ++consumers[static_cast<std::size_t>(d)];

    std::vector<detail::LseRewritePlan> plans;
    std::vector<std::uint8_t> used(g.nodes.size(), 0);
    for (const LseChainNodes& c : chains)
    {
        if (c.max_node >= g.nodes.size() || c.sum_node >= g.nodes.size() ||
            c.lse_node >= g.nodes.size())
        {
            ++rep.skipped_unsupported;
            continue;
        }
        const ExprSpec chain[3] = {g.nodes[c.max_node].spec, g.nodes[c.sum_node].spec,
                                   g.nodes[c.lse_node].spec};
        const auto match = match_stable_lse(chain);
        if (!match)
        {
            ++rep.skipped_unsupported;
            continue;
        }
        if (used[c.max_node] != 0 || used[c.sum_node] != 0 || used[c.lse_node] != 0)
        {
            ++rep.skipped_unsupported;
            continue;
        }
        if (c.k == 0)
        {
            ++rep.skipped_unknown_k;
            continue;
        }
        // 链首的 m 只允许被链读：完整 lse 形态是 sum + final 两条边，分母形态
        // 只有 sum 一条；多一条即外部消费者。
        const std::size_t need_max = match->adds_max_bias ? 2u : 1u;
        if (consumers[c.max_node] != need_max || consumers[c.sum_node] != 1u)
        {
            ++rep.skipped_external_consumer;
            continue;
        }
        const Tensor& src = g.nodes[c.max_node].input_tensors.front();
        const std::uint32_t stride =
            match->axis == ReduceAxis::Cols ? static_cast<std::uint32_t>(src.cols()) : 1u;
        auto lowered = lower_stable_lse(chain, c.k, stride);
        if (!lowered)
        {
            ++rep.skipped_unsupported;
            continue;
        }
        detail::LseRewritePlan plan;
        plan.max_node = c.max_node;
        plan.sum_node = c.sum_node;
        // 完整 lse 形态：折叠直接给出 final 的值 ⇒ 保留 final 的下标与 tag；
        // 分母形态：折叠给出的是 s 的值 ⇒ 保留 sum 的下标与 tag，log 尾链照旧。
        plan.anchor = match->adds_max_bias ? c.lse_node : c.sum_node;
        plan.drop_sum = match->adds_max_bias;
        plan.spec = std::move(*lowered);
        used[c.max_node] = used[c.sum_node] = used[c.lse_node] = 1;
        plans.push_back(std::move(plan));
    }
    if (plans.empty()) return rep;

    std::vector<std::uint8_t> drop(g.nodes.size(), 0);
    std::vector<const detail::LseRewritePlan*> anchor_of(g.nodes.size(), nullptr);
    for (const auto& p : plans)
    {
        drop[p.max_node] = 1;
        if (p.drop_sum) drop[p.sum_node] = 1;
        anchor_of[p.anchor] = &p;
    }

    std::vector<ExprGraphNode> rebuilt;
    rebuilt.reserve(g.nodes.size());
    std::vector<int> old_to_new(g.nodes.size(), -1);
    std::vector<std::uint64_t> tags;
    tags.reserve(g.nodes.size());
    std::unordered_map<int, Tensor> outputs;
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
    {
        if (drop[i] != 0) continue;
        ExprGraphNode nd = g.nodes[i];
        if (const detail::LseRewritePlan* p = anchor_of[i]; p != nullptr)
        {
            // 折叠只读原张量一次：入边与输入张量都取自链首节点。
            nd.spec = p->spec;
            nd.spec_hash = expr_spec_struct_hash(nd.spec);
            nd.dep_of_input = g.nodes[p->max_node].dep_of_input;
            nd.input_tensors = g.nodes[p->max_node].input_tensors;
        }
        old_to_new[i] = static_cast<int>(rebuilt.size());
        if (const auto it = g.node_outputs.find(static_cast<int>(i)); it != g.node_outputs.end())
            outputs.emplace(old_to_new[i], it->second);
        rebuilt.push_back(std::move(nd));
        tags.push_back(g.tag_of_node[i]);
    }
    // 被删节点只可能被链内引用（已由消费者判据保证）：出现其它引用说明判据被
    // 绕开，此时产出的图会丢值，显式终止而不是静默继续。
    for (ExprGraphNode& nd : rebuilt)
        for (int& d : nd.dep_of_input)
            if (d >= 0)
            {
                const int m = old_to_new[static_cast<std::size_t>(d)];
                EX_ASSERT_ALWAYS(m >= 0,
                                 "rewrite_lse_chains: dangling dependency to a dropped node");
                d = m;
            }

    g.nodes = std::move(rebuilt);
    g.tag_of_node = std::move(tags);
    g.node_by_tag.clear();
    for (std::size_t i = 0; i < g.tag_of_node.size(); ++i)
        g.node_by_tag[g.tag_of_node[i]] = static_cast<int>(i);
    g.node_outputs = std::move(outputs);
    rep.rewritten = plans.size();
    rep.nodes_after = g.nodes.size();
    return rep;
}

} // namespace nn::expr
