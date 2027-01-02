// SPDX-License-Identifier: MIT
#pragma once
// ── 归约链识别：把"普通 dsl 表达式写的稳定归约"认出来 ────────────────────────
//
// 目的（42 号 D03）：在线（单趟）归约形式必须是**从用户写的普通表达式自动得出**
// 的降低产物，不能按形状/层名/文件名建表。本头只做"识别 + 降低到通用 FoldSpec"
// 这一件事。认的代数只有一条：
//   m = max_axis(x)，s = sum_axis(exp(x − m))
// 它的**收尾**有三种消费方式，对应三种打包（判据全在 match_stable_lse）：
//   · 完整 lse     ：lse = m + log(s)     三条 spec，收尾 = log 再相加；
//   · 分母形态     ：log(s)               三条 spec，收尾 = 单个 log（交叉熵）；
//   · softmax 分母 ：s 本身，没有外层 Log  两条 spec（max 是独立节点）或一条 spec
//                                         （max 在表达式内部——注意力 masked
//                                         softmax 的分母就是这一种）。
// 识别判据全部来自**原语级代数律**：归约种类必须同轴、中间那条必须是"指数 / 平移 /
// 求和"的组合、收尾按上面三种形态认；无外层 Log 的那一支（两种打包）还要求值恰好
// 等于 Σ_axis exp(x − max_axis(x))——降低目标 fold 算的就是它。不看任何名字与尺寸。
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
    // 被合并的 spec 条数：3 = log 收尾的链（完整 lse / 分母形态）；2 = 外部 max 节点
    // 加裸分母；1 = max 与求和同处一条 spec（膜内形态，注意力 softmax 分母就是它）。
    std::size_t merged_specs = 3;
    // 收尾形态：true = `m + log(s)`（完整 lse）；false = 收尾不含 max 偏置，但有两种
    // 消费方式：只有 `log(s)`（交叉熵——最大值另有消费者），或收尾就是 Σexp(x−m)
    // 本身（softmax 分母，没有外层 Log）。三种都从同一条"同轴 max → 移位指数求和"
    // 链得出，差别只在最后一步。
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
// ── 移位指数求和：三种打包共用的判据口径 ──────────────────────────────────
// "移位指数求和" = 恰一个 Exp、至少一条 Sub、恰一个同轴归约求和。返回那条求和
// 指令的归约轴；不满足就 nullopt。**视图个数不在这里判**（max 在 spec 内是 1 个、
// 外部 max 是 2 个），由调用方按打包给出。
[[nodiscard]] inline std::optional<ReduceAxis> shifted_exp_sum_axis(const ExprSpec& s) noexcept
{
    if (count_op(s, ExprOp::Exp) != 1) return std::nullopt;
    if (!has_op(s, ExprOp::Sub)) return std::nullopt;
    const std::size_t rows_sum = count_op(s, ExprOp::RowSum);
    const std::size_t cols_sum = count_op(s, ExprOp::ColSum);
    if (rows_sum + cols_sum != 1) return std::nullopt;
    return rows_sum == 1 ? ReduceAxis::Rows : ReduceAxis::Cols;
}

// 操作数里的寄存器/归约下标指向"指令的 dst"，不假设 dst == 指令下标。
[[nodiscard]] inline const ExprInstr* instr_of_dst(const ExprSpec& s, std::uint8_t dst) noexcept
{
    for (const ExprInstr& i : s.instrs)
        if (i.dst == dst) return &i;
    return nullptr;
}

// 值判据（无外层 Log 的两支专用）：spec 的值必须恰好是
//   Σ_axis exp(x − max_axis(x))，x = 输入 0。
// 降低出的 fold body 算的就是这个式子（expr_fold.hpp 的 make_fold_softmax_denom），
// 判据松一环就会让降低静默算错值，所以逐环验到叶子：末指令 = 那条同轴求和 →
// 它的源是唯一的 Exp → Exp 的源是 Sub → Sub 的两侧是"输入 0"与"同轴 max"。
[[nodiscard]] inline bool is_normalized_exp_sum(const ExprSpec& s, ReduceAxis axis) noexcept
{
    if (s.instrs.empty()) return false;
    // 输出 = 末指令 dst ⇒ 求和就是整条 spec 的值（后面没有别的消费者改写它）。
    const ExprInstr& tail = s.instrs.back();
    if (!is_sum_of(static_cast<ExprOp>(tail.op), axis)) return false;
    if (tail.a.kind != static_cast<std::uint8_t>(ExprOperandKind::Reg)) return false;
    const ExprInstr* exp_of = instr_of_dst(s, tail.a.idx);
    if (exp_of == nullptr || static_cast<ExprOp>(exp_of->op) != ExprOp::Exp) return false;
    if (exp_of->a.kind != static_cast<std::uint8_t>(ExprOperandKind::Reg)) return false;
    const ExprInstr* sub = instr_of_dst(s, exp_of->a.idx);
    if (sub == nullptr || static_cast<ExprOp>(sub->op) != ExprOp::Sub) return false;
    // 被平移的量必须是 fold 要读的那张输入（输入 0）。
    if (sub->a.kind != static_cast<std::uint8_t>(ExprOperandKind::Input) || sub->a.idx != 0)
        return false;
    if (sub->b.kind == static_cast<std::uint8_t>(ExprOperandKind::Reduce))
    {
        // max 在 spec 内：同一条 spec 里同轴的归约指令，且 max 看的就是输入 0。
        const ExprInstr* mx = instr_of_dst(s, sub->b.idx);
        if (mx == nullptr || !is_max_of(static_cast<ExprOp>(mx->op), axis)) return false;
        return mx->a.kind == static_cast<std::uint8_t>(ExprOperandKind::Input) && mx->a.idx == 0;
    }
    // 外部 max：由独立节点按广播视图送进输入槽 1（视图方向与拓扑由调用方校验）。
    return sub->b.kind == static_cast<std::uint8_t>(ExprOperandKind::Input) && sub->b.idx == 1 &&
           s.views.size() == 2;
}
} // namespace detail

// ── 结构匹配 ──────────────────────────────────────────────────────────────
// 只做保守匹配：任何一条不满足就返回 nullopt（宁可不识别，也不误合并）。
//
// 三种打包共用这一套判据（chain 的条数 = "max 与求和摆在哪"，`merged_specs` 如实
// 回报条数）：
//   · 3 条 = [max, 移位指数求和, 收尾]：收尾是 log 段（完整 lse / 交叉熵分母）；
//   · 2 条 = [max, 移位指数求和]：收尾就是求和本身 —— softmax 分母，无外层 Log；
//   · 1 条 = [自身含同轴 max 归约的移位指数求和]：同上，max 在同一条 spec 内。
// 后两支的值都必须是 Σ_axis exp(x − max_axis(x))，故走 detail::is_normalized_exp_sum
// 的加密判据（降低目标 make_fold_softmax_denom 算的就是它）。前一支（log 收尾）的
// 判据保持原样——新增分支不得改变既有链的识别结果。
[[nodiscard]] inline std::optional<StableLseMatch> match_stable_lse(std::span<const ExprSpec> chain)
{
    if (chain.empty() || chain.size() > 3) return std::nullopt;
    // 折叠段本身不参与识别（已经是降低产物，不做二次降低）。
    for (const ExprSpec& s : chain)
        if (s.fold || !s.extras.empty()) return std::nullopt;

    // ── 新收尾分支：没有外层 Log 的 exp 归一化求和（softmax 分母）──────────
    if (chain.size() == 1)
    {
        const ExprSpec& denom = chain[0];
        if (denom.views.size() != 1 || denom.matmul) return std::nullopt;
        const auto axis = detail::shifted_exp_sum_axis(denom);
        if (!axis || !detail::is_normalized_exp_sum(denom, *axis)) return std::nullopt;
        return StableLseMatch{.axis = *axis, .merged_specs = 1, .adds_max_bias = false};
    }
    if (chain.size() == 2)
    {
        const ExprSpec& head_spec = chain[0];
        const ExprSpec& sum_spec = chain[1];
        if (head_spec.instrs.size() != 1 || head_spec.views.size() != 1 || head_spec.matmul)
            return std::nullopt;
        const auto head_op = static_cast<ExprOp>(head_spec.instrs.front().op);
        ReduceAxis axis;
        if (head_op == ExprOp::RowMax) axis = ReduceAxis::Rows;
        else if (head_op == ExprOp::ColMax) axis = ReduceAxis::Cols;
        else return std::nullopt;
        if (sum_spec.views.size() != 2) return std::nullopt;
        const auto sum_axis = detail::shifted_exp_sum_axis(sum_spec);
        if (!sum_axis || *sum_axis != axis) return std::nullopt;
        if (!detail::is_normalized_exp_sum(sum_spec, axis)) return std::nullopt;
        // 外部 max 经广播视图送进第二槽：方向必须与归约轴一致。
        const auto vk = static_cast<ExprViewKind>(sum_spec.views[1].kind);
        if (axis == ReduceAxis::Rows ? vk != ExprViewKind::RowBroadcast
                                     : vk != ExprViewKind::ColBroadcast)
            return std::nullopt;
        return StableLseMatch{.axis = axis, .merged_specs = 2, .adds_max_bias = false};
    }

    // ── 既有三条链：收尾是 log 段 ────────────────────────────────────────
    const ExprSpec& max_spec = chain[0];
    const ExprSpec& shift_spec = chain[1];
    const ExprSpec& final_spec = chain[2];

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
    const auto sum_axis = detail::shifted_exp_sum_axis(shift_spec);
    if (!sum_axis || *sum_axis != axis) return std::nullopt;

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
    // 无 max 偏置的两支（`log(s)` 与裸分母）都只降低到 l = Σexp(x−m)
    //（`make_fold_softmax_denom`）——**同一个构造**，差别只在下游怎么消费它：
    // log 尾链由调用方补，裸分母则被下游（如 softmax 的除法）直接读，这样上层的
    // `m` 与 `x − m` 消费者都不用改。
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

// ── 图级识别：在录制出来的节点表里找出归约链（D03 图重写的前置）───────────────
// 只读：不改节点、不改依赖，返回链的节点下标与归约长度 K（K 从链首的外部输入
// 张量形状取，因为归约长度是运行期量、不在 spec 里）。重写（替换节点、改下游
// 引用）由融合阶段单独做，本函数不参与。
//
// 同一个代数的三种打包都在这里被发现——判据全在 match_stable_lse，本函数只负责
// 认出"这是哪一种摆放"：
//   · 3 节点：max → 移位指数求和 → log 收尾（完整 lse / 交叉熵的分母形态）；
//   · 2 节点：max → 裸分母（收尾就是求和，没有外层 Log）；
//   · 1 节点：裸分母且 max 在同一条 spec 内（注意力 masked softmax 分母的形态）。
// 后两种让 max_node 的语义退化：2 节点时它是独立节点、sum_node 与 lse_node 同为
// 那个求和节点；1 节点时三者下标相同（根本没有独立的 max 节点）。
struct LseChainNodes
{
    std::size_t max_node = 0;
    std::size_t sum_node = 0;
    std::size_t lse_node = 0;
    ReduceAxis axis = ReduceAxis::Rows;
    std::uint32_t k = 0;
};

namespace detail
{
// K = 被归约轴的长度。归约长度是运行期量（spec 里只有视图参数），只从节点携带
// 的外部输入张量取；取不到就记 0（重写阶段按"K 不可得"跳过，不猜尺寸）。
// 归约长度 = 被归约的那条轴的长度，与 fold 的输入布局恰好相反：
//   Rows（row_reduce：每行独立，存储 (rows, K)）→ K = 列数；
//   Cols（col_reduce：每列独立，存储 (K, cols)）→ K = 行数。
[[nodiscard]] inline std::uint32_t first_input_extent(const ExprGraphNode& n,
                                                      ReduceAxis axis) noexcept
{
    if (n.input_tensors.empty() || !n.input_tensors.front().valid()) return 0;
    const Tensor& src = n.input_tensors.front();
    const std::size_t extent = axis == ReduceAxis::Rows ? src.cols() : src.rows();
    return static_cast<std::uint32_t>(extent);
}

// 打包①：三条链、收尾是 log 段（既有形态，判据与报告口径逐字不变）。
[[nodiscard]] inline std::optional<LseChainNodes>
log_chain_at(const std::vector<ExprGraphNode>& nodes, std::size_t lse)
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
    else return std::nullopt;
    if (sum_idx < 0 || static_cast<std::size_t>(sum_idx) >= nodes.size()) return std::nullopt;
    const ExprGraphNode& sum_node = nodes[static_cast<std::size_t>(sum_idx)];
    if (sum_node.dep_of_input.size() != 2) return std::nullopt;
    if (max_idx < 0) max_idx = sum_node.dep_of_input[1]; // 分母形态：max 从 sum 的第二入边取
    else if (sum_node.dep_of_input[1] != max_idx) return std::nullopt;
    if (max_idx < 0 || static_cast<std::size_t>(max_idx) >= nodes.size()) return std::nullopt;
    const ExprSpec chain[3] = {nodes[static_cast<std::size_t>(max_idx)].spec, sum_node.spec,
                               final_node.spec};
    const auto match = match_stable_lse(chain);
    if (!match) return std::nullopt;
    return LseChainNodes{
        .max_node = static_cast<std::size_t>(max_idx),
        .sum_node = static_cast<std::size_t>(sum_idx),
        .lse_node = lse,
        .axis = match->axis,
        .k = first_input_extent(nodes[static_cast<std::size_t>(max_idx)], match->axis)};
}

// 打包②：两条链、收尾就是求和（max 是独立节点，spec 里没有外层 Log）。
[[nodiscard]] inline std::optional<LseChainNodes>
bare_sum_chain_at(const std::vector<ExprGraphNode>& nodes, std::size_t sum)
{
    const ExprGraphNode& sum_node = nodes[sum];
    if (sum_node.dep_of_input.size() != 2 || sum_node.spec.views.size() != 2) return std::nullopt;
    const int max_idx = sum_node.dep_of_input[1];
    if (max_idx < 0 || static_cast<std::size_t>(max_idx) >= nodes.size()) return std::nullopt;
    const ExprSpec chain[2] = {nodes[static_cast<std::size_t>(max_idx)].spec, sum_node.spec};
    const auto match = match_stable_lse(chain);
    if (!match) return std::nullopt;
    return LseChainNodes{
        .max_node = static_cast<std::size_t>(max_idx),
        .sum_node = sum,
        .lse_node = sum,
        .axis = match->axis,
        .k = first_input_extent(nodes[static_cast<std::size_t>(max_idx)], match->axis)};
}

// 打包③：一条链、max 与求和同处一条 spec（没有独立的 max 节点）。
[[nodiscard]] inline std::optional<LseChainNodes>
in_spec_denom_at(const std::vector<ExprGraphNode>& nodes, std::size_t at)
{
    const ExprSpec chain[1] = {nodes[at].spec};
    const auto match = match_stable_lse(chain);
    if (!match) return std::nullopt;
    return LseChainNodes{.max_node = at,
                         .sum_node = at,
                         .lse_node = at,
                         .axis = match->axis,
                         .k = first_input_extent(nodes[at], match->axis)};
}
} // namespace detail

[[nodiscard]] inline std::vector<LseChainNodes>
find_lse_chains(const std::vector<ExprGraphNode>& nodes)
{
    std::vector<LseChainNodes> found;
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        // log 收尾优先：既有判据与报告顺序不变（分母形态也必须走这条）。
        if (auto c = detail::log_chain_at(nodes, i))
        {
            found.push_back(*c);
            continue;
        }
        if (auto c = detail::bare_sum_chain_at(nodes, i))
        {
            found.push_back(*c);
            continue;
        }
        if (auto c = detail::in_spec_denom_at(nodes, i)) found.push_back(*c);
    }
    // 同一个求和节点可能被两种打包同时命中：它既是 log 链的中间值，自己又是一条
    // 裸分母链。log 链覆盖的节点更多（还吃掉收尾与 max），所以保留它、丢掉与它
    // 共享节点的裸分母链——否则同一个节点被两条链认领，重写只能采纳其中一条，
    // 另一条会记成"结构重叠"跳过（假跳过，把真跳过淹掉）。
    std::vector<std::uint8_t> covered(nodes.size(), 0);
    for (const LseChainNodes& c : found)
        if (c.lse_node != c.sum_node) // log 收尾：三条链
            covered[c.max_node] = covered[c.sum_node] = covered[c.lse_node] = 1;
    std::vector<LseChainNodes> out;
    out.reserve(found.size());
    for (const LseChainNodes& c : found)
    {
        if (c.lse_node == c.sum_node)
        {
            // 与已保留的链共用节点 ⇒ 丢弃（次序 = 节点下标序，先到先得）。
            if (covered[c.max_node] != 0 || covered[c.sum_node] != 0) continue;
            covered[c.max_node] = covered[c.sum_node] = 1;
        }
        out.push_back(c);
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
        // 链的条数由打包决定：max 在 spec 内 ⇒ 1 条；独立 max 节点 ⇒ 裸分母 2 条、
        // log 收尾 3 条。三种打包都走同一个 match_stable_lse（判据与 fold 构造同源）。
        const ExprSpec chain_buf[3] = {g.nodes[c.max_node].spec, g.nodes[c.sum_node].spec,
                                       g.nodes[c.lse_node].spec};
        std::size_t chain_len = 3;
        if (c.max_node == c.sum_node) chain_len = 1;      // 膜内 max：只有一条 spec
        else if (c.lse_node == c.sum_node) chain_len = 2; // 裸分母：收尾就是求和
        const std::span<const ExprSpec> chain(chain_buf, chain_len);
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
        // 中间值消费者判据：链首的 m 只允许被链读（完整 lse 形态是 sum + final 两条
        // 边，其余形态只有 sum 一条）；log 收尾时 s 只允许被收尾读。裸分母的 s 就是
        // 链的输出（锚点自身，下游照常读），膜内 max 没有独立的中间节点。
        if (c.max_node != c.sum_node)
        {
            const std::size_t need_max = match->adds_max_bias ? 2u : 1u;
            if (consumers[c.max_node] != need_max)
            {
                ++rep.skipped_external_consumer;
                continue;
            }
        }
        if (chain_len == 3 && consumers[c.sum_node] != 1u)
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
        // 其余两种收尾（log(s) / 裸分母）：折叠给出的是 s 的值 ⇒ 保留 sum 的下标与
        // tag（log 尾链或下游消费者照旧读它）。
        plan.anchor = match->adds_max_bias ? c.lse_node : c.sum_node;
        plan.drop_sum = match->adds_max_bias;
        plan.spec = std::move(*lowered);
        used[c.max_node] = used[c.sum_node] = used[c.lse_node] = 1;
        plans.push_back(std::move(plan));
    }
    if (plans.empty()) return rep;

    std::vector<std::uint8_t> drop(g.nodes.size(), 0);
    std::vector<detail::LseRewritePlan*> anchor_of(g.nodes.size(), nullptr);
    for (auto& p : plans)
    {
        // 膜内 max 形态：max 与锚点是同一个节点（既不能删，也没有中间节点可删）。
        if (p.max_node != p.anchor) drop[p.max_node] = 1;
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
