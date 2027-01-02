// SPDX-License-Identifier: MIT
#pragma once
#include "program_inputs.hpp"
#include <exstl/assert.hpp>
#include <bit>
#include <cmath>
#include <algorithm>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <unordered_map>
#include <unordered_set>

namespace nn
{
class ModelRecorder;
class ModelFrame;

// A sealed program owns specifications and slot numbers only. Shape witnesses,
// their storage identities and the shadow model die with the recorder.
class ModelProgram
{
    friend class ModelRecorder;
    friend class ModelFrame;
public:
    enum class Scratch { Separate, Reuse, FrameLocal };

    // 每个值的用途。公开：生命期谱（D01）要用它解释"这块存储是谁的"。
    enum class Role
    {
        Input,
        Parameter,
        Gradient,
        Mutable,
        Stream,
        Temporary,
        Upstream
    };

    // 只读生命期谱的一行。字节按计划元素类型 f32 计（计划只录 f32）；
    // first_write 是把它写出来的节点下标（输入/参数/绑定为 0），
    // last_read 是最后一次读取的节点下标（与 workspace 规划同源）。
    struct ValueLifetime
    {
        std::size_t slot = 0;
        Role role = Role::Temporary;
        std::size_t rows = 0;
        std::size_t cols = 0;
        std::size_t bytes = 0;
        std::size_t first_write = 0;
        std::size_t last_read = 0;
        bool pinned = false;       // 生命周期被钉住（结果/视图源/split 跨界）
        bool frame_local = false;  // 由跨帧槽承接
        bool saved = false;        // 进 saved_slots（导数保存）
    };

    struct Workspace
    {
        std::size_t peak_live_bytes = 0;
        std::size_t reused_bytes = 0;
        std::size_t reuses = 0;
        std::size_t frame_slots = 0;
        std::size_t frame_bytes = 0;
        // 汇总（与 scratch 策略无关）：值个数 / 被钉住的字节 / 导数保存字节。
        std::size_t values = 0;
        std::size_t pinned_bytes = 0;
        std::size_t saved_bytes = 0;
    };

private:
    using Slot = std::size_t;
    enum class Op
    {
        Eval,
        Reduce,
        Into,
        Clone,
        Transpose,
        Rearrange,
        Gather,
        Scatter,
        View,
        Clear,
        Zero,
        Literal,
        // Direct primitives. Each one replays the engine entry that recorded it,
        // so the plan keeps that kernel's own accumulation order. Expressing the
        // same mathematics as a fused expression would not be bit-identical.
        Matmul,
        BatchedMatmul,
        MatmulBias,
        // Data movement and reduction keep their own entry for the same reason,
        // and because some layers call them directly next to expression users.
        Slice,
        Insert,
        RowReduce,
        ColReduce,
        ColReduceMax,
        GroupedReduce,
        GroupedReduceMax,
        AddInplace,
        ScaleInplace,
        // Window expansion and its adjoint: Conv2D / MaxPool2D / PatchEmbedding call
        // them directly, and their own kernel is what the sequential path uses.
        Im2col,
        Col2im,
        // Stateful scans carry a running matrix across positions, so their order
        // is part of the mathematics: a fused expression cannot replace them.
        ScanPrefix,
        ScanSuffix,
        OuterCol
    };

    struct Shape
    {
        std::size_t rows, cols;
        bool accepts(const Tensor& t) const
        {
            return t.valid() && t.precision() == Precision::F32 && t.rows() == rows &&
                   t.cols() == cols;
        }
    };

    struct Buffer
    {
        Shape shape;
        Role role;
        std::size_t last_use = 0;
        std::optional<Slot> reuse_from = {};
        bool retained = false;
        std::optional<Slot> frame_slot = {};
    };

    struct Node
    {
        Op op;
        std::vector<Slot> reads;
        Slot output = 0;
        ExprSpec spec;
        std::vector<std::pair<std::size_t, std::size_t>> arguments;
        bool begin_local = false;
        std::size_t rows = 0, cols = 0, batch = 0;
        bool inverse = false;
        SavedExprMode begin_mode = SavedExprMode::Off;
        bool ends_region = false;
        std::vector<Scalar> literal;
        // Scalar arguments of a direct primitive, positionally in the order of the
        // engine entry it replays (booleans as 0/1). Counts are checked at seal
        // time, so a malformed plan cannot index past either vector.
        std::vector<std::size_t> params;
        std::vector<Scalar> coeffs;
        explicit Node(Op kind) : op(kind) {}
    };

    // In-place entries write storage that already exists: they may target a
    // forward temporary (unlike a producer), and they must never be treated as
    // a fresh allocation by the workspace planner.
    static constexpr bool writes_in_place(Op op)
    {
        return op == Op::Into || op == Op::Scatter || op == Op::Insert || op == Op::AddInplace ||
               op == Op::ScaleInplace || op == Op::Clear;
    }

    [[nodiscard]] exstl::Result<void> validate_parameters_() const
    {
        for (std::size_t i = 0; i < nodes_.size(); ++i)
        {
            const auto tag = static_cast<std::size_t>(nodes_[i].op);
            EX_TRY(count, parameter_counts(tag));
            if (nodes_[i].params.size() != count->integers || nodes_[i].coeffs.size() != count->reals)
                EX_FAIL("model program: primitive argument count mismatch at node " +
                        std::to_string(i) + "（tag " + std::to_string(tag) + "）");
        }
        return {};
    }

    std::vector<Buffer> buffers_;
    std::vector<Node> nodes_;
    std::vector<Slot> bindings_;
    std::vector<Slot> saved_;
    std::vector<Slot> results_;
    std::size_t scalar_count_ = 0;
    bool kernel_ = false;
    std::size_t split_ = 0;
    Slot logits_ = 0, upstream_ = 0, dx_ = 0;

    Scratch scratch_ = Scratch::Reuse;
    Workspace workspace_;

    // Only direct expression writes have an exact destination contract.
    // Deferred regions may materialize later or elide an intermediate entirely.
    static bool can_overwrite(const Node& node)
    {
        if (node.spec.fold || !node.spec.extras.empty()) return false;
        return node.op == Op::Reduce ||
               (node.op == Op::Eval && expr_spec_reduce_axis(node.spec) == -1);
    }

    struct Lifetime
    {
        std::size_t end;
        bool pinned = false;
    };

    std::vector<Lifetime> lifetimes() const
    {
        std::vector<Lifetime> life;
        life.reserve(buffers_.size());
        for (const auto& buffer : buffers_) life.push_back({buffer.last_use});
        // Recorder views are distinct witnesses. Pin their source even if the
        // current backend copies on reshape. Also pin every escaping result.
        for (auto slot : results_) life[slot].pinned = true;
        if (!kernel_)
        {
            life[logits_] = {split_ - 1, true};
            life[dx_].pinned = true;
        }
        for (const auto& node : std::views::reverse(nodes_))
        {
            if (node.op != Op::View) continue;
            auto& source = life[node.reads.front()];
            source.pinned = true;
            source.end = std::max(source.end, life[node.output].end);
        }
        return life;
    }

    // The plan stores numbers only. A stable slot must die in the same
    // command window as its producer. A saved activation can outlive the
    // forward fence, including while another invocation is in progress.
    void plan_workspace()
    {
        const auto life = lifetimes();
        using Layout = std::pair<std::size_t, std::size_t>;
        std::map<Layout, std::vector<Slot>> available;
        std::vector<std::vector<Slot>> retire(nodes_.size() + 1);
        std::vector<std::size_t> expired(nodes_.size() + 1);
        std::size_t live = 0;
        bool deferred = false;
        for (std::size_t i = 0; i < nodes_.size(); ++i)
        {
            const auto& node = nodes_[i];
            const auto slot = node.output;
            auto& dst = buffers_[slot];
            deferred |= node.begin_local || node.begin_mode != SavedExprMode::Off;
            const bool direct = !deferred;
            if (node.ends_region) deferred = false;

            // A producer and its last input overlap at the dispatch. Retire
            // AFTER dispatch, even for a repeated operand or a write-only op.
            const bool produces =
                dst.role == Role::Temporary && node.op != Op::View && !writes_in_place(node.op);
            if (produces)
            {
                const auto [rows, cols] = dst.shape;
                const auto bytes = rows * cols * sizeof(Scalar);
                const auto last = std::max(i, life[slot].end);
                live += bytes;
                workspace_.peak_live_bytes = std::max(workspace_.peak_live_bytes, live);
                expired[last] += bytes;
                if (scratch_ != Scratch::Separate && direct && !life[slot].pinned &&
                    can_overwrite(node))
                {
                    auto& free = available[{rows, cols}];
                    if (!free.empty())
                    {
                        dst.reuse_from = free.back();
                        buffers_[free.back()].retained = true;
                        free.pop_back();
                        ++workspace_.reuses;
                        workspace_.reused_bytes += bytes;
                    }
                    else if (scratch_ == Scratch::FrameLocal)
                    {
                        dst.frame_slot = slot; // Candidate, renumber after all uses are known.
                    }
                    // A saved activation can inherit an earlier temporary. Keep
                    // the reuse, but make the whole chain invocation-local.
                    if (scratch_ == Scratch::FrameLocal && i < split_ && last >= split_)
                    {
                        auto root = slot;
                        while (buffers_[root].reuse_from) root = *buffers_[root].reuse_from;
                        buffers_[root].frame_slot.reset();
                    }
                    retire[last].push_back(slot);
                }
            }
            live -= expired[i];
            for (auto dead : retire[i])
            {
                const auto shape = buffers_[dead].shape;
                available[{shape.rows, shape.cols}].push_back(dead);
            }
            // Never hold dead forward buffers across a user loss callback.
            if (i + 1 == split_) available.clear();
        }
        for (auto& buffer : buffers_)
        {
            if (!buffer.frame_slot) continue;
            buffer.frame_slot = workspace_.frame_slots++;
            workspace_.frame_bytes += buffer.shape.rows * buffer.shape.cols * sizeof(Scalar);
        }
        // 汇总（与 scratch 策略无关）：值个数、被钉住的字节、导数保存字节。
        // 每次规划都从 0 重算，plan_workspace 重复调用不会累加。
        workspace_.values = 0;
        workspace_.pinned_bytes = 0;
        workspace_.saved_bytes = 0;
        const auto spectrum = value_lifetimes();
        workspace_.values = spectrum.size();
        for (const auto& value : spectrum)
        {
            if (value.pinned) workspace_.pinned_bytes += value.bytes;
            if (value.saved) workspace_.saved_bytes += value.bytes;
        }
    }

    ModelProgram() = default;

public:
    const Workspace& workspace() const noexcept { return workspace_; }
    Scratch scratch_policy() const noexcept { return scratch_; }

    // 只读生命期谱（D01-①）：每个值的用途、大小、最早写、最晚读与钉住原因。
    // 不改计划、不做分配；调用方用它解释 Workspace 的峰值与复用来源。
    [[nodiscard]] std::vector<ValueLifetime> value_lifetimes() const
    {
        const auto life = lifetimes();
        std::vector<std::size_t> first(buffers_.size(), 0);
        std::vector<bool> written(buffers_.size(), false);
        for (std::size_t i = 0; i < nodes_.size(); ++i)
        {
            const auto slot = nodes_[i].output;
            if (slot >= first.size() || written[slot]) continue;
            first[slot] = i;
            written[slot] = true;
        }
        std::vector<bool> is_saved(buffers_.size(), false);
        for (auto slot : saved_) is_saved[slot] = true;

        std::vector<ValueLifetime> out;
        out.reserve(buffers_.size());
        for (std::size_t slot = 0; slot < buffers_.size(); ++slot)
        {
            const auto& buffer = buffers_[slot];
            ValueLifetime value;
            value.slot = slot;
            value.role = buffer.role;
            value.rows = buffer.shape.rows;
            value.cols = buffer.shape.cols;
            value.bytes = buffer.shape.rows * buffer.shape.cols * sizeof(Scalar);
            value.first_write = first[slot];
            value.last_read = life[slot].end;
            value.pinned = life[slot].pinned;
            value.frame_local = buffer.frame_slot.has_value();
            value.saved = is_saved[slot];
            out.push_back(value);
        }
        return out;
    }
    std::size_t forward_count() const { return split_; }
    std::size_t node_count() const { return nodes_.size(); }
    // 原语参数表（唯一真源）：原语标签 → 位置参数个数。
    // 标签 = 私有枚举 Op 的序号；帧按位置读 params / coeffs，所以表里的
    // 数字必须与录制侧写入的个数逐一对应。表内没有的标签立即失败：漏登记
    // 若被当成"零参数原语"放过，seal 会通过而帧按错位读参数（静默错算）。
    // 新增原语时**必须**在本表补一行，否则 seal 期在此报错并指出标签。
    struct ParameterCount
    { std::size_t integers, reals; };
    static exstl::Result<ParameterCount> parameter_counts(std::size_t tag)
    {
        switch (static_cast<Op>(tag))
        {
        // 无参数原语：几何/掩码/字面量等全部走节点自带字段（rows/cols/batch/
        // inverse/begin_mode/literal/spec），不占位置参数表——逐个显式列出。
        case Op::Eval:
        case Op::Reduce:
        case Op::Into:
        case Op::Clone:
        case Op::Transpose:
        case Op::Rearrange:
        case Op::Gather:
        case Op::Scatter:
        case Op::View:
        case Op::Clear:
        case Op::Zero:
        case Op::Literal:
        case Op::RowReduce:
        case Op::ColReduce:
        case Op::ColReduceMax:
        case Op::AddInplace:
            return ParameterCount{0, 0};
        case Op::Matmul:
            return ParameterCount{2, 0};
        case Op::BatchedMatmul:
            return ParameterCount{3, 1};
        case Op::MatmulBias:
            return ParameterCount{2, 0};
        case Op::Slice:
            return ParameterCount{2, 0};
        case Op::Insert:
            return ParameterCount{1, 0};
        case Op::GroupedReduce:
        case Op::GroupedReduceMax:
            return ParameterCount{2, 0};
        case Op::ScaleInplace:
            return ParameterCount{0, 1};
        case Op::Im2col:
        case Op::Col2im:
            return ParameterCount{8, 0};
        case Op::ScanPrefix:
            return ParameterCount{5, 0};
        case Op::ScanSuffix:
            return ParameterCount{4, 0};
        case Op::OuterCol:
            return ParameterCount{2, 0};
        }
        // 表外标签的唯一出口：不猜参数个数，立即报错并指出标签与期望动作。
        EX_FAIL("model program: primitive tag " + std::to_string(tag) +
                " is not in parameter_counts（漏登记：先把该原语的整型/实数参数个数补进参数表）");
    }
    std::pair<std::size_t, std::size_t> output_shape() const
    {
        if (kernel_) return {};
        const auto shape = buffers_[logits_].shape;
        return {shape.rows, shape.cols};
    }
    std::size_t backward_count() const { return nodes_.size() - split_; }
    std::span<const Slot> saved_slots() const { return saved_; }
    std::size_t scatter_count() const { return std::ranges::count(nodes_, Op::Scatter, &Node::op); }

    // ── D02-④/⑤：位置分块的预算推导（多缓冲 + 对齐；仍是纯推导）──────────────
    // 判据来自三件事：① 独立的位置轴 = split 点 logits 槽的列（每个位置一整列
    // 类别分数，位置之间不共享归约）；② 完整类别归约 = 一列里的全部行
    // （rows = 词表行数，类别方向不可切）；③ 消费者集合 = results_（外部可观察
    // 输出）。因此可切的只有位置方向，且**外部可观察输出必须保真**：logits 一旦
    // 进结果集合，半块输出无法拼回调用方要求的整张量 ⇒ 只能整份物化。
    //
    // 本函数不改计划、不分配、不执行；返回的是"能切多宽/切几块"或"为什么不能切
    // 以及最低需要多少字节"。capacity_bytes = 0 表示不声明预算（不需要分块）。
    //
    // 预算账目不是一个矩阵：一个位置块同时要覆盖四份存储 —— logits 块、激活块
    // （H 的行，可证随位置轴缩放）、每位置归约临时、由该块导出的种子/梯度块。
    // 每份存储是一次分配，各自按对齐粒度向上取整后再相加 ⇒ 预算变大块宽不减、
    // 对齐变粗块宽不增。
    enum class PositionBlockTier
    {
        Whole,        // 不需要分块：没声明预算，或整份放得下
        Partial,      // 分块可行（1 <= block < 位置轴）
        BelowMinimum, // 连一个位置（或外部要求的整份输出）都放不下
        Unsupported   // 结构上没有位置轴 / 轴非法：不是预算档，是结构拒绝
    };
    // 账目里"占大头"的那一项。BelowMinimum 时用它回答"哪项吃掉了预算"，不靠文案。
    enum class PositionBlockTerm
    {
        None,
        Logits,
        Activation,
        Reduction,
        Seed
    };
    [[nodiscard]] static constexpr const char* position_block_tier_name(PositionBlockTier tier)
    {
        switch (tier)
        {
        case PositionBlockTier::Whole: return "whole";
        case PositionBlockTier::Partial: return "partial";
        case PositionBlockTier::BelowMinimum: return "below-minimum";
        case PositionBlockTier::Unsupported: return "unsupported";
        }
        return "unknown";
    }
    [[nodiscard]] static constexpr const char* position_block_term_name(PositionBlockTerm term)
    {
        switch (term)
        {
        case PositionBlockTerm::None: return "none";
        case PositionBlockTerm::Logits: return "logits";
        case PositionBlockTerm::Activation: return "activation";
        case PositionBlockTerm::Reduction: return "reduction";
        case PositionBlockTerm::Seed: return "seed";
        }
        return "unknown";
    }

    // 对齐粒度的默认值 = "没声明对齐"（不是任何设备数字）：真实对齐由调用方按
    // 实际后端传入，抽象层不写死设备常数。
    static constexpr std::size_t kDefaultPositionBlockAlignment = 1;

    // 一个位置块除 logits 之外还要哪些随位置轴缩放的缓冲。计划只录 f32、只知道
    // 自己那块输出；其余（H 块、归约临时、由该块导出的种子/梯度）属降低方案，
    // 由调用方按实际 dtype 与活跃缓冲声明。activation_rows / seed_rows 可直接填
    // provable_activation_rows() / provable_seed_rows()（计划能证明的那一份）。
    struct PositionBlockAccount
    {
        std::size_t activation_rows = 0; // 0 = 声明这份缓冲不单独分配
        std::size_t reduction_units = 0; // 每位置归约标量格数（列最大值 / 分母）
        std::size_t seed_rows = 0;       // 每位置种子/梯度行数（dZ / dH 的行）
        std::size_t alignment = kDefaultPositionBlockAlignment;
    };

    struct PositionBlockPlan
    {
        std::size_t axis = 0;               // 位置轴长度（= logits 的列数）
        std::size_t block = 0;              // 每块位置数；0 = 不分块
        std::size_t blocks = 0;             // 块数；0 = 不分块
        std::size_t block_output_bytes = 0; // 每块输出字节（block == 0 时为 0）
        std::size_t full_output_bytes = 0;  // 整份输出字节 = 类别行 * 位置 * 元素字节
        bool output_exposed = false;        // logits 在 results_ 里（调用方可见）
        std::string reason;                 // 非空 = 不能分块，附最低需求

        // ── 追加（既有字段语义逐字不变）：三档判据与多缓冲账目 ──
        PositionBlockTier tier = PositionBlockTier::Whole;
        bool budget_declared = false;    // capacity_bytes != 0
        std::size_t capacity_bytes = 0;  // 回显声明的预算
        std::size_t classes = 0;         // 类别行数（= logits 的行数）
        std::size_t element_bytes = 0;   // 计划元素字节（计划只录 f32）
        std::size_t alignment = 1;       // 实际使用的对齐粒度（>= 1）
        std::size_t activation_rows = 0; // 计入的激活行数（调用方声明）
        std::size_t reduction_units = 0; // 计入的每位置归约标量格数
        std::size_t seed_rows = 0;       // 计入的每位置种子/梯度行数
        std::size_t position_bytes = 0;  // 一个位置覆盖全部缓冲的字节
        std::size_t full_bytes = 0;      // 全部缓冲 * 全部位置（含对齐）
        std::size_t block_bytes = 0;     // 每块合计字节（Partial 时有效）
        std::size_t tail_block = 0;      // 尾块位置数（= block 表示尾块是满块）
        std::size_t block_logits_bytes = 0;
        std::size_t block_activation_bytes = 0;
        std::size_t block_reduction_bytes = 0;
        std::size_t block_seed_bytes = 0;
        std::size_t minimum_bytes = 0;   // BelowMinimum：最低可行字节
        std::size_t shortfall_bytes = 0; // BelowMinimum：还差多少
        PositionBlockTerm dominant_term = PositionBlockTerm::None;
        std::size_t dominant_bytes = 0;
    };

private:
    // 一份存储占多少字节（一个位置块的四份缓冲）。每份各自对齐：一块存储是一次
    // 分配，字节数按对齐粒度向上取整后再相加，不是把整块总量对齐一次。
    struct PositionBlockFootprint
    {
        std::size_t logits = 0;
        std::size_t activation = 0;
        std::size_t reduction = 0;
        std::size_t seed = 0;
        std::size_t total = 0;
    };
    static constexpr std::size_t kPositionBlockSizeMax = std::numeric_limits<std::size_t>::max();
    // 加法/乘法一律饱和（超界钳到 SIZE_MAX）：溢出不回绕，块账目在任何形状下
    // 都保持"位置数越大字节越多"，二分的比较才有效。
    [[nodiscard]] static constexpr std::size_t position_block_add(std::size_t a, std::size_t b)
    {
        return a > kPositionBlockSizeMax - b ? kPositionBlockSizeMax : a + b;
    }
    [[nodiscard]] static constexpr std::size_t position_block_sub(std::size_t a, std::size_t b)
    {
        return a > b ? a - b : 0;
    }
    [[nodiscard]] static constexpr std::size_t position_block_mul(std::size_t a, std::size_t b)
    {
        return (a != 0 && b > kPositionBlockSizeMax / a) ? kPositionBlockSizeMax : a * b;
    }
    // 0 字节（这份缓冲不存在）仍是 0：不占一个对齐粒度。
    [[nodiscard]] static constexpr std::size_t position_block_align(std::size_t bytes,
                                                                   std::size_t alignment)
    {
        if (bytes == 0 || alignment <= 1) return bytes;
        if (bytes > kPositionBlockSizeMax - (alignment - 1)) return kPositionBlockSizeMax;
        const std::size_t padded = bytes + alignment - 1;
        return padded / alignment * alignment;
    }
    [[nodiscard]] static constexpr PositionBlockFootprint
    position_block_footprint(std::size_t positions, std::size_t classes,
                             const PositionBlockAccount& account)
    {
        const std::size_t a = account.alignment;
        const std::size_t e = sizeof(Scalar);
        PositionBlockFootprint out;
        out.logits = position_block_align(
            position_block_mul(position_block_mul(classes, positions), e), a);
        out.activation = position_block_align(
            position_block_mul(position_block_mul(account.activation_rows, positions), e), a);
        out.reduction = position_block_align(
            position_block_mul(position_block_mul(account.reduction_units, positions), e), a);
        out.seed = position_block_align(
            position_block_mul(position_block_mul(account.seed_rows, positions), e), a);
        out.total = position_block_add(position_block_add(out.logits, out.activation),
                                       position_block_add(out.reduction, out.seed));
        return out;
    }
    [[nodiscard]] static constexpr PositionBlockTerm
    position_block_dominant(const PositionBlockFootprint& foot)
    {
        PositionBlockTerm term = PositionBlockTerm::None;
        std::size_t best = 0;
        if (foot.logits > best)
        {
            best = foot.logits;
            term = PositionBlockTerm::Logits;
        }
        if (foot.activation > best)
        {
            best = foot.activation;
            term = PositionBlockTerm::Activation;
        }
        if (foot.reduction > best)
        {
            best = foot.reduction;
            term = PositionBlockTerm::Reduction;
        }
        if (foot.seed > best)
        {
            best = foot.seed;
            term = PositionBlockTerm::Seed;
        }
        return term;
    }
    [[nodiscard]] static constexpr std::size_t
    position_block_dominant_bytes(const PositionBlockFootprint& foot)
    {
        return std::max(std::max(foot.logits, foot.activation),
                        std::max(foot.reduction, foot.seed));
    }

public:
    // 可证随位置轴缩放的激活行数：logits 的最后一次前向写入节点的操作数里，列数
    // 等于位置轴的那些存储（参数/梯度不算 —— 共享的嵌入或投影权重不随位置增长）。
    // 多份同时命中就相加：宁可高估，不可漏计。0 = 计划无法证明（不猜）。
    [[nodiscard]] std::size_t provable_activation_rows() const
    {
        if (kernel_) return 0;
        const std::size_t cols = buffers_[logits_].shape.cols;
        if (cols == 0) return 0;
        std::size_t producer = nodes_.size();
        for (std::size_t i = 0; i < split_; ++i)
            if (nodes_[i].output == logits_) producer = i;
        if (producer == nodes_.size()) return 0;
        std::size_t rows = 0;
        for (auto slot : nodes_[producer].reads)
        {
            if (slot == logits_ || slot >= buffers_.size()) continue;
            const auto& buffer = buffers_[slot];
            if (buffer.role == Role::Parameter || buffer.role == Role::Gradient) continue;
            if (buffer.shape.rows == 0 || buffer.shape.cols != cols) continue;
            rows = position_block_add(rows, buffer.shape.rows);
        }
        return rows;
    }
    // 可证随位置轴缩放的种子行数：split 建立的 logits 上游种子槽（列数 = 位置轴）。
    // 0 = 没有 split 点或列数不符。
    [[nodiscard]] std::size_t provable_seed_rows() const
    {
        if (kernel_ || upstream_ >= buffers_.size()) return 0;
        const std::size_t cols = buffers_[logits_].shape.cols;
        const auto& seed = buffers_[upstream_];
        if (cols == 0 || seed.shape.rows == 0 || seed.shape.cols != cols) return 0;
        return seed.shape.rows;
    }

    // position_count = 调用方**声明**的位置数（0 = 不声明、不校验）。计划的 split
    // 张量只给出列数，"列数就是位置数"无法由计划自证（本仓夹具里 rows*cols 与
    // d_model*cols 会数值重合），所以位置数必须由调用方声明后才可证伪。
    [[nodiscard]] PositionBlockPlan position_block_plan(std::size_t capacity_bytes,
                                                        std::size_t position_count = 0) const
    {
        // 不声明额外账目 = 只算计划自己那块输出。这个默认口径逐字等于引入多缓冲
        // 之前的预算（既有调用点与断言不变）。
        return position_block_plan(capacity_bytes, position_count, PositionBlockAccount{});
    }

    [[nodiscard]] PositionBlockPlan position_block_plan(std::size_t capacity_bytes,
                                                        std::size_t position_count,
                                                        const PositionBlockAccount& account) const
    {
        PositionBlockPlan out;
        out.budget_declared = capacity_bytes != 0;
        out.capacity_bytes = capacity_bytes;
        out.element_bytes = sizeof(Scalar);
        out.alignment = account.alignment > 1 ? account.alignment : 1;
        out.activation_rows = account.activation_rows;
        out.reduction_units = account.reduction_units;
        out.seed_rows = account.seed_rows;
        // 声明的账目不得低于可证明的那一份：低估预算会让分块超支。0 = 显式声明
        // "这份缓冲不单独分配"（H 被就地消费、种子就地写回 logits 块）。
        EX_ASSERT_ALWAYS(account.activation_rows == 0 ||
                             account.activation_rows >= provable_activation_rows(),
                         "position block: activation rows below the provable position-scaled rows");
        EX_ASSERT_ALWAYS(account.seed_rows == 0 || account.seed_rows >= provable_seed_rows(),
                         "position block: seed rows below the provable position-scaled rows");
        // primitive region 没有 split 点，也就没有"损失之前的最后一个矩阵乘"，
        // 位置轴无从确定。
        if (kernel_)
        {
            out.tier = PositionBlockTier::Unsupported;
            out.reason = "计划没有可切分的位置轴（primitive region 没有 split 点）";
            return out;
        }
        const auto [rows, cols] = buffers_[logits_].shape;
        out.axis = cols;
        out.classes = rows;
        out.output_exposed = std::ranges::find(results_, logits_) != results_.end();
        out.position_bytes = position_block_footprint(1, rows, account).total;
        out.full_bytes = position_block_footprint(cols, rows, account).total;
        // 先校验类别行本身：rows 为 0 让下面的除法失去定义，rows 落不进元素
        // 字节域则乘法溢出。
        if (!rows || rows > kPositionBlockSizeMax / sizeof(Scalar))
        {
            out.tier = PositionBlockTier::Unsupported;
            out.reason = "类别行装不满一个位置（rows = " + std::to_string(rows) + "）";
            return out;
        }
        const std::size_t row_bytes = rows * sizeof(Scalar);
        out.full_output_bytes =
            cols > kPositionBlockSizeMax / row_bytes ? kPositionBlockSizeMax : cols * row_bytes;
        if (!cols)
        {
            out.tier = PositionBlockTier::Unsupported;
            out.reason = "位置轴为空（logits 没有位置列）";
            return out;
        }
        // 0 = 不声明预算：不需要分块，也就没有拒绝理由（哨兵先短路，再谈声明一致性）。
        if (!capacity_bytes) return out;
        if (position_count != 0 && position_count != cols)
        {
            out.tier = PositionBlockTier::Unsupported;
            out.reason = "split 张量列数（" + std::to_string(cols) + "）与声明的位置数（" +
                         std::to_string(position_count) +
                         "）不符——无法证明该轴是位置轴，分块推导拒绝";
            return out;
        }
        // 消费者要求整份输出时，预算连输出都放不下就没有任何可行分块。
        if (out.output_exposed && out.full_output_bytes > capacity_bytes)
        {
            const auto whole = position_block_footprint(cols, rows, account);
            out.tier = PositionBlockTier::BelowMinimum;
            out.minimum_bytes = out.full_bytes;
            out.shortfall_bytes = position_block_sub(out.minimum_bytes, capacity_bytes);
            out.dominant_term = position_block_dominant(whole);
            out.dominant_bytes = position_block_dominant_bytes(whole);
            out.reason = "外部要求完整输出，预算连输出都放不下（最低需要 " +
                         std::to_string(out.minimum_bytes) + " 字节）";
            return out;
        }
        // 账目随位置数单调不减 ⇒ 二分求最大可行块宽（饱和算术保证超界仍可比）。
        std::size_t low = 0, high = cols;
        while (low < high)
        {
            const std::size_t mid = low + (high - low + 1) / 2;
            if (position_block_footprint(mid, rows, account).total <= capacity_bytes) low = mid;
            else high = mid - 1;
        }
        if (low == 0)
        {
            const auto one = position_block_footprint(1, rows, account);
            out.tier = PositionBlockTier::BelowMinimum;
            out.minimum_bytes = out.position_bytes;
            out.shortfall_bytes = position_block_sub(out.minimum_bytes, capacity_bytes);
            out.dominant_term = position_block_dominant(one);
            out.dominant_bytes = position_block_dominant_bytes(one);
            out.reason = "预算不足一个位置的全部缓冲（最低需要 " +
                         std::to_string(out.minimum_bytes) + " 字节/位置）";
            return out;
        }
        // 整份输出一次放得下 ⇒ 没有切分收益，按不分块回答（tier 默认 Whole）。
        if (low >= cols) return out;
        const auto foot = position_block_footprint(low, rows, account);
        out.tier = PositionBlockTier::Partial;
        out.block = low;
        out.blocks = cols / low + (cols % low != 0 ? 1 : 0);
        out.tail_block = cols % low != 0 ? cols % low : low;
        out.block_bytes = foot.total;
        out.block_logits_bytes = foot.logits;
        out.block_activation_bytes = foot.activation;
        out.block_reduction_bytes = foot.reduction;
        out.block_seed_bytes = foot.seed;
        out.block_output_bytes = position_block_mul(low, row_bytes);
        return out;
    }
};

// Execution state is single-use. The session owns the command batch. A failed
// run cannot be resumed (gradient writes may already have been submitted).
class ModelFrame
{
    using Op = ModelProgram::Op;
    using Node = ModelProgram::Node;
    std::shared_ptr<const ModelProgram> plan_;
    ComputeEngine& engine_;
    std::vector<Tensor> values_;
    std::vector<Scalar> scalars_;
    enum class Phase
    {
        Ready,
        AwaitingGradient,
        Consumed
    };
    Phase phase_ = Phase::Ready;

    ModelFrame(std::shared_ptr<const ModelProgram> plan, ComputeEngine& engine)
        : plan_(std::move(plan)), engine_(engine), values_(plan_->buffers_.size())
    {
    }

    bool compatible(std::size_t slot, const Tensor& t) const
    {
        if (!plan_->buffers_[slot].shape.accepts(t) || t.device() != engine_.device()) return false;
        const auto local = engine_.import(t, Precision::F32);
        return local && local->same_storage(t);
    }

    exstl::Result<void> write_expression(const Node& node, std::span<const Tensor> args, Tensor& dst)
    {
        if (node.op == Op::Reduce)
            return engine_.eval_expr_reduce_into(node.spec, args, node.rows, node.cols, dst);
        if (node.arguments.empty())
            return engine_.eval_expr_into(node.spec, args, node.rows, node.cols, dst);

        auto spec = node.spec;
        for (const auto& [index, arg] : node.arguments) spec.rparams[index] = scalars_[arg];
        return engine_.eval_expr_into(spec, args, node.rows, node.cols, dst);
    }

    exstl::Result<Tensor> evaluate(const Node& node, std::span<const Tensor> args)
    {
        const auto shape = plan_->buffers_[node.output].shape;
        switch (node.op)
        {
        case Op::Eval:
            return engine_.eval_expr(node.spec, args, node.rows, node.cols);
        case Op::Reduce:
            return engine_.eval_expr_reduce(node.spec, args, node.rows, node.cols);
        case Op::Clone:
            return engine_.clone(args[0]);
        case Op::View:
            return engine_.reshape(args[0], shape.rows, shape.cols);
        case Op::Clear:
            break;
        case Op::Transpose:
            return engine_.transpose(args[0]);
        case Op::Rearrange:
            return engine_.rearrange_3d(args[0], node.rows, node.batch, node.cols, node.inverse);
        case Op::Gather:
            return engine_.gather_rows(args[0], args[1]);
        case Op::Literal:
            return upload_span(engine_, shape.rows, shape.cols, Precision::F32, node.literal);
        case Op::Zero:
            return engine_.try_create_tensor(shape.rows, shape.cols, Precision::F32,
                                             InitSpec::zero());
        case Op::Matmul:
            return engine_.matmul(args[0], args[1], node.params[0] != 0, node.params[1] != 0,
                                  Precision::F32);
        case Op::BatchedMatmul:
            return engine_.batched_matmul(args[0], args[1], node.params[0], node.params[1] != 0,
                                          node.params[2] != 0, node.coeffs[0], Precision::F32);
        case Op::MatmulBias:
            return engine_.matmul_with_bias(args[0], args[1], args[2], node.params[0] != 0,
                                            node.params[1] != 0, Precision::F32);
        case Op::Slice:
            return engine_.slice_rows(args[0], node.params[0], node.params[1]);
        case Op::RowReduce:
            return engine_.row_reduce_sum(args[0], Precision::F32);
        case Op::ColReduce:
            return engine_.col_reduce_sum(args[0], Precision::F32);
        case Op::ColReduceMax:
            return engine_.col_reduce_max(args[0], Precision::F32);
        case Op::GroupedReduce:
            return engine_.grouped_reduce_sum(args[0], node.params[0], node.params[1],
                                              Precision::F32);
        case Op::GroupedReduceMax:
            return engine_.grouped_reduce_max(args[0], node.params[0], node.params[1],
                                              Precision::F32);
        case Op::Im2col:
            return engine_.im2col(args[0], node.params[0], node.params[1], node.params[2],
                                  node.params[3], node.params[4], node.params[5], node.params[6],
                                  node.params[7]);
        case Op::Col2im:
            return engine_.col2im(args[0], node.params[0], node.params[1], node.params[2],
                                  node.params[3], node.params[4], node.params[5], node.params[6],
                                  node.params[7]);
        case Op::ScanPrefix:
            return engine_.scan_prefix_outer(args[0], args[1], args[2], args[3], args[4], args[5],
                                             node.params[0] != 0, node.params[1], node.params[2],
                                             node.params[3] != 0, args[6], node.params[4] != 0,
                                             Precision::F32);
        case Op::ScanSuffix:
            return engine_.scan_suffix_outer(args[0], args[1], args[2], node.params[0],
                                             node.params[1], node.params[2] != 0, args[3],
                                             node.params[3] != 0, Precision::F32);
        case Op::OuterCol:
            return engine_.outer_col(args[0], args[1], args[2], node.params[0], node.params[1] != 0,
                                     Precision::F32);
        case Op::Into:
        case Op::Scatter:
        case Op::Insert:
        case Op::AddInplace:
        case Op::ScaleInplace:
            break;
        }
        EX_FAIL("model program: invalid value producer");
    }

    // Match Model's two command windows. The loss or optimizer can require
    // its own synchronization boundary between and after these regions.
    exstl::Result<void> run(std::size_t first, std::size_t end)
    {
        InferenceScope batch(engine_);
        if (!batch.ok()) EX_FAIL(batch.error());
        std::vector<Tensor> args;
        std::optional<ExprSegment> region;
        for (auto i = first; i < end; ++i)
        {
            const auto& node = plan_->nodes_[i];
            if (node.begin_local)
            {
                EX_TRY_CHECK(engine_.begin_expr());
                region.emplace(engine_.keepalive());
            }
            if (node.begin_mode != SavedExprMode::Off &&
                engine_.try_begin_saved_expr(node.begin_mode))
                region.emplace(engine_.keepalive());
            args.clear();
            for (auto slot : node.reads)
                args.push_back(values_[slot]);
            auto& dst = values_[node.output];
            const auto& output = plan_->buffers_[node.output];
            if (output.frame_slot)
            {
                const auto [rows, cols] = output.shape;
                EX_TRY(scratch, engine_.acquire_program_scratch_impl(plan_, *output.frame_slot,
                                                                    rows, cols));
                dst = std::move(*scratch);
            }
            if (node.op == Op::Clear)
            {
                EX_TRY_CHECK(engine_.zero(dst));
            }
            else if (node.op == Op::Into || ((output.reuse_from || dst.valid()) &&
                                             (node.op == Op::Eval || node.op == Op::Reduce)))
            {
                if (node.op != Op::Into && output.reuse_from)
                    dst = std::move(values_[*output.reuse_from]);
                EX_TRY_CHECK(write_expression(node, args, dst));
            }
            else if (node.op == Op::Scatter)
            {
                EX_TRY_CHECK(engine_.scatter_add_rows(dst, args[0], args[1]));
            }
            else if (node.op == Op::Insert)
            {
                EX_TRY_CHECK(engine_.insert_rows(dst, node.params[0], args[0]));
            }
            else if (node.op == Op::AddInplace) { EX_TRY_CHECK(engine_.add_inplace(dst, args[0])); }
            else if (node.op == Op::ScaleInplace)
            {
                EX_TRY_CHECK(engine_.scale_inplace(dst, node.coeffs[0]));
            }
            else
            {
                EX_TRY(result, evaluate(node, args));
                if (!plan_->buffers_[node.output].shape.accepts(*result))
                    EX_FAIL("model program: unexpected result shape at node " + std::to_string(i));
                dst = std::move(*result);
            }
            for (auto slot : node.reads)
            {
                const auto& buffer = plan_->buffers_[slot];
                if (buffer.last_use == i && !buffer.retained) values_[slot] = {};
            }
            if (node.ends_region && region)
            {
                EX_TRY_CHECK(region->end());
                region.reset();
            }
        }
        return batch.finish();
    }

public:
    ModelFrame(const ModelFrame&) = delete;
    ModelFrame(ModelFrame&&) = default;

    static exstl::Result<ModelFrame> bind(std::shared_ptr<const ModelProgram> plan,
                                          ComputeEngine& engine, std::span<const Tensor> bindings,
                                          std::span<const Scalar> scalars = {})
    {
        if (!plan || bindings.size() != plan->bindings_.size())
            EX_FAIL("model program: binding count mismatch");
        ModelFrame frame(plan, engine);
        if (scalars.size() != plan->scalar_count_ ||
            !std::ranges::all_of(scalars, [](Scalar x) { return std::isfinite(x); }))
            EX_FAIL("model program: invalid scalar bindings");
        frame.scalars_.assign(scalars.begin(), scalars.end());
        std::unordered_set<std::uintptr_t> seen;
        for (std::size_t i = 0; i < bindings.size(); ++i)
        {
            const auto slot = plan->bindings_[i];
            const auto& t = bindings[i];
            if (!frame.compatible(slot, t))
                EX_FAIL("model program: incompatible binding " + std::to_string(i));
            if (!seen.insert(t.storage_id()).second) EX_FAIL("model program: aliased bindings");
            frame.values_[slot] = t;
        }
        return frame;
    }

    exstl::Result<std::vector<Tensor>> execute()
    {
        if (!plan_ || !plan_->kernel_ || phase_ != Phase::Ready)
            EX_FAIL("model program: expected an unused primitive region");
        phase_ = Phase::Consumed;
        EX_TRY_CHECK(run(0, plan_->nodes_.size()));
        std::vector<Tensor> outputs;
        for (auto slot : plan_->results_) outputs.push_back(values_[slot]);
        values_.clear();
        return outputs;
    }

    exstl::Result<Tensor> forward()
    {
        NN_PROF_SCOPE("program.forward");
        if (!plan_ || plan_->kernel_ || phase_ != Phase::Ready)
            EX_FAIL("model program: missing or already consumed forward region");
        phase_ = Phase::Consumed;
        EX_TRY_CHECK(run(0, plan_->split_));
        phase_ = Phase::AwaitingGradient;
        return std::move(values_[plan_->logits_]);
    }

    exstl::Result<Tensor> backward(const Tensor& upstream)
    {
        NN_PROF_SCOPE("program.backward");
        if (!plan_ || phase_ != Phase::AwaitingGradient) EX_FAIL("model program: missing forward");
        phase_ = Phase::Consumed;
        if (!compatible(plan_->upstream_, upstream))
            EX_FAIL("model program: incompatible output gradient");
        for (const auto& live : values_)
            if (live.valid() && upstream.same_storage(live))
                EX_FAIL("model program: output gradient aliases a live binding");
        values_[plan_->upstream_] = upstream;
        EX_TRY_CHECK(run(plan_->split_, plan_->nodes_.size()));
        Tensor result = std::move(values_[plan_->dx_]);
        values_.clear();
        return result;
    }
};

// Capture the DSL's device path on detached host storage. No operation is
// submitted to the training engine. Only explicit bindings can enter the IR.
class ModelRecorder final : public ComputeEngine, public ProgramInputs
{
    using Op = ModelProgram::Op;
    using Slot = ModelProgram::Slot;
    using Node = ModelProgram::Node;
    using Role = ModelProgram::Role;
    using Shape = ModelProgram::Shape;
    ModelProgram plan_;
    bool local_ = false;
    std::vector<Tensor> witnesses_;
    // The engine NVI increments the storage epoch after an in-place call.
    // A host write through an alias otherwise bypasses the recording backend.
    std::vector<std::uint64_t> expected_epochs_;
    std::unordered_map<std::uintptr_t, Slot> slots_;
    enum class Phase
    {
        Init,
        Forward,
        Backward,
        Sealed
    };
    Phase phase_ = Phase::Init;
    SavedExprMode mode_ = SavedExprMode::Off;
    std::size_t region_start_ = 0;

    exstl::Result<Slot> resolve(const Tensor& t) const
    {
        const auto it = slots_.find(t.storage_id());
        if (it == slots_.end()) EX_FAIL("model capture: unbound tensor or unclassified upload");
        if (expected_epochs_[it->second] != t.write_epoch())
            EX_FAIL("model capture: unrecorded write to bound storage");
        // A rejection must name the shape and the precision it got: a capture
        // failure has to be diagnosable from the log alone.
        if (!t.valid()) EX_FAIL("model capture: operand is not a live tensor");
        if (t.precision() != Precision::F32)
            EX_FAIL("model capture: FP32 operand required（" + t.shape_str() + " is " +
                    std::string(precision_name(t.precision())) + "）");
        const auto& shape = plan_.buffers_[it->second].shape;
        if (t.rows() != shape.rows || t.cols() != shape.cols)
            EX_FAIL("model capture: recorded view changed（recorded " + std::to_string(shape.rows) +
                    "×" + std::to_string(shape.cols) + "，got " + t.shape_str() + "）");
        return it->second;
    }

    exstl::Result<Slot> declare(const Tensor& t, Role role)
    {
        if (!t.valid() || !t.is_cpu() || t.precision() != Precision::F32)
            EX_FAIL("model capture: expected FP32 shape witness");
        const Slot slot = witnesses_.size();
        if (!slots_.emplace(t.storage_id(), slot).second)
            EX_FAIL("model capture: duplicate storage");
        witnesses_.push_back(t);
        expected_epochs_.push_back(t.write_epoch());
        plan_.buffers_.push_back({{t.rows(), t.cols()}, role});
        if (role != Role::Temporary && role != Role::Upstream) plan_.bindings_.push_back(slot);
        return slot;
    }

    exstl::Result<void> connect(Node& node, std::span<const Tensor> args)
    {
        if (phase_ != Phase::Forward && phase_ != Phase::Backward)
            EX_FAIL("model capture: outside recording region");
        for (const auto& t : args)
        {
            EX_TRY(slot, resolve(t));
            node.reads.push_back(*slot);
            plan_.buffers_[*slot].last_use = plan_.nodes_.size();
        }
        return {};
    }

    exstl::Result<Tensor> produce(Node node, std::span<const Tensor> args, Shape shape)
    {
        if (plan_.kernel_ && std::ranges::any_of(node.spec.rparams,
                                                [](Scalar x) { return !std::isfinite(x); }))
            EX_FAIL("program: dynamic scalars require an explicit destination");
        EX_TRY_CHECK(connect(node, args));
        EX_TRY(t, try_create_tensor(shape.rows, shape.cols, Precision::F32));
        EX_TRY(slot, declare(*t, Role::Temporary));
        node.output = *slot;
        plan_.nodes_.push_back(std::move(node));
        return std::move(*t);
    }

    exstl::Result<void> update(Node node, std::span<const Tensor> args, Tensor& dst)
    {
        EX_TRY_CHECK(connect(node, args));
        EX_TRY(slot, resolve(dst));
        auto& buffer = plan_.buffers_[*slot];
        // Attention scales Q in place. Store the destination as a read/write
        // dependency even when the expression does not list it as a leaf.
        const bool scratch =
            ModelProgram::writes_in_place(node.op) && buffer.role == Role::Temporary;
        const bool gradient = phase_ == Phase::Backward && buffer.role == Role::Gradient;
        const bool persistent = plan_.kernel_ && buffer.role == Role::Mutable;
        if (!scratch && !gradient && !persistent)
            EX_FAIL("model capture: illegal destination for in-place write");
        if (plan_.kernel_ && node.op == Op::Into)
        {
            for (std::size_t i = 0; i < node.spec.rparams.size(); ++i)
            {
                auto& value = node.spec.rparams[i];
                if (std::isfinite(value)) continue;
                const auto slot_id = std::bit_cast<std::uint32_t>(value) - kArgumentTag;
                if (slot_id >= plan_.scalar_count_) EX_FAIL("model capture: invalid scalar slot");
                node.arguments.emplace_back(i, slot_id);
                value = 0;
            }
        }
        ++expected_epochs_[*slot];
        buffer.last_use = plan_.nodes_.size();
        node.output = *slot;
        plan_.nodes_.push_back(std::move(node));
        return {};
    }

public:
    explicit ModelRecorder(ModelProgram::Scratch policy = ModelProgram::Scratch::Reuse)
        : ComputeEngine(kHostDomain)
    {
        plan_.scratch_ = policy;
    }
    // Only used in the detached DSL visitor. The tagged quiet NaN is replaced
    // by a slot before sealing, so equal-valued coefficients remain distinct.
    static constexpr std::uint32_t kArgumentTag = 0x7fc10000u;
    static constexpr Scalar argument(std::uint16_t index)
    { return std::bit_cast<Scalar>(kArgumentTag + index); }

    exstl::Result<void> begin_kernel(std::span<const Tensor> inputs,
                                     std::span<const Tensor> destinations, std::size_t scalar_count)
    {
        if (phase_ != Phase::Init || scalar_count > 65536)
            EX_FAIL("program: invalid primitive region");
        plan_.kernel_ = true;
        plan_.scalar_count_ = scalar_count;
        for (const auto& t : inputs) EX_TRY_CHECK(declare(t, Role::Input));
        for (const auto& t : destinations) EX_TRY_CHECK(declare(t, Role::Mutable));
        phase_ = Phase::Forward;
        return {};
    }

    exstl::Result<std::shared_ptr<const ModelProgram>> seal_kernel(std::span<const Tensor> outputs)
    {
        if (!plan_.kernel_ || phase_ != Phase::Forward || local_ || mode_ != SavedExprMode::Off ||
            plan_.nodes_.empty()) EX_FAIL("program: incomplete primitive region");
        for (const auto& t : witnesses_)
            EX_TRY_CHECK(resolve(t));
        for (const auto& t : outputs)
        {
            EX_TRY(slot, resolve(t));
            plan_.results_.push_back(*slot);
            plan_.buffers_[*slot].last_use = plan_.nodes_.size();
        }
        plan_.plan_workspace();
        EX_TRY_CHECK(plan_.validate_parameters_());
        phase_ = Phase::Sealed;
        return std::make_shared<const ModelProgram>(std::move(plan_));
    }
    // Select the device DSL lowering. Host shape witnesses never escape
    // capture and each operand must resolve to a declared slot.
    Device device() const noexcept override { return Device::GPU; }
    // Suppress real batch management while visiting the detached model.
    bool batch_active() const noexcept override { return true; }

    // Preserve the caller's eligible expression intervals and reduction policy.
    // The target engine still decides whether it can fuse each interval.
    bool try_begin_saved_expr(SavedExprMode mode) override
    {
        if (local_ || phase_ != Phase::Forward || mode_ != SavedExprMode::Off || mode == SavedExprMode::Off)
            return false;
        region_start_ = plan_.nodes_.size();
        mode_ = mode;
        return true;
    }

    // A reduction may join a local region only when its result lands in storage
    // nothing has written yet: the in-place entry is the one that refuses to run
    // inside a recording window, and a slot written earlier in the same plan makes
    // the replay take that path.
    [[nodiscard]] bool reduce_lands_in_fresh_storage_(std::size_t index) const
    {
        const Slot slot = plan_.nodes_[index].output;
        if (plan_.buffers_[slot].reuse_from) return false;
        for (std::size_t i = 0; i < index; ++i)
            if (plan_.nodes_[i].output == slot) return false;
        return true;
    }

    exstl::Result<void> end_expr() override
    {
        if (std::exchange(local_, false))
        {
            if (region_start_ == plan_.nodes_.size()) EX_FAIL("program: empty expression region");
            for (auto i = region_start_; i < plan_.nodes_.size(); ++i)
            {
                const Op op = plan_.nodes_[i].op;
                if (op == Op::Into || op == Op::Eval) continue;
                if (op == Op::Reduce && reduce_lands_in_fresh_storage_(i)) continue;
                EX_FAIL("program: non-expression in local region");
            }
            plan_.nodes_[region_start_].begin_local = true;
            plan_.nodes_.back().ends_region = true;
            return {};
        }
        if (mode_ == SavedExprMode::Off) EX_FAIL("model capture: missing saved expression region");
        const auto mode = std::exchange(mode_, SavedExprMode::Off);
        if (region_start_ == plan_.nodes_.size()) return {};
        for (auto i = region_start_; i < plan_.nodes_.size(); ++i)
        {
            const auto op = plan_.nodes_[i].op;
            if (op != Op::Eval && op != Op::Reduce)
                EX_FAIL("model capture: non-expression inside a saved region");
        }
        plan_.nodes_[region_start_].begin_mode = mode;
        plan_.nodes_.back().ends_region = true;
        return {};
    }

    exstl::Result<void> begin(const Tensor& input, std::span<const TensorRef> parameters,
                              std::span<const TensorRef> gradients)
    {
        if (phase_ != Phase::Init || parameters.size() != gradients.size())
            EX_FAIL("model capture: invalid recording start");
        EX_TRY_CHECK(declare(input, Role::Input));
        for (auto p : parameters)
            EX_TRY_CHECK(declare(p.get(), Role::Parameter));
        for (auto g : gradients)
            EX_TRY_CHECK(declare(g.get(), Role::Gradient));
        phase_ = Phase::Forward;
        return {};
    }

    exstl::Result<Tensor> split(const Tensor& logits)
    {
        if (plan_.kernel_) EX_FAIL("program: unexpected split");
        if (phase_ != Phase::Forward || mode_ != SavedExprMode::Off)
            EX_FAIL("model capture: incomplete forward region");
        EX_TRY(slot, resolve(logits));
        if (plan_.buffers_[*slot].role != Role::Temporary)
            EX_FAIL("model capture: logits must have independent storage");
        plan_.split_ = plan_.nodes_.size();
        plan_.logits_ = *slot;
        EX_TRY(grad, try_create_tensor(logits.rows(), logits.cols(), Precision::F32));
        EX_TRY(upstream, declare(*grad, Role::Upstream));
        plan_.upstream_ = *upstream;
        phase_ = Phase::Backward;
        return std::move(*grad);
    }

    exstl::Result<std::shared_ptr<const ModelProgram>> seal(const Tensor& dx)
    {
        if (phase_ != Phase::Backward || plan_.backward_count() == 0)
            EX_FAIL("model capture: missing backward region");
        EX_TRY(slot, resolve(dx));
        for (const auto& t : witnesses_)
            EX_TRY_CHECK(resolve(t));
        plan_.dx_ = *slot;
        // Loss may overwrite logits. Save the final forward version of each
        // other slot once, including temporaries updated in place.
        if (plan_.buffers_[plan_.logits_].last_use >= plan_.split_)
            EX_FAIL("model capture: backward requires overwritten logits");
        plan_.buffers_[plan_.dx_].last_use = plan_.nodes_.size();
        std::vector<bool> saved(plan_.buffers_.size());
        for (std::size_t i = 0; i < plan_.split_; ++i)
        {
            const auto out = plan_.nodes_[i].output;
            if (plan_.buffers_[out].last_use >= plan_.split_ && !saved[out])
            {
                saved[out] = true;
                plan_.saved_.push_back(out);
            }
        }
        plan_.plan_workspace();
        EX_TRY_CHECK(plan_.validate_parameters_());
        phase_ = Phase::Sealed;
        return std::make_shared<const ModelProgram>(std::move(plan_));
    }

    exstl::Result<Tensor> stream(std::size_t rows, std::size_t copies, std::size_t cols) override
    {
        if ((phase_ != Phase::Forward && phase_ != Phase::Backward) || !copies || !rows || !cols ||
            copies > std::numeric_limits<std::size_t>::max() / rows / cols)
            EX_FAIL("model capture: invalid stream layout");
        // A backward mask rebuild and all heads with the same layout share
        // one per-frame upload. Keep the binding live through its last use.
        for (const auto& stream : streams_)
            if (stream.rows == rows && stream.copies == copies && stream.cols == cols)
                return witnesses_[stream.slot];
        EX_TRY(t, try_create_tensor(1, rows * copies * cols, Precision::F32));
        EX_TRY(slot, declare(*t, Role::Stream));
        streams_.push_back({rows, copies, cols, *slot});
        return std::move(*t);
    }

    exstl::Result<Tensor> literal(std::size_t rows, std::size_t cols,
                                  std::span<const Scalar> values) override
    {
        if (!rows || !cols || values.size() / cols != rows || values.size() % cols)
            EX_FAIL("model capture: literal size mismatch");
        Node node(Op::Literal);
        node.literal.assign(values.begin(), values.end());
        return produce(std::move(node), {}, {rows, cols});
    }

    struct Stream
    { std::size_t rows, copies, cols, slot; };
    std::span<const Stream> streams() const { return streams_; }

private:
    std::vector<Stream> streams_;

    // Output shape of a contraction under the engine's own convention: A is
    // (batch*rows_per_batch, cols), transA swaps its row/column roles.
    static exstl::Result<Shape> contraction_shape_(const Tensor& A, const Tensor& B,
                                                   std::size_t batch, bool transA, bool transB)
    {
        if (!batch || A.rows() % batch || B.rows() % batch)
            EX_FAIL("model capture: batch does not divide the contraction rows");
        const auto a_rows = A.rows() / batch;
        const auto b_rows = B.rows() / batch;
        const auto m = transA ? A.cols() : a_rows;
        const auto n = transB ? b_rows : B.cols();
        const auto k = transA ? a_rows : A.cols();
        const auto k2 = transB ? B.cols() : b_rows;
        if (!m || !n || k != k2)
            EX_FAIL("model capture: incompatible contraction axes（A " + std::to_string(A.rows()) +
                    "×" + std::to_string(A.cols()) + (transA ? "^T" : "") + "，B " +
                    std::to_string(B.rows()) + "×" + std::to_string(B.cols()) +
                    (transB ? "^T" : "") + "，batch " + std::to_string(batch) + "）");
        if (batch > std::numeric_limits<std::size_t>::max() / m)
            EX_FAIL("model capture: contraction output overflows the shape domain");
        return Shape{batch * m, n};
    }

    exstl::Result<Tensor> create_tensor_impl(std::size_t rows, std::size_t cols,
                                             Precision p) override
    {
        if (p != Precision::F32) EX_FAIL("model capture: FP32 required");
        return detail::TensorAccess::cpu(rows, cols);
    }

    exstl::Result<Tensor> from_matrix_impl(const Matrix& m, Precision p) override
    {
        if (phase_ != Phase::Init) EX_FAIL("model capture: unexpected host import");
        return create_tensor_impl(m.rows(), m.cols(), p);
    }

    exstl::Result<void> zero_impl(Tensor& dst) override
    {
        if (phase_ == Phase::Init) return {};
        if (plan_.kernel_ && slots_.contains(dst.storage_id())) return update(Node(Op::Clear), {}, dst);
        if (phase_ == Phase::Sealed) EX_FAIL("model capture: recording already sealed");
        if (slots_.contains(dst.storage_id())) EX_FAIL("model capture: zero of an existing slot");
        EX_TRY(slot, declare(dst, Role::Temporary));
        ++expected_epochs_[*slot];
        Node node(Op::Zero);
        node.output = *slot;
        plan_.nodes_.push_back(std::move(node));
        return {};
    }

    exstl::Result<Tensor> reshape_impl(const Tensor& x, std::size_t rows, std::size_t cols) override
    {
        if (!plan_.kernel_) EX_FAIL("model capture: unsupported view");
        return produce(Node(Op::View), {&x, 1}, {rows, cols});
    }

    exstl::Result<Tensor> clone_impl(const Tensor& x) override
    { return produce(Node(Op::Clone), {&x, 1}, {x.rows(), x.cols()}); }

    exstl::Result<Tensor> transpose_impl(const Tensor& x) override
    { return produce(Node(Op::Transpose), {&x, 1}, {x.cols(), x.rows()}); }

    exstl::Result<Tensor> rearrange_3d_impl(const Tensor& x, std::size_t m, std::size_t b,
                                            std::size_t n, bool inverse) override
    {
        Node node(Op::Rearrange);
        node.rows = m;
        node.batch = b;
        node.cols = n;
        node.inverse = inverse;
        return produce(std::move(node), {&x, 1}, inverse ? Shape{m, b * n} : Shape{b * m, n});
    }

    exstl::Result<Tensor> gather_rows_impl(const Tensor& table, const Tensor& indices) override
    {
        const Tensor args[] = {table, indices};
        return produce(Node(Op::Gather), args, {indices.size(), table.cols()});
    }

    exstl::Result<void> scatter_add_rows_impl(Tensor& dst, const Tensor& indices,
                                              const Tensor& grad) override
    {
        const Tensor args[] = {indices, grad};
        return update(Node(Op::Scatter), args, dst);
    }

    static Node expression(Op op, const ExprSpec& spec, std::size_t rows, std::size_t cols)
    {
        Node node(op);
        node.spec = spec;
        node.rows = rows;
        node.cols = cols;
        return node;
    }

    exstl::Result<Tensor> eval_expr_impl(const ExprSpec& spec, std::span<const Tensor> inputs,
                                         std::size_t rows, std::size_t cols, Precision p) override
    {
        if (p != Precision::F32) EX_FAIL("model capture: FP32 expression required");
        return produce(expression(Op::Eval, spec, rows, cols), inputs, {rows, cols});
    }

    exstl::Result<Tensor> eval_expr_reduce_impl(const ExprSpec& spec,
                                                std::span<const Tensor> inputs, std::size_t rows,
                                                std::size_t cols, Precision p) override
    {
        const auto axis = expr_spec_reduce_axis(spec);
        if (p != Precision::F32 || axis < 0) EX_FAIL("model capture: invalid reduction");
        return produce(expression(Op::Reduce, spec, rows, cols), inputs,
                       {axis == 0 ? rows : 1, axis == 1 ? cols : 1});
    }

    exstl::Result<void> eval_expr_into_impl(const ExprSpec& spec, std::span<const Tensor> inputs,
                                            std::size_t rows, std::size_t cols,
                                            Tensor& out) override
    { return update(expression(Op::Into, spec, rows, cols), inputs, out); }


    // Entries with a stateful effect must refuse explicitly: the base class
    // answers offload and readback with a no-op or a 1x1 placeholder, so letting
    // them through would record a plan that silently drops that part of the work.
    exstl::Result<Tensor> create_offload_buffer_impl(std::size_t bytes) override
    {
        EX_FAIL("model capture: unsupported create_offload_buffer（" + std::to_string(bytes) +
                " bytes）");
    }
    exstl::Result<void> offload_save_impl(const Tensor& buffer, std::size_t byte_offset,
                                          const Tensor& src) override
    {
        EX_FAIL("model capture: unsupported offload_save（buffer " + buffer.shape_str() +
                "，offset " + std::to_string(byte_offset) + "，src " + src.shape_str() + "）");
    }
    exstl::Result<Tensor> offload_restore_impl(const Tensor& buffer, std::size_t byte_offset,
                                               std::size_t rows, std::size_t cols,
                                               Precision P) override
    {
        EX_FAIL("model capture: unsupported offload_restore（buffer " + buffer.shape_str() +
                "，offset " + std::to_string(byte_offset) + "，" + std::to_string(rows) + "×" +
                std::to_string(cols) + " " + precision_name(P) + "）");
    }
    exstl::Result<void> submit_scalar_readback_impl(std::size_t slot, const Tensor& t) override
    {
        EX_FAIL("model capture: unsupported submit_scalar_readback（slot " + std::to_string(slot) +
                "，" + t.shape_str() + "）");
    }
    exstl::Result<void> copy_into(Tensor& dst, const Tensor& src) override
    {
        EX_FAIL("model capture: unsupported copy_into（dst " + dst.shape_str() + "，src " +
                src.shape_str() + "）");
    }
    exstl::Result<void> cast_into(const Tensor& src, Tensor& dst) override
    {
        EX_FAIL("model capture: unsupported cast_into（src " + src.shape_str() + " " +
                precision_name(src.precision()) + "，dst " + dst.shape_str() + " " +
                precision_name(dst.precision()) + "）");
    }
    // Same-precision cast is a zero-copy alias in the base class; anything else
    // is a precision change the capture path does not carry.
    exstl::Result<Tensor> cast_impl(const Tensor& src, Precision dst) override
    {
        if (src.precision() != dst)
            EX_FAIL("model capture: cast requires matching precision（" + src.shape_str() + " " +
                    precision_name(src.precision()) + " → " + precision_name(dst) + "）");
        return src;
    }
    exstl::Result<void> eval_expr_reduce_into_impl(const ExprSpec&, std::span<const Tensor>,
                                                   std::size_t, std::size_t, Tensor& out) override
    { EX_FAIL("model capture: unsupported eval_expr_reduce_into（" + out.shape_str() + "）"); }
    exstl::Result<void> eval_expr_multi_into_impl(const ExprSpec&, std::span<const Tensor>,
                                                  std::size_t, std::size_t,
                                                  std::span<Tensor> outs) override
    {
        EX_FAIL("model capture: unsupported eval_expr_multi_into（" + std::to_string(outs.size()) +
                " outputs）");
    }

    // Operations outside the certified surface fail at capture time.
    exstl::Result<void> begin_batch() override
    { EX_FAIL("model capture: unsupported begin_batch"); }
    exstl::Result<void> end_batch() override { EX_FAIL("model capture: unsupported end_batch"); }
    exstl::Result<void> begin_expr() override
    {
        if (!plan_.kernel_ || phase_ != Phase::Forward || local_ || mode_ != SavedExprMode::Off)
            EX_FAIL("program: nested or misplaced expression region");
        local_ = true;
        region_start_ = plan_.nodes_.size();
        return {};
    }
    exstl::Result<Matrix> to_matrix(const Tensor&, Precision) override
    { EX_FAIL("model capture: unsupported to_matrix"); }
    exstl::Result<void> copy_from_impl(Tensor&, const Matrix&, bool) override
    { EX_FAIL("model capture: unsupported copy_from"); }
    // Contiguous row windows: the engine copies them, so the plan stores the
    // interval and the frame re-checks the result shape like any other producer.
    exstl::Result<Tensor> slice_rows_impl(const Tensor& src, std::size_t start_row,
                                          std::size_t count) override
    {
        if (src.precision() != Precision::F32)
            EX_FAIL("model capture: slice_rows requires FP32 operands（" + src.shape_str() + " " +
                    precision_name(src.precision()) + "）");
        if (!count || start_row > src.rows() || count > src.rows() - start_row)
            EX_FAIL("model capture: slice_rows out of range（rows " + std::to_string(src.rows()) +
                    "，start " + std::to_string(start_row) + "，count " + std::to_string(count) +
                    "）");
        Node node(Op::Slice);
        node.params = {start_row, count};
        return produce(std::move(node), {&src, 1}, {count, src.cols()});
    }
    exstl::Result<void> insert_rows_impl(Tensor& dst, std::size_t dst_start_row,
                                         const Tensor& src) override
    {
        if (dst.precision() != Precision::F32 || src.precision() != Precision::F32)
            EX_FAIL("model capture: insert_rows requires FP32 operands（dst " + dst.shape_str() +
                    "，src " + src.shape_str() + "）");
        if (dst.cols() != src.cols() || dst_start_row > dst.rows() ||
            src.rows() > dst.rows() - dst_start_row)
            EX_FAIL("model capture: insert_rows out of range（dst " + dst.shape_str() + "，start " +
                    std::to_string(dst_start_row) + "，src " + src.shape_str() + "）");
        Node node(Op::Insert);
        node.params = {dst_start_row};
        return update(std::move(node), {&src, 1}, dst);
    }
    // The window geometry is checked against the engine's own output formula:
    // the epilogue does not verify OH/OW itself, so a wrong pair would silently
    // read out of the declared domain.
    static exstl::Result<void> check_window_(const char* op, std::size_t C, std::size_t H,
                                             std::size_t W, std::size_t k, std::size_t stride,
                                             std::size_t pad, std::size_t OH, std::size_t OW)
    {
        if (!C || !H || !W || !k || !stride || !OH || !OW)
            EX_FAIL(std::string("model capture: ") + op + " needs positive C/H/W/k/stride/OH/OW");
        if (C > std::numeric_limits<std::size_t>::max() / H / W)
            EX_FAIL(std::string("model capture: ") + op + " input domain overflows（C " +
                    std::to_string(C) + "，H " + std::to_string(H) + "，W " + std::to_string(W) +
                    "）");
        if (H + 2 * pad < k || W + 2 * pad < k)
            EX_FAIL(std::string("model capture: ") + op +
                    " window is larger than the padded input（H " + std::to_string(H) + "，W " +
                    std::to_string(W) + "，k " + std::to_string(k) + "，pad " +
                    std::to_string(pad) + "）");
        if ((H + 2 * pad - k) / stride + 1 != OH || (W + 2 * pad - k) / stride + 1 != OW)
            EX_FAIL(std::string("model capture: ") + op +
                    " output size disagrees with (H,W,k,stride,pad)（OH " + std::to_string(OH) +
                    "，OW " + std::to_string(OW) + "）");
        return {};
    }
    exstl::Result<Tensor> im2col_impl(const Tensor& x, std::size_t C, std::size_t H, std::size_t W,
                                      std::size_t k, std::size_t stride, std::size_t pad,
                                      std::size_t OH, std::size_t OW) override
    {
        if (x.precision() != Precision::F32)
            EX_FAIL("model capture: im2col requires FP32 operands（" + x.shape_str() + "）");
        EX_TRY_CHECK(check_window_("im2col", C, H, W, k, stride, pad, OH, OW));
        if (x.rows() != C * H * W)
            EX_FAIL("model capture: im2col input must be (C*H*W, B)（" + x.shape_str() +
                    "，C*H*W " + std::to_string(C * H * W) + "）");
        Node node(Op::Im2col);
        node.params = {C, H, W, k, stride, pad, OH, OW};
        return produce(std::move(node), {&x, 1}, {C * k * k, x.cols() * OH * OW});
    }
    exstl::Result<Tensor> col2im_impl(const Tensor& col, std::size_t C, std::size_t H,
                                      std::size_t W, std::size_t k, std::size_t stride,
                                      std::size_t pad, std::size_t OH, std::size_t OW) override
    {
        if (col.precision() != Precision::F32)
            EX_FAIL("model capture: col2im requires FP32 operands（" + col.shape_str() + "）");
        EX_TRY_CHECK(check_window_("col2im", C, H, W, k, stride, pad, OH, OW));
        if (col.rows() != C * k * k || col.cols() % (OH * OW))
            EX_FAIL("model capture: col2im input must be (C*k*k, B*OH*OW)（" + col.shape_str() +
                    "）");
        Node node(Op::Col2im);
        node.params = {C, H, W, k, stride, pad, OH, OW};
        return produce(std::move(node), {&col, 1}, {C * H * W, col.cols() / (OH * OW)});
    }
    // Direct primitives replay the entry that recorded them; the frame re-checks
    // the real result shape, so a wrong derivation cannot pass silently.
    exstl::Result<Tensor> matmul_impl(const Tensor& A, const Tensor& B, bool transA, bool transB,
                                      Precision P) override
    {
        if (P != Precision::F32) EX_FAIL("model capture: FP32 matmul required");
        if (A.precision() != Precision::F32 || B.precision() != Precision::F32)
            EX_FAIL("model capture: matmul requires FP32 operands（A " + A.shape_str() + " " +
                    precision_name(A.precision()) + "，B " + B.shape_str() + " " +
                    precision_name(B.precision()) + "）");
        EX_TRY(derived, contraction_shape_(A, B, 1, transA, transB));
        const Shape shape = *derived;
        Node node(Op::Matmul);
        node.params = {transA ? 1u : 0u, transB ? 1u : 0u};
        const Tensor args[] = {A, B};
        return produce(std::move(node), args, shape);
    }
    exstl::Result<Tensor> batched_matmul_impl(const Tensor& A, const Tensor& B, std::size_t batch,
                                              bool transA, bool transB, Scalar alpha,
                                              Precision P) override
    {
        if (P != Precision::F32) EX_FAIL("model capture: FP32 batched_matmul required");
        if (A.precision() != Precision::F32 || B.precision() != Precision::F32)
            EX_FAIL("model capture: batched_matmul requires FP32 operands（A " + A.shape_str() +
                    " " + precision_name(A.precision()) + "，B " + B.shape_str() + " " +
                    precision_name(B.precision()) + "）");
        if (!std::isfinite(alpha)) EX_FAIL("model capture: non-finite batched_matmul scale");
        EX_TRY(derived, contraction_shape_(A, B, batch, transA, transB));
        const Shape shape = *derived;
        Node node(Op::BatchedMatmul);
        node.params = {batch, transA ? 1u : 0u, transB ? 1u : 0u};
        node.coeffs = {alpha};
        const Tensor args[] = {A, B};
        return produce(std::move(node), args, shape);
    }
    exstl::Result<Tensor> matmul_with_bias_impl(const Tensor& A, const Tensor& B,
                                                const Tensor& bias, bool transA, bool transB,
                                                Precision P) override
    {
        if (P != Precision::F32) EX_FAIL("model capture: FP32 matmul_with_bias required");
        if (A.precision() != Precision::F32 || B.precision() != Precision::F32 ||
            bias.precision() != Precision::F32)
            EX_FAIL("model capture: matmul_with_bias requires FP32 operands（A " + A.shape_str() +
                    " " + precision_name(A.precision()) + "，B " + B.shape_str() + " " +
                    precision_name(B.precision()) + "，bias " + bias.shape_str() + " " +
                    precision_name(bias.precision()) + "）");
        EX_TRY(derived, contraction_shape_(A, B, 1, transA, transB));
        const Shape shape = *derived;
        // A row vector is the only bias form the row-broadcast view certifies.
        if (bias.rows() != shape.rows || bias.cols() != 1)
            EX_FAIL("model capture: bias must be (rows, 1) for matmul_with_bias");
        Node node(Op::MatmulBias);
        node.params = {transA ? 1u : 0u, transB ? 1u : 0u};
        const Tensor args[] = {A, B, bias};
        return produce(std::move(node), args, shape);
    }
    exstl::Result<void> add_inplace_impl(Tensor& A, const Tensor& B) override
    {
        if (A.precision() != Precision::F32 || B.precision() != Precision::F32 ||
            A.rows() != B.rows() || A.cols() != B.cols())
            EX_FAIL("model capture: add_inplace needs matching FP32 shapes（A " + A.shape_str() +
                    "，B " + B.shape_str() + "）");
        return update(Node(Op::AddInplace), {&B, 1}, A);
    }
    exstl::Result<void> scale_inplace_impl(Tensor& A, Scalar s) override
    {
        if (!std::isfinite(s)) EX_FAIL("model capture: non-finite scale on " + A.shape_str());
        Node node(Op::ScaleInplace);
        node.coeffs = {s};
        return update(std::move(node), {}, A);
    }
    // The scans fix the head layout, the running-state layout and the per-position
    // accumulation order; the headers state which of those a caller may vary.
    static exstl::Result<void> check_scan_(const char* op, const Tensor& lead, std::size_t dk,
                                           std::size_t heads, bool has_bnd, const Tensor& bnd)
    {
        if (!dk || !heads)
            EX_FAIL(std::string("model capture: ") + op + " needs dk/heads > 0（dk " +
                    std::to_string(dk) + "，heads " + std::to_string(heads) + "）");
        if (lead.rows() % (dk * heads))
            EX_FAIL(std::string("model capture: ") + op + " rows are not divisible by H*dk（" +
                    lead.shape_str() + "，H*dk " + std::to_string(dk * heads) + "）");
        if (has_bnd)
        {
            const auto expected = (lead.rows() / (dk * heads)) * lead.cols();
            if (bnd.rows() != 1 || bnd.cols() != expected)
                EX_FAIL(std::string("model capture: ") + op + " boundary must be (1, B*seq)（" +
                        bnd.shape_str() + "，expected 1×" + std::to_string(expected) + "）");
        }
        return {};
    }
    exstl::Result<Tensor> scan_prefix_outer_impl(const Tensor& K, const Tensor& V, const Tensor& P,
                                                 const Tensor& R, const Tensor& A0,
                                                 const Tensor& B0, bool has_state, std::size_t dk,
                                                 std::size_t heads, bool causal,
                                                 const Tensor& boundary, bool has_bnd,
                                                 Precision prec) override
    {
        if (prec != Precision::F32 || K.precision() != Precision::F32 ||
            V.precision() != Precision::F32 || P.precision() != Precision::F32 ||
            R.precision() != Precision::F32)
            EX_FAIL("model capture: scan_prefix_outer requires FP32（" + K.shape_str() + "）");
        EX_TRY_CHECK(check_scan_("scan_prefix_outer", K, dk, heads, has_bnd, boundary));
        const auto row_shape = Shape{K.rows(), K.cols()};
        const auto same = [&](const Tensor& t, const Shape& s,
                              const char* name) -> exstl::Result<void>
        {
            if (t.rows() != s.rows || t.cols() != s.cols)
                EX_FAIL(std::string("model capture: scan_prefix_outer ") + name +
                        " shape mismatch（" + t.shape_str() + "，expected " +
                        std::to_string(s.rows) + "×" + std::to_string(s.cols) + "）");
            return {};
        };
        EX_TRY_CHECK(same(V, row_shape, "V"));
        EX_TRY_CHECK(same(P, row_shape, "P"));
        EX_TRY_CHECK(same(R, row_shape, "R"));
        if (has_state)
        {
            EX_TRY_CHECK(same(A0, {heads * dk, dk}, "A0"));
            EX_TRY_CHECK(same(B0, {heads * dk, dk}, "B0"));
        }
        Node node(Op::ScanPrefix);
        node.params = {has_state ? 1u : 0u, dk, heads, causal ? 1u : 0u, has_bnd ? 1u : 0u};
        const Tensor args[] = {K, V, P, R, A0, B0, boundary};
        return produce(std::move(node), args, {K.rows() * 5, K.cols()});
    }
    exstl::Result<Tensor> scan_suffix_outer_impl(const Tensor& D, const Tensor& X, const Tensor& Y,
                                                 std::size_t dk, std::size_t heads, bool causal,
                                                 const Tensor& boundary, bool has_bnd,
                                                 Precision prec) override
    {
        if (prec != Precision::F32 || D.precision() != Precision::F32 ||
            X.precision() != Precision::F32 || Y.precision() != Precision::F32)
            EX_FAIL("model capture: scan_suffix_outer requires FP32（" + X.shape_str() + "）");
        EX_TRY_CHECK(check_scan_("scan_suffix_outer", X, dk, heads, has_bnd, boundary));
        if (D.rows() != X.rows() * dk || D.cols() != X.cols())
            EX_FAIL("model capture: scan_suffix_outer D must be (B*H*dk*dk, seq)（" +
                    D.shape_str() + "，X " + X.shape_str() + "，dk " + std::to_string(dk) + "）");
        if (Y.rows() != X.rows() || Y.cols() != X.cols())
            EX_FAIL("model capture: scan_suffix_outer X/Y shape mismatch（" + X.shape_str() +
                    " vs " + Y.shape_str() + "）");
        Node node(Op::ScanSuffix);
        node.params = {dk, heads, causal ? 1u : 0u, has_bnd ? 1u : 0u};
        const Tensor args[] = {D, X, Y, boundary};
        return produce(std::move(node), args, {X.rows() * 3, X.cols()});
    }
    exstl::Result<Tensor> outer_col_impl(const Tensor& P, const Tensor& R, const Tensor& S,
                                         std::size_t dk, bool has_scale, Precision prec) override
    {
        if (prec != Precision::F32 || P.precision() != Precision::F32 ||
            R.precision() != Precision::F32)
            EX_FAIL("model capture: outer_col requires FP32（" + P.shape_str() + "）");
        if (!dk || P.rows() % dk)
            EX_FAIL("model capture: outer_col rows are not divisible by dk（" + P.shape_str() +
                    "，dk " + std::to_string(dk) + "）");
        if (R.rows() != P.rows() || R.cols() != P.cols())
            EX_FAIL("model capture: outer_col P/R shape mismatch（" + P.shape_str() + " vs " +
                    R.shape_str() + "）");
        if (has_scale && (S.rows() != P.rows() || S.cols() != P.cols()))
            EX_FAIL("model capture: outer_col scale must match P（" + S.shape_str() + " vs " +
                    P.shape_str() + "）");
        Node node(Op::OuterCol);
        node.params = {dk, has_scale ? 1u : 0u};
        const Tensor args[] = {P, R, S};
        return produce(std::move(node), args, {P.rows() * dk, P.cols()});
    }
    // Reductions keep their own entry: the engine accumulates in its own order,
    // and col_reduce_max / grouped_reduce_sum have direct callers inside layers.
    exstl::Result<Tensor> row_reduce_sum_impl(const Tensor& A, Precision P) override
    {
        if (P != Precision::F32 || A.precision() != Precision::F32)
            EX_FAIL("model capture: row_reduce_sum requires FP32（" + A.shape_str() + " " +
                    precision_name(A.precision()) + "）");
        return produce(Node(Op::RowReduce), {&A, 1}, {A.rows(), 1});
    }
    exstl::Result<Tensor> col_reduce_sum_impl(const Tensor& A, Precision P) override
    {
        if (P != Precision::F32 || A.precision() != Precision::F32)
            EX_FAIL("model capture: col_reduce_sum requires FP32（" + A.shape_str() + " " +
                    precision_name(A.precision()) + "）");
        return produce(Node(Op::ColReduce), {&A, 1}, {1, A.cols()});
    }
    exstl::Result<Tensor> col_reduce_max_impl(const Tensor& A, Precision P) override
    {
        if (P != Precision::F32 || A.precision() != Precision::F32)
            EX_FAIL("model capture: col_reduce_max requires FP32（" + A.shape_str() + " " +
                    precision_name(A.precision()) + "）");
        return produce(Node(Op::ColReduceMax), {&A, 1}, {1, A.cols()});
    }
    static exstl::Result<void> check_groups_(const Tensor& x, std::size_t G, std::size_t R)
    {
        if (!G || !R || G > std::numeric_limits<std::size_t>::max() / R)
            EX_FAIL("model capture: invalid group shape（G " + std::to_string(G) + "，R " +
                    std::to_string(R) + "）");
        if (x.rows() != G * R)
            EX_FAIL("model capture: grouped reduce needs G*R rows（rows " +
                    std::to_string(x.rows()) + "，G " + std::to_string(G) + "，R " +
                    std::to_string(R) + "）");
        return {};
    }
    exstl::Result<Tensor> grouped_reduce_sum_impl(const Tensor& x, std::size_t G, std::size_t R,
                                                  Precision P) override
    {
        if (P != Precision::F32 || x.precision() != Precision::F32)
            EX_FAIL("model capture: grouped_reduce_sum requires FP32（" + x.shape_str() + "）");
        EX_TRY_CHECK(check_groups_(x, G, R));
        Node node(Op::GroupedReduce);
        node.params = {G, R};
        return produce(std::move(node), {&x, 1}, {G, x.cols()});
    }
    exstl::Result<Tensor> grouped_reduce_max_impl(const Tensor& x, std::size_t G, std::size_t R,
                                                  Precision P) override
    {
        if (P != Precision::F32 || x.precision() != Precision::F32)
            EX_FAIL("model capture: grouped_reduce_max requires FP32（" + x.shape_str() + "）");
        EX_TRY_CHECK(check_groups_(x, G, R));
        Node node(Op::GroupedReduceMax);
        node.params = {G, R};
        return produce(std::move(node), {&x, 1}, {G, x.cols()});
    }
};
} // namespace nn
