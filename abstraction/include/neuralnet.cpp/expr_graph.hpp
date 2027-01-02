#pragma once

// ═══════════════════════════════════════════════════════════════════════════
//  expr_graph.hpp — 图 IR + 融合分析（IR-C）
//
//  取舍记录与恢复立项见 docs/history/history.md「IR-C 定位修正与恢复立项」。
//  两项当前约束：
//    1. 图节点带 Precision，融合要求成员精度一致（混精度链拼接会把不同精度
//       语义塞进单 kernel = 静默错值）；
//    2. Tensor 占位标记经公共元数据访问器（virtual_tag/
//       set_virtual_tag），存储访问收口在引擎域内。
//
//  对应文档 `docs/internal/03-ir-optimization.md` IR-C：把扁平 ExprSpec 演进为图 IR
//  （DAG），为 begin_expr/end_expr 提供多表达式融合分析。
//
//  图结构：
//    - 节点 = 一次 eval_expr / eval_expr_reduce（一个 canonical ExprSpec）。
//    - 边 = 数据依赖：节点的某个输入槽引用前序节点的输出（虚拟寄存器）。
//    - 录制：begin_expr 开启录制图；期间每次表达式求值把节点加入图并返回
//      携带 virtual_tag 的占位 Tensor；end_expr 做融合分析并产出 kernel 序列。
//
//  融合策略（本阶段落地：逐元素链拼接）：
//    - 相邻节点 A → B（B 以 Linear 视图消费 A 的输出，且 A 无其他消费者）
//      且 A、B 均为逐元素（无归约）、形状相同、精度相同 → 把 A 的指令内联进 B，
//      A 的输出寄存器直接作为 B 的操作数 → 中间结果不落显存，一次 dispatch。
//    - 归约表达式 / 归约输出 / matmul 等作为融合边界 → 独立 kernel。
//    - 拼接后 canonicalize + validate；超限（instrs/regs/inputs/consts）
//      或非法 → 放弃融合（保守，保证正确性优先）。
//
//  确定性铁律（与 expr_opt.hpp 一致）：贪心按节点序从前到后；拼接重映射
//  顺序固定；结果经 canonicalize_expr_spec 统一规范化（两端一致）。
// ═══════════════════════════════════════════════════════════════════════════

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <exstl/assert.hpp>   // EX_ASSERT_ALWAYS（D04 归约切点的结构不变量）

#include "compute_tensor.hpp"
#include "core_domain.hpp"
#include "core_env.hpp"   // RV-09：环境变量读取唯一入口
#include <neuralnet.cpp/precision.hpp>
#include "expr_spec.hpp"
#include "expr_opt.hpp"

namespace nn
{

// ── 占位标记发号器（跨图全局唯一）────────────────────────────────────────
// P2 实测坑：tag 若用节点局部编号（node+1），跨录制图会撞车——Adam 多张量
// 步进里第 2 个张量的 K1 带着**上一张量/上一步**的 tag=1，被新图误识别为
// 本图节点 0 的输出（GPU 锚位偏移、静默错值；CPU 无录制路径不受影响）。
// 全局唯一发号后，陈旧 tag 永不命中（node_by_tag 只登记本图的号）。
[[nodiscard]] inline std::uint64_t next_virtual_tag() noexcept
{
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

// ── 节点结构哈希（镜像 expr_spec_key 的字段口径，直接产出 u64）───────────
// P11：图计划缓存只需要一个**数值** key 分量，不需要 16 位 hex 字符串。
// expr_spec_key 内部先算出同一个 FNV-1a 值、再格式化进字符串；这里省掉
// 字符串（录制期每节点一次），命中路径不再重建 key 串。
// 字段口径必须与 expr_spec_key 一致：**结构进哈希、运行期值不进**
// （view param、consts/rparams 值、matmul k/batch/trans、fold k 均排除）。
// ⚠ 该哈希只用于**进程内**计划缓存索引（不是 shader 身份；shader 身份
//   仍由 expr_spec_key 字符串承担）。它**刻意排除**运行期值，因此被排除的
//   字段必须在命中计划时另行处理，否则同结构不同值的图会沿用首次建计划的
//   值（静默错值 / GPU 越界读，见 #M1）：
//     · views[].param/param2、matmul k/batch/trans、fold k → 由
//       `instantiate_plan_into` 按当前图重推导；
//     · const 值 → 进 `graph_cache_key`（池布局依赖值本身，无法按下标回填）。
[[nodiscard]] inline std::uint64_t expr_spec_struct_hash(const ExprSpec& s) noexcept
{
    constexpr std::uint64_t kFnvOffset = 0xcbf29ce484222325ull; // FNV-1a 64 offset
    constexpr std::uint64_t kFnvPrime = 0x100000001b3ull;
    std::uint64_t h = kFnvOffset;
    const auto feed = [&h](const void* p, std::size_t n)
    {
        const auto* b = static_cast<const std::uint8_t*>(p);
        for (std::size_t i = 0; i < n; ++i)
        {
            h ^= static_cast<std::uint64_t>(b[i]);
            h *= kFnvPrime;
        }
    };
    const auto feed_u32 = [&](std::uint32_t v) { feed(&v, sizeof(v)); };
    feed_u32(s.num_regs);
    feed_u32(static_cast<std::uint32_t>(s.extras.size()));
    for (const auto e : s.extras) feed(&e, 1);
    feed_u32(static_cast<std::uint32_t>(s.instrs.size()));
    for (const auto& in : s.instrs)
    {
        feed(&in.op, 1);
        feed(&in.dst, 1);
        feed(&in.a, sizeof(in.a));
        feed(&in.b, sizeof(in.b));
        feed(&in.c, sizeof(in.c));
    }
    feed_u32(static_cast<std::uint32_t>(s.views.size()));
    for (const auto& v : s.views)
    {
        feed(&v.kind, 1);
        feed(&v.negate_first_half, 1);
        if (!expr_view_has_runtime_param(static_cast<ExprViewKind>(v.kind)))
        {
            feed_u32(v.param);
            feed_u32(v.param2);
        }
    }
    // 常量池 / RParam：只喂个数（runtime 值不进哈希，同 expr_spec_key）。
    feed_u32(static_cast<std::uint32_t>(s.consts.size()));
    feed_u32(static_cast<std::uint32_t>(s.rparams.size()));
    if (s.matmul)
    {
        feed(&s.matmul->a_input, 1);
        feed(&s.matmul->b_input, 1);
    }
    if (s.fold)
    {
        feed(&s.fold->num_state, 1);
        feed_u32(static_cast<std::uint32_t>(s.fold->inits.size()));
        for (const auto& v : s.fold->inits) feed(&v, sizeof(v));
        const auto feed_seq = [&](const std::vector<ExprInstr>& seq)
        {
            feed_u32(static_cast<std::uint32_t>(seq.size()));
            for (const auto& in : seq)
            {
                feed(&in.op, 1);
                feed(&in.dst, 1);
                feed(&in.a, sizeof(in.a));
                feed(&in.b, sizeof(in.b));
                feed(&in.c, sizeof(in.c));
            }
        };
        feed_seq(s.fold->body);
        feed_seq(s.fold->finalize);
        if (s.fold->matmul)
        {
            feed(&s.fold->matmul->a_input, 1);
            feed(&s.fold->matmul->b_input, 1);
            feed(&s.fold->matmul->transA, 1);
            feed(&s.fold->matmul->transB, 1);
        }
        if (s.fold->vecacc)
        {
            feed(&s.fold->vecacc->vec_state, 1);
            feed(&s.fold->vecacc->weight_reg, 1);
            feed(&s.fold->vecacc->b_input, 1);
            feed(&s.fold->vecacc->scale_reg, 1);
            feed(&s.fold->vecacc->has_scale, 1);
        }
        feed(&s.fold->tri_skip, 1);
    }
    return h;
}

// ── 图 IR 节点 ────────────────────────────────────────────────────────────
struct ExprGraphNode
{
    ExprSpec spec;          // canonical IR（录制时已 canonicalize）
    std::uint64_t spec_hash = 0;  // P11：spec 的结构哈希（见 expr_spec_struct_hash）
    std::size_t rows = 0;      // 输出形状（统一网格 (rows, cols)）
    std::size_t cols = 0;
    bool vector_out = false;  // 输出为归约向量（(rows,1)/(1,cols)）
    Precision prec = Precision::F32;  // 求值精度（恢复时新增：融合成员须一致）
    // RV-03：本节点的**写目标存储标识**（Tensor::storage_id()）。0 = 本节点输出
    // 是一块新占位存储（dsl::compute 建的新张量）；非 0 = 目标传递节点
    // （dsl::compute_into / eval_expr_into 写进既有张量）。用于把"同目标的多次写"
    // 显式建边——这是纯数据流图看不见的顺序隐患（见 dst_order_constraints）。
    std::uintptr_t dst_id = 0;
    // 依赖：dep_of_input[k] = 该输入槽依赖的图节点下标；-1 = 外部输入。
    // 长度 == spec.views.size()（与输入一一对应）。
    std::vector<int> dep_of_input;
    // 外部输入张量：dep_of_input[k] < 0 时有效（Layer 传入的真实输入）。
    std::vector<Tensor> input_tensors;
};

// ── 图（录制期累积） ─────────────────────────────────────────────────────
// D3 修复：node_outputs 移入 ExprGraph（随图一起堆分配、thread-local 指针
// 持有），消除 GpuEngine 成员 node_outputs_ 的跨线程共享数据竞争。
// 保存激活时保留所有成员输出，反向可继续引用任意中间结果。
// Reproducible 保持分段求和顺序，Fast 允许对融合投影使用单遍求和。
enum class SavedExprMode : std::uint8_t
{
    Off,
    Reproducible,
    Fast,
};

struct ExprGraph
{
    std::vector<ExprGraphNode> nodes;
    // 层内的反向缓存可能持有任意节点。只允许所有成员都写回的融合。
    SavedExprMode saved_mode = SavedExprMode::Off;
    [[nodiscard]] bool saves_outputs() const noexcept { return saved_mode != SavedExprMode::Off; }
    // 占位 Tensor 的 virtual_tag → 节点下标（录制时建立，供依赖识别）
    std::unordered_map<std::uint64_t, int> node_by_tag;
    // 节点下标 → 占位输出 Tensor（end_expr 时写入真实结果）
    std::unordered_map<int, Tensor> node_outputs;
    // 节点下标 → 本图分配的唯一占位标记（调用方 stamp 到占位 Tensor；
    // 与 node_by_tag 同源，杜绝跨图撞车——见 next_virtual_tag）
    std::vector<std::uint64_t> tag_of_node;
    // 录制发起引擎（强引用）：录制段内的表达式必须经**同一**引擎求值——
    // 占位 buffer 是该引擎的存储，混引擎消费会静默读到未写入数据。
    // 强引用保证录制图存活期间引擎不会析构。
    std::shared_ptr<ComputeEngine> owner;

    // 录制：把一个表达式加入图，返回节点下标。
    // inputs 中带 virtual_tag 的占位 Tensor 会被识别为前序节点输出（依赖边）。
    [[nodiscard]] int add_node(const ExprSpec& raw_spec, std::span<const Tensor> inputs,
                               std::size_t rows, std::size_t cols, bool vector_out,
                               Precision prec = Precision::F32, std::uintptr_t dst_id = 0)
    {
        const ExprSpec spec = canonicalize_expr_spec(raw_spec);
        const int idx = static_cast<int>(nodes.size());
        ExprGraphNode nd;
        nd.spec = spec;
        nd.spec_hash = expr_spec_struct_hash(spec);   // P11：录制期一次，命中路径不再造 key 串
        nd.rows = rows;
        nd.cols = cols;
        nd.vector_out = vector_out;
        nd.prec = prec;
        nd.dst_id = dst_id;   // RV-03：目标传递节点的写目标（0 = 新占位存储）
        nd.dep_of_input.reserve(spec.views.size());
        nd.input_tensors.reserve(spec.views.size());
        for (std::size_t k = 0; k < spec.views.size(); ++k)
        {
            const std::uint64_t tag = (k < inputs.size()) ? inputs[k].virtual_tag() : 0;
            const auto it = (tag != 0) ? node_by_tag.find(tag) : node_by_tag.end();
            if (it != node_by_tag.end())
            {
                nd.dep_of_input.push_back(it->second);
                nd.input_tensors.emplace_back();  // 占位（依赖节点输出）
            }
            else
            {
                nd.dep_of_input.push_back(-1);
                nd.input_tensors.push_back((k < inputs.size()) ? inputs[k] : Tensor{});
            }
        }
        nodes.push_back(std::move(nd));
        // 登记输出标记（全局唯一发号；0 保留给"非节点输出"）
        const std::uint64_t tag = next_virtual_tag();
        node_by_tag[tag] = idx;
        tag_of_node.push_back(tag);
        return idx;
    }
};

// ── 融合 kernel（融合分析输出） ──────────────────────────────────────────
// 一个 kernel = 一个（可能为多个节点拼接的）复合 ExprSpec + 外部输入来源。
struct FusedKernelInput
{
    int node = -1;   // >= 0：该输入是图节点 node 的输出（作为外部 buffer 绑定）
    Tensor external;    // node < 0：Layer 外部输入（运行时张量）
    // P2-12（图级缓存跨 step 复用）：node < 0 时记录该外部输入的来源，
    // 以便从缓存计划反查当前图对应节点的输入槽（input_tensors[ext_slot]）。
    int ext_node = -1;  // 来源原图节点 index
    int ext_slot = -1;  // 来源节点输入槽 index
};

struct FusedKernel
{
    ExprSpec spec;             // 复合 spec（拼接形态；comp kernel 未必 canonical）
    // P4：canonical 形态与结构 key 由计划缓存**算一次**（plan_from_kernel），
    // 派发期直接复用——不再每 kernel 每 step 重复 canonicalize + expr_spec_key。
    // rparams 是运行时值，实例化时按当前图重填（见 instantiate_plan_into）。
    ExprSpec canon;
    std::string spec_key;
    std::vector<FusedKernelInput> inputs;  // 与 spec.views 一一对应
    std::size_t rows = 0;
    std::size_t cols = 0;
    bool vector_out = false;
    Precision prec = Precision::F32;   // 成员共同精度（恢复时新增）
    int tail = -1;        // 末尾节点（输出节点）在图中下标
    std::vector<int> members;     // kernel 包含的节点（顺序 = 融合顺序）
    // #M1：fused `spec.views[i]` 的来源 = (图节点 view_src_node[i],
    // 该节点 spec.views 的 view_src_slot[i] 槽)。`views[].param/param2` 是
    // **运行期形状数据**（不进结构 key），计划缓存命中时必须按当前图重取，
    // 否则沿用首次建计划的值（静默错值）。与 spec.views 同长、同序。
    std::vector<int> view_src_node;
    std::vector<std::uint8_t> view_src_slot;
};

// ── 全局录制状态（线程局部，D3 修复） ──────────────────────────────────
// begin_expr/end_expr（GPU 引擎执行）开启/关闭录制图；引擎 eval*_impl 顶部的
// 录制拦截经 recording_graph()/is_recording() 判断"当前是否在录制"并把表达式
// 加入录制图。
//
// ⚠ 跨 DSO 约束（方案 A）：本 thread_local 副本按**模块**（EXE/DLL/.so）分裂
// ——Windows PE 下消费方 TU 与 nn-gpu.dll 各持一份、永不共享。因此该状态的
// **读与写必须全部发生在引擎 TU**（begin_expr/end_expr + 两引擎 eval*_impl
// 顶部的录制拦截）；消费方侧的 ComputeEngine NVI 不得触碰本组函数（否则
// Windows 下录制空转，回归锁 = src/fused_gpu_test.cpp P10-④）。Linux ELF
// 弱 TLS 可归并共享，但属于实现巧合、不得依赖。
//
// D3 修复：录制图由 thread_local unique_ptr 持有（堆分配），而非引擎成员
// （std::optional<ExprGraph> recording_）。原设计中 recording_ 是引擎成员
// （跨线程共享），而 thread_local 指针指向它——两个线程同时 begin_expr 会
// 让各自的 thread_local 指针指向同一个引擎成员，且 node_outputs_ 也是共享
// 成员 → 数据竞争。改为每线程独立堆分配后，各线程的录制图完全隔离。
namespace fused
{

[[nodiscard]] inline std::unique_ptr<ExprGraph>& recording_graph_owner()
{
    static thread_local std::unique_ptr<ExprGraph> g;
    return g;
}
[[nodiscard]] inline ExprGraph* recording_graph() noexcept
{ return recording_graph_owner().get(); }
[[nodiscard]] inline bool is_recording() noexcept
{ return recording_graph_owner() != nullptr; }

} // namespace fused

// ── 切口（D04）：一条依赖边 producer → consumer ─────────────────────────
// 语义 = "consumer 从这里起不再与 producer 同 dispatch"。producer 恒是更早的节点
// （依赖边只能指向已录制节点）。字段具名而不是裸 pair：`already_separate` 与
// `DispatchCandidate::cut` 会把它交回调用方，方向得自描述。
struct DispatchCut
{
    int producer = -1;
    int consumer = -1;
    friend bool operator==(const DispatchCut&, const DispatchCut&) = default;
    // 排序键 = (producer, consumer)：std::sort/unique 只要求严格弱序。
    friend bool operator<(const DispatchCut& a, const DispatchCut& b)
    { return a.producer != b.producer ? a.producer < b.producer : a.consumer < b.consumer; }
};

// ── 顺序隐患（RV-03）：同目标存储的写序必须**显式**保序 ────────────────────
// IR-C 的融合与执行期重排只认显式依赖边（virtual_tag）。有一类顺序关系在纯
// 数据流图里**看不见**，一旦被分组/重排打破就会静默改变语义：
//   · WAW：两次目标传递（compute_into）写同一张量 —— AdamW 的
//     `p = (1−lr·wd)·p` 与随后的 `p += delta` 就是同目标两次写（原注释自陈
//     "无数据依赖边，正确性靠执行序 = 节点序"）；
//   · WAR：先读该张量的表达式排在写该张量的表达式之前 —— 稀疏 CE 的
//     lse / loss_sum 先读 logits，grad 再原地覆写 logits。
// 本函数把它们抽成显式边 (i, j) = "i 必须先于 j 执行"，供融合侧拒绝把隐患
// 两端合进同一 kernel，并由 validate_dst_order 在执行期兜底校验。
[[nodiscard]] inline std::vector<std::pair<int, int>> dst_order_constraints(const ExprGraph& g)
{
    std::vector<std::pair<int, int>> out;
    std::unordered_map<std::uintptr_t, int> last_writer;            // 存储 → 最近写者
    std::unordered_map<std::uintptr_t, std::vector<int>> readers;   // 存储 → 上次写之后的读者
    for (int i = 0; i < static_cast<int>(g.nodes.size()); ++i)
    {
        const ExprGraphNode& n = g.nodes[static_cast<std::size_t>(i)];
        // ① 读：该张量此前被本图写过 → 写后读必须保序（跨节点的同存储读写，
        //    若只由外部输入承载，数据流图上看不见这条边）
        for (const Tensor& t : n.input_tensors)
        {
            if (!t.valid()) continue;          // 依赖输入槽是空占位
            const std::uintptr_t id = t.storage_id();
            if (id == 0) continue;             // 无存储（不该发生）
            const auto w = last_writer.find(id);
            if (w != last_writer.end() && w->second < i) out.emplace_back(w->second, i);
            readers[id].push_back(i);
        }
        // ② 写：与上一次写（WAW）、以及上次写之后的所有读者（WAR）建边
        const std::uintptr_t d = n.dst_id;
        if (d == 0) continue;                  // 新占位存储，无写序隐患
        const auto w = last_writer.find(d);
        if (w != last_writer.end() && w->second < i) out.emplace_back(w->second, i);
        const auto r = readers.find(d);
        if (r != readers.end())
        {
            for (const int rd : r->second)
                if (rd < i) out.emplace_back(rd, i);
            r->second.clear();                 // 读者已全部被本次写"消费"
        }
        last_writer[d] = i;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// RV-03 兜底校验：给定**执行序**下的 kernel 列表，检查每条顺序隐患边都保序。
// 违反 = 静默错值的隐患已经成真 → fail-fast（绝不静默算错）。
[[nodiscard]] inline exstl::Result<void> validate_dst_order(const ExprGraph& g,
                                                     std::span<const FusedKernel> ordered_kernels)
{
    const std::vector<std::pair<int, int>> edges = dst_order_constraints(g);
    if (edges.empty()) return {};
    std::vector<int> kernel_pos(g.nodes.size(), -1);
    std::vector<int> member_pos(g.nodes.size(), -1);
    for (std::size_t k = 0; k < ordered_kernels.size(); ++k)
        for (std::size_t m = 0; m < ordered_kernels[k].members.size(); ++m)
        {
            const int node = ordered_kernels[k].members[m];
            if (node < 0 || static_cast<std::size_t>(node) >= g.nodes.size()) continue;
            kernel_pos[static_cast<std::size_t>(node)] = static_cast<int>(k);
            member_pos[static_cast<std::size_t>(node)] = static_cast<int>(m);
        }
    for (const auto& [i, j] : edges)
    {
        const int pi = kernel_pos[static_cast<std::size_t>(i)];
        const int pj = kernel_pos[static_cast<std::size_t>(j)];
        if (pi < 0 || pj < 0) continue;        // 未被任何 kernel 覆盖（不该发生）
        if (pi < pj) continue;                 // i 的 kernel 先执行 → 保序
        // 同一 kernel 内：成员序必须保持 i 在 j 之前
        if (pi == pj &&
            member_pos[static_cast<std::size_t>(i)] < member_pos[static_cast<std::size_t>(j)])
            continue;
        EX_FAIL("IR-C 顺序隐患被破坏（同目标写序/WAR 要求节点 i 先于 j 执行）：i=" +
                std::to_string(i) + " j=" + std::to_string(j) + "（分组或重排拆掉了显式顺序边）");
    }
    return {};
}

// ── 派发动作表的合法性判据（D04：先证明合法，再谈代价）──────────────────
// 一个动作 = 一次派发（`FusedKernel.members` 是它的节点集，按录制序）。本函数是
// **纯判据**：只吃 (图, 动作表)，不看形状、名字、任务身份，也不排队——它回答
// "这张划分在依赖与资源上是否可执行"，不回答"这样切快不快"（那是代价模型的
// 事，且必须在本函数说 legal 之后才轮到）。四条硬条件，任一不满足即非法，
// 返回**第一处**失败条件（含动作/节点下标）：
//   ① 覆盖：每个节点恰好属于一个动作（不重不漏）；
//   ② 动作内次序：members 必须是节点序递增（kernel 内的执行序就是成员序，倒置
//      等于把"先读后写"变成"先写后读"，而同一 dispatch 内没有任何墙挡着）；
//   ③ 数据依赖：节点必须排在他的每个依赖之后（同动作看成员序，跨动作看动作序）；
//   ④ 顺序隐患（`dst_order_constraints`）：两端**不得**同动作，且动作序必须保序——
//      这条与 validate_dst_order 同源，但这里是事前判据、那边是运行时兜底；
//   ⑤ 预算：每个动作自己的输入槽 / 常量槽 / 指令数在 `EXPR_MAX_*` 内。单节点
//      超限不是切分能修的问题，因此也报非法，不静默放行。
struct DispatchLegality
{
    bool legal = true;
    std::string reason;  // legal == false 时的第一处失败条件
};

[[nodiscard]] inline DispatchLegality dispatch_actions_legal(const ExprGraph& g,
                                                            std::span<const FusedKernel> actions)
{
    const std::size_t n = g.nodes.size();
    // ① 覆盖 + ② 动作内次序：同时建 节点 → (动作, 成员位) 的反查表。
    std::vector<std::int64_t> action_of(n, -1);
    std::vector<std::int64_t> member_of(n, -1);
    for (std::size_t k = 0; k < actions.size(); ++k)
    {
        const FusedKernel& a = actions[k];
        if (a.members.empty())
            return DispatchLegality{false, "动作 " + std::to_string(k) + " 没有成员"};
        for (std::size_t m = 0; m < a.members.size(); ++m)
        {
            const int node = a.members[m];
            if (node < 0 || static_cast<std::size_t>(node) >= n)
                return DispatchLegality{false,
                                        "动作 " + std::to_string(k) + " 的节点下标越界：" +
                                            std::to_string(node)};
            const auto ni = static_cast<std::size_t>(node);
            if (action_of[ni] >= 0)
                return DispatchLegality{false,
                                        "节点 " + std::to_string(node) + " 同时属于动作 " +
                                            std::to_string(action_of[ni]) + " 与 " +
                                            std::to_string(k)};
            if (m > 0 && a.members[m - 1] >= node)
                return DispatchLegality{false,
                                        "动作 " + std::to_string(k) + " 的成员序非递增（" +
                                            std::to_string(a.members[m - 1]) + " → " +
                                            std::to_string(node) + "），动作内执行序会倒置"};
            action_of[ni] = static_cast<std::int64_t>(k);
            member_of[ni] = static_cast<std::int64_t>(m);
        }
        // ⑤ 预算：一个动作自己的资源面（与融合器的拼接前提同一组上限）。
        if (a.spec.views.size() > EXPR_MAX_INPUTS)
            return DispatchLegality{false, "动作 " + std::to_string(k) + " 输入槽超预算"};
        if (a.spec.consts.size() > EXPR_MAX_CONSTS)
            return DispatchLegality{false, "动作 " + std::to_string(k) + " 常量槽超预算"};
        if (a.spec.instrs.size() > EXPR_MAX_INSTRS)
            return DispatchLegality{false, "动作 " + std::to_string(k) + " 指令数超预算"};
    }
    for (std::size_t i = 0; i < n; ++i)
        if (action_of[i] < 0)
            return DispatchLegality{false, "节点 " + std::to_string(i) + " 没有被任何动作覆盖"};

    // ③ 数据依赖：依赖必须严格排在消费者之前。
    for (std::size_t j = 0; j < n; ++j)
        for (const int dep : g.nodes[j].dep_of_input)
        {
            if (dep < 0) continue;  // 空占位输入槽
            const auto di = static_cast<std::size_t>(dep);
            if (di >= n)
                return DispatchLegality{false, "节点 " + std::to_string(j) + " 的依赖越界"};
            const std::int64_t ka = action_of[di], kb = action_of[j];
            if (ka < kb) continue;  // 依赖在更早的动作 → 保序
            if (ka == kb && member_of[di] < member_of[j]) continue;
            return DispatchLegality{false,
                                    "节点 " + std::to_string(dep) + " 未排在消费者 " +
                                        std::to_string(j) + " 之前"};
        }

    // ④ 顺序隐患：两端不得同动作，且动作序保序（与 validate_dst_order 判据同源）。
    for (const auto& [i, j] : dst_order_constraints(g))
    {
        const auto ia = static_cast<std::size_t>(i), ja = static_cast<std::size_t>(j);
        const std::int64_t ka = action_of[ia], kb = action_of[ja];
        if (ka == kb)
            return DispatchLegality{false,
                                    "顺序隐患两端同动作：节点 " + std::to_string(i) + " 与 " +
                                        std::to_string(j) + "（同一 dispatch 内的写序无墙可依）"};
        if (ka > kb)
            return DispatchLegality{false,
                                    "顺序隐患动作序被倒置：节点 " + std::to_string(i) +
                                        " 的动作 " + std::to_string(ka) + " 晚于 " +
                                        std::to_string(j) + " 的动作 " + std::to_string(kb)};
    }
    return DispatchLegality{};
}

// ── 融合分析（IR-C 核心，纯函数） ───────────────────────────────────────
// 贪心按节点序：维护"当前打开的 kernel"（其末尾节点为 tail）。节点 i 若
// 满足"并入"条件则并入，否则新开 kernel。
// `forced_cuts`（D04 切点枚举）：强制这两节点**不得**同 kernel。它与顺序隐患对
// 融合决策的作用相同（都要求分开），差别只在切口不要求动作间保序——切口是依赖
// 边，保序已由依赖本身给出。切口在**所有**拼入路径上都被检查（不只针对它自己那条
// 边）：把 (a, c) 设成切口后，c 也不能并入任何含 a 的 kernel —— 它进而阻断分量并集，
// 所以一条**非依赖边**的切口同样会改变划分。只有越界下标与自指对不命中任何检查
// （按无效处理，不影响结果）。默认空 = 既有融合决策逐字不变。
[[nodiscard]] inline std::vector<FusedKernel> fuse_expr_graph(
    const ExprGraph& g, std::span<const DispatchCut> forced_cuts = {})
{
    std::vector<FusedKernel> kernels;
    if (g.nodes.empty()) return kernels;

    // 消费者表：节点 j 被哪些节点消费（dep_of_input 引用 j）
    std::vector<std::vector<int>> consumers(g.nodes.size());
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
        for (const int dep : g.nodes[i].dep_of_input)
            if (dep >= 0) consumers[static_cast<std::size_t>(dep)].push_back(static_cast<int>(i));

    // RV-03：顺序隐患边（同目标写序 / WAR）——有隐患关系的两个节点**不得**合进
    // 同一 kernel：同一 dispatch 内的多次写，其先后不再由 kernel 执行序决定。
    // D04 的强制切口并进同一张表：两者对融合的含义相同（必须分开）。
    std::vector<std::pair<int, int>> must_separate = dst_order_constraints(g);
    for (const DispatchCut& cut : forced_cuts)
        must_separate.emplace_back(cut.producer, cut.consumer);
    std::sort(must_separate.begin(), must_separate.end());
    must_separate.erase(std::unique(must_separate.begin(), must_separate.end()),
                        must_separate.end());
    const auto must_separate_pair = [&must_separate](int a, int b) -> bool
    {
        if (a == b) return false;
        if (a > b) std::swap(a, b);
        return std::binary_search(must_separate.begin(), must_separate.end(),
                                  std::make_pair(a, b));
    };

    // ── 尝试把节点 bi 并入当前 kernel（cur） ───────────────────────────
    const auto try_append = [&](FusedKernel& cur, int bi) -> bool
    {
        if (g.saves_outputs()) return false; // 单输出链会消除中间结果
        const ExprGraphNode& B = g.nodes[static_cast<std::size_t>(bi)];
        const int tail = cur.tail;
        const ExprSpec& A = cur.spec;   // 当前复合 spec（含 tail 及之前节点）
        const ExprSpec& Bs = B.spec;

        // 0) RV-03：与已并入成员有顺序隐患（或 D04 强制切口）→ 不合组（保序优先于省 dispatch）
        for (const int m : cur.members)
            if (must_separate_pair(m, bi)) return false;

        // 0a) 图外持有保护（pitfalls §2.6 / 模式 I）：当前 tail 若是目标传递
        //   节点（dst_id != 0，输出存储 = 图外持久句柄持有的既有张量，如优化器
        //   m_/v_），拼接后 tail 成为融合中间量、该存储不再被写入 → 图外持有者
        //   读未初始化内存（全 f16 训练 NaN 根因）。compute_into 是"要求落盘"
        //   的显式声明，融合器必须尊重：拒绝拼接，该节点保持独立 kernel。
        //   降级可观测：NN_IRC_TRACE=1 时打印（与 [ir-c][degrade] 同哲学）。
        if (g.nodes[static_cast<std::size_t>(tail)].dst_id != 0)
        {
            // NN_IRC_TRACE 按 C3 裁决为**非探针门行为开关**（AGENTS §7）：
            // 走 env_flag_raw，默认构建下 `NN_IRC_TRACE=1` 同样生效。
            if (::exstl::env::flag("NN_IRC_TRACE"))
                std::fprintf(stderr,
                             "[ir-c][fuse-decline] into 节点输出（node %d, key %s）"
                             "拒绝拼接为非尾 → 独立 kernel 落盘\n",
                             tail,
                             expr_spec_key(g.nodes[static_cast<std::size_t>(tail)].spec).c_str());
            return false;
        }

        // 1) 前置：形状相同、精度相同；B 不得是归约向量输出
        if (B.vector_out) return false;
        if (cur.prec != B.prec) return false;   // 恢复时新增：混精度不拼
        // 1a) matmul 段（S5）：matmul 是"前置段"（唯一、位于链首）——
        //   - B 含 matmul → 不能拼入当前 kernel（matmul 必须位于链首）→ 新 kernel
        //   - A 含 matmul → 允许拼接 B：fused 保留 A.matmul，B 的指令拼在
        //     A 的尾链之后（A 纯 matmul 时 B 对 A 输出的引用替换为 Matmul 操作数）
        if (Bs.matmul) return false;
        // P10-③：fold 头**可**拼逐元素尾链（顶层 instrs = finalize 之后在输出
        //   网格上执行的收尾，validate_expr_spec / GLSL 生成器 / CPU eval_fold
        //   三方已同域扩展）——fold 消费链由此并入同一 kernel；但 B 自身是
        //   fold 头时仍拒绝：fold 必须位于链首（其 finalize 即自带尾链，
        //   fold 规格不能拼在别的链之后）。域不合法的尾链由下方 validate
        //   兜底（失败即放弃拼接，独立派发，非错误）。
        if (Bs.fold) return false;
        // P10-②：归约头 + 广播应用（LayerNorm/CE 形态）。
        //   - 首次拼接：A 是 vector_out 归约 kernel（输出 (rows,1)/(1,cols)），
        //     B 是其唯一消费者的逐元素广播应用 → fused 保留 A 的归约指令，
        //     **vector_out 翻转为广播网格**（reduce shader 的 vector_out=0 路径，
        //     归约结果留在 s_red，尾链按元素执行）。
        //   - 已融合的归约 kernel（vector_out=false 且 reduce_axis 已存在）可继续
        //     拼逐元素尾链（尾链读上一个寄存器）。
        //   - 轴混合 / B 再引入归约 → 拒绝（归约轴必须单一）。
        const int a_axis = expr_spec_reduce_axis(A);
        const int b_axis = expr_spec_reduce_axis(Bs);
        if (a_axis == -2 || b_axis != -1) return false;
        const bool reduce_head = cur.vector_out;   // A 尚未融合，仍输出归约向量
        if (reduce_head && (a_axis < 0 || A.instrs.empty())) return false;
        // 声明网格必须逐维相同。标量折叠的 (L,1)/(1,L) 是同一段字节，但**方向
        //   不同 = 声明网格不同**：跨方向拼接（(1,L) fold 头配 (L,1) 尾链）在此
        //   被拒 → 降为两个 kernel 各自派发，数值仍正确（只是少一次融合）。
        if (cur.rows != B.rows || cur.cols != B.cols) return false;

        // 2) tail 无其他消费者；B 引用 tail 的视图必须可寄存器替换：
        //    常规链 = Linear；归约头首次拼接 = 与归约轴匹配的广播视图
        //    （RowReduce → RowBroadcast / ColReduce → ColBroadcast）。
        if (consumers[static_cast<std::size_t>(tail)].size() != 1 ||
            consumers[static_cast<std::size_t>(tail)][0] != bi)
            return false;
        const ExprViewKind expected_tail_view =
            reduce_head ? (a_axis == 0 ? ExprViewKind::RowBroadcast : ExprViewKind::ColBroadcast)
                        : ExprViewKind::Linear;
        std::vector<int> tail_slots;   // B 中引用 tail 的输入槽
        std::vector<int> other_slots;  // B 中其他输入槽
        for (std::size_t k = 0; k < Bs.views.size(); ++k)
        {
            if (B.dep_of_input[k] == tail)
            {
                if (static_cast<ExprViewKind>(Bs.views[k].kind) != expected_tail_view)
                    return false;  // 仅支持直接替换（Linear / 匹配轴的广播）
                tail_slots.push_back(static_cast<int>(k));
            }
            else
            {
                other_slots.push_back(static_cast<int>(k));
            }
        }
        if (tail_slots.empty()) return false;

        // 3) 拼接（确定性：tail 的 views/consts/instrs 在前，B 的在后）
        // A 纯 matmul（空链，S5）时无输出寄存器：B 对 A 输出的引用替换为
        // Matmul 操作数（读取前置 matmul 段输出），否则替换为 A 的输出寄存器。
        const bool a_pure_matmul = A.matmul && A.instrs.empty();
        // fold 头（顶层 instrs 空）：输出寄存器 = finalize 末指令 dst（fold
        //   向量域输出；P10-③ 消费链经此读 fold 输出）。已带尾链的 fold
        //   （二次拼接）走 A.instrs.back().dst 通用分支。录制期 spec 未经
        //   validate（NVI 先入图），畸形空 finalize 防御性放弃拼接。
        if (A.instrs.empty() && !a_pure_matmul && (!A.fold || A.fold->finalize.empty()))
            return false;
        const std::size_t out_reg_A =
            a_pure_matmul
                ? 0
                : (A.instrs.empty()
                       ? static_cast<std::size_t>(A.fold->finalize.back().dst)
                       : static_cast<std::size_t>(A.instrs.back().dst));
        // 归约头：A 的输出向量值住在 s_red（Reduce 操作数），不是普通寄存器；
        // 若 A 末指令是逐元素收尾（非归约），则输出值就是该寄存器。
        const bool tail_from_reduce =
            reduce_head && expr_op_is_reduce(static_cast<ExprOp>(A.instrs.back().op));

        // 3a) 寄存器偏移溢出防护：B 的指令 dst 经 +A.num_regs 重映射后必须 < 256
        // （ExprInstr.dst 为 uint8_t）。超限则放弃融合（保守，正确性优先）。
        // ⚠ 寄存器偏移必须用 A.num_regs（A 占用的寄存器数），而非 A 的指令数。
        // canonical 后指令数与寄存器数可能不同（liveness 复用），用指令数会产生
        // 寄存器空洞（A 的寄存器 0..num_regs-1 之后空出 instrs.size()-num_regs 个号），
        // 浪费寄存器并可能使本可融合的表达式超出 EXPR_MAX_REGS 而被放弃。
        for (const auto& ins : Bs.instrs)
            if (static_cast<std::size_t>(ins.dst) + A.num_regs >= 256) return false;

        std::vector<ExprView> views = A.views;
        // #M1：views 来源簿记随拼接同步（与 views 一一对应）
        std::vector<int> vsrc_node = cur.view_src_node;
        std::vector<std::uint8_t> vsrc_slot = cur.view_src_slot;
        std::vector<int> b_view_map(Bs.views.size(), -1);
        for (const int k : other_slots)
        {
            b_view_map[static_cast<std::size_t>(k)] = static_cast<int>(views.size());
            views.push_back(Bs.views[static_cast<std::size_t>(k)]);
            vsrc_node.push_back(bi);
            vsrc_slot.push_back(static_cast<std::uint8_t>(k));
        }

        std::vector<Scalar> consts = A.consts;
        const std::size_t b_const_base = A.consts.size();
        // 关键：B 的常量池必须追加在 A 之后（B 的 Const 引用经偏移指向这里）
        consts.insert(consts.end(), Bs.consts.begin(), Bs.consts.end());
        // ⚠ RParam 槽同理偏移拼接（漏掉 = 运行期 rp 槽错位/为 0，静默错值）
        std::vector<Scalar> rparams = A.rparams;
        const std::size_t b_rp_base = rparams.size();
        rparams.insert(rparams.end(), Bs.rparams.begin(), Bs.rparams.end());

        // 寄存器偏移基准：A 占用的寄存器数（canonical 后 A 的寄存器号为
        // 0..A.num_regs-1）。B 的寄存器整体平移 A.num_regs，避免与 A 冲突。
        // （用 A.num_regs 而非 A.instrs.size()：canonical 后指令数 ≥ 寄存器数，
        //  用指令数会留下寄存器空洞；虽然后续 canonicalize 会重新紧凑编号，
        //  但用寄存器数更精确，且溢出检查更宽松，允许更多融合。）
        const std::size_t reg_base = A.num_regs;

        std::vector<ExprInstr> instrs = A.instrs;
        for (const auto& ins : Bs.instrs)
        {
            ExprInstr ni = ins;
            ni.dst = static_cast<std::uint8_t>(ni.dst + reg_base);
            const auto remap_op = [&](ExprOperand o) -> ExprOperand
            {
                if (o.kind == static_cast<std::uint8_t>(ExprOperandKind::Input))
                {
                    const std::size_t k = o.idx;
                    const auto it =
                        std::find(tail_slots.begin(), tail_slots.end(), static_cast<int>(k));
                    if (it != tail_slots.end())
                    {
                        if (a_pure_matmul) return expr::matmul_op();  // 引用前置 matmul 段输出
                        // 归约头：读归约结果（s_red），而非普通寄存器
                        if (tail_from_reduce)
                            return expr::reduce(static_cast<std::uint8_t>(out_reg_A));
                        return expr::reg(static_cast<std::uint8_t>(out_reg_A));
                    }
                    return expr::input(static_cast<std::uint8_t>(b_view_map[k]));
                }
                if (o.kind == static_cast<std::uint8_t>(ExprOperandKind::Const))
                    return expr::cst(static_cast<std::uint8_t>(o.idx + b_const_base));
                if (o.kind == static_cast<std::uint8_t>(ExprOperandKind::RParam))
                    return {o.kind, static_cast<std::uint8_t>(o.idx + b_rp_base)};
                if (o.kind == static_cast<std::uint8_t>(ExprOperandKind::Reg) ||
                    o.kind == static_cast<std::uint8_t>(ExprOperandKind::Fanout) ||
                    o.kind == static_cast<std::uint8_t>(ExprOperandKind::Reduce))
                    return {o.kind, static_cast<std::uint8_t>(o.idx + reg_base)};
                return o;
            };
            const std::size_t nops = expr_instr_num_operands(static_cast<ExprOp>(ins.op));
            ni.a = remap_op(ins.a);
            if (nops >= 2) ni.b = remap_op(ins.b);
            if (nops >= 3) ni.c = remap_op(ins.c);
            instrs.push_back(ni);
        }

        ExprSpec fused;
        fused.views = std::move(views);
        fused.consts = std::move(consts);
        fused.rparams = std::move(rparams);
        fused.instrs = std::move(instrs);
        fused.num_regs = static_cast<std::uint32_t>(reg_base + Bs.num_regs);
        fused.matmul = A.matmul;   // 保留前置 matmul 段（S5：matmul 参与图融合）
        fused.fold = A.fold;       // P10-③：fold 头保留 fold 段（顶层 instrs = 尾链；
                                   // canonicalize 对 fold 恒等返回，不丢段）
        fused = canonicalize_expr_spec(fused);
        if (auto v = validate_expr_spec(fused, fused.views.size()); !v)
            return false;  // 超限/非法 → 放弃融合（保守）

        // 4) 提交：更新 cur
        std::vector<FusedKernelInput> new_inputs = cur.inputs;
        for (const int k : other_slots)
        {
            const std::size_t kk = static_cast<std::size_t>(k);
            if (B.dep_of_input[kk] < 0)
                new_inputs.push_back(FusedKernelInput{/*node=*/-1, /*external=*/B.input_tensors[kk],
                                                      /*ext_node=*/bi,
                                                      /*ext_slot=*/static_cast<int>(kk)});
            else
                new_inputs.push_back(
                    FusedKernelInput{/*node=*/B.dep_of_input[kk], /*external=*/Tensor{}});
        }
        cur.spec = std::move(fused);
        cur.view_src_node = std::move(vsrc_node);
        cur.view_src_slot = std::move(vsrc_slot);
        cur.inputs = std::move(new_inputs);
        cur.rows = B.rows;
        cur.cols = B.cols;
        cur.prec = B.prec;
        cur.tail = bi;
        // P10-②：归约头拼上广播应用后，输出网格从归约向量翻转为广播全网格
        // （reduce shader 的 vector_out=0 路径；结果写回 B 的目标张量）。
        if (reduce_head) cur.vector_out = false;
        cur.members.push_back(bi);
        return true;
    };

    // ── P2 分量标记（写穿物化）──────────────────────────────────────────
    // 纯逐元素 F32/F16 同形状同精度节点经**依赖边**连通成组（含多消费者/菱形）：
    // 组内全部成员物化（多输出 kernel，spec.extras = 除尾成员外的输出寄存器）
    // → 中间量逃逸/多消费者不再是融合边界。执行侧：分量 kernel 恒由生成器发
    // **V0（全 f32）**——F32 直发；F16/混合存储由 eval_expr_multi_into 的
    // 边界 cast（NVI 与 GPU 图执行直达点两处）在 f32 空间算一次再落回原存储，
    // 与单输出 f16 图执行同一口径（C4 裁决）。非存储精度（T1_58/BF16/F64）
    // 建不了张量，恒排除；fold / 归约 / 归约输出走 P1 链语义（单输出，中间量
    // 契约不变）。
    // P10-①：**多消费者**且带尾链的 matmul 头也进分量——其输出是普通寄存器
    // （instrs.back().dst），经 extras 写穿物化：组内消费者 Linear 直替读寄存器、
    // 组外消费者读物化占位，多消费者不再是 matmul 头的融合边界。
    // 单消费者 matmul 头保持 P1 链语义（既有融合决策逐字不变——S5 形态不受
    // 影响）；纯 matmul（instrs 空）无输出寄存器可写穿（"matmul 输出可寄存器
    // 化"未做），恒走 P1。
    const auto p2_eligible = [&](std::size_t i) -> bool
    {
        const auto& N = g.nodes[i];
        // 精度门（P10-④）：存储精度 F32/F16——分量执行 = 生成器 V0 + 引擎内
        // 边界 cast（见上方 P2 标记说明）；T1_58 等非存储精度无张量可言，恒拒。
        const bool prec_ok =
            N.prec == Precision::F32 || N.prec == Precision::F16;
        if (N.vector_out || !prec_ok || N.spec.instrs.empty() ||
            N.spec.fold || expr_spec_reduce_axis(N.spec) != -1)
            return false;
        // 保存输出时，即便仅有一个图内消费者，反向缓存也可能读取投影。
        // 允许带尾链的矩阵乘作为写穿分量头，仍受 comp_append 的资源检查。
        if (N.spec.matmul) return g.saves_outputs() || consumers[i].size() >= 2;
        return true;
    };
    std::vector<int> uf_parent(g.nodes.size());
    for (std::size_t i = 0; i < uf_parent.size(); ++i)
        uf_parent[i] = static_cast<int>(i);
    const auto uf_find = [&](int x) -> int
    {
        while (uf_parent[static_cast<std::size_t>(x)] != x)
        {
            uf_parent[static_cast<std::size_t>(x)] =
                uf_parent[static_cast<std::size_t>(uf_parent[static_cast<std::size_t>(x)])];
            x = uf_parent[static_cast<std::size_t>(x)];
        }
        return x;
    };
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
    {
        if (!p2_eligible(i)) continue;
        for (const int d : g.nodes[i].dep_of_input)
        {
            if (d < 0 || !p2_eligible(static_cast<std::size_t>(d))) continue;
            const auto& A = g.nodes[static_cast<std::size_t>(d)];
            const auto& B = g.nodes[i];
            if (A.rows != B.rows || A.cols != B.cols || A.prec != B.prec) continue;
            const int ra = uf_find(d);
            const int rb = uf_find(static_cast<int>(i));
            if (ra != rb)
            {
                // RV-03 / D04：必须先查"不得同 kernel"（顺序隐患 ∪ 强制切口）——
                // 命中的两端不得进入同一分量。这里也是切点枚举能切到分量内部的唯一
                // 机制（并集被阻断 ⇒ 分量被切开）。
                if (must_separate_pair(d, static_cast<int>(i))) continue;
                uf_parent[static_cast<std::size_t>(std::max(ra, rb))] =
                    std::min(ra, rb);   // 小根为根：确定性
            }
        }
    }

    // 每 kernel 的构造期簿记（成员序输出寄存器；P1 kernel 不使用）
    std::vector<std::vector<int>> k_members;
    std::vector<std::vector<std::uint8_t>> k_out_reg;
    std::vector<std::uint8_t> k_is_comp;
    std::unordered_map<int, std::size_t> comp_kernel;   // 分量根 → kernels 下标

    // 新 kernel 单成员起步（P1/分量共用的初始化）
    const auto open_kernel = [&](std::size_t i, bool comp) -> std::size_t
    {
        const auto& N = g.nodes[i];
        FusedKernel k;
        k.spec = N.spec;
        k.rows = N.rows;
        k.cols = N.cols;
        k.vector_out = N.vector_out;
        k.prec = N.prec;
        k.tail = static_cast<int>(i);
        k.members.push_back(static_cast<int>(i));
        for (std::size_t kk = 0; kk < N.spec.views.size(); ++kk)
        {
            // #M1：单节点 kernel 的 views 全部来自节点 i 自身
            k.view_src_node.push_back(static_cast<int>(i));
            k.view_src_slot.push_back(static_cast<std::uint8_t>(kk));
            if (kk >= N.dep_of_input.size() || N.dep_of_input[kk] < 0)
                k.inputs.push_back(FusedKernelInput{
                    /*node=*/-1,
                    /*external=*/(kk < N.input_tensors.size()) ? N.input_tensors[kk] : Tensor{},
                    /*ext_node=*/static_cast<int>(i), /*ext_slot=*/static_cast<int>(kk)});
            else
                k.inputs.push_back(
                    FusedKernelInput{/*node=*/N.dep_of_input[kk], /*external=*/Tensor{}});
        }
        kernels.push_back(std::move(k));
        k_members.push_back({static_cast<int>(i)});
        k_out_reg.push_back(N.spec.instrs.empty()
                                ? std::vector<std::uint8_t>{}
                                : std::vector<std::uint8_t>{N.spec.instrs.back().dst});
        k_is_comp.push_back(comp ? 1 : 0);
        return kernels.size() - 1;
    };

    // 分量成员并入（广义拼接）：成员对**任意已并入成员**的 Linear 引用替换成
    // 该成员输出寄存器（拼接编号下），其余槽追加为 kernel 输入。成员输出按
    // 成员序簿记，extras = 除尾成员外全部（写穿物化）。拼接**不做 canonicalize**
    // （寄存器号按拼接编号稳定）——registry 与运行期都按 canonical 键查表
    // （ExprRegistry::add / eval_expr_multi_into 内部 canonicalize，extras 随
    // canonicalize 重映射），键两端同源。先拷贝构造、预算预检、成功才提交。
    const auto comp_append = [&](std::size_t ki, std::size_t bi) -> bool
    {
        const auto& mem0 = k_members[ki];
        const auto& outs0 = k_out_reg[ki];
        const ExprGraphNode& B = g.nodes[bi];
        const ExprSpec& Bs = B.spec;
        if (Bs.instrs.empty() || Bs.matmul || Bs.fold) return false;
        // RV-03：同目标写序 / WAR 隐患的两端不合组（见 must_separate_pair 的说明）
        for (const int m : mem0)
            if (must_separate_pair(m, static_cast<int>(bi))) return false;
        const auto member_idx = [&](int dep) -> int
        {
            for (std::size_t m = 0; m < mem0.size(); ++m)
                if (mem0[m] == dep) return static_cast<int>(m);
            return -1;
        };

        FusedKernel cur = kernels[ki];
        std::vector<int> mem = mem0;
        std::vector<std::uint8_t> outs = outs0;

        std::vector<ExprView> views = cur.spec.views;
        // #M1：views 来源簿记（P2 拼接时 B 的新输入槽全部来自节点 bi）
        std::vector<int> vsrc_node = cur.view_src_node;
        std::vector<std::uint8_t> vsrc_slot = cur.view_src_slot;
        std::vector<FusedKernelInput> inputs = cur.inputs;
        std::vector<int> slot_map(Bs.views.size(), -2);   // -2=成员引用，≥0=新输入槽
        for (std::size_t k = 0; k < Bs.views.size(); ++k)
        {
            const int dep = (k < B.dep_of_input.size()) ? B.dep_of_input[k] : -1;
            const int m = (dep >= 0) ? member_idx(dep) : -1;
            if (m >= 0)
            {
                if (static_cast<ExprViewKind>(Bs.views[k].kind) != ExprViewKind::Linear)
                    return false;   // 仅 Linear 引用可寄存器直替
            }
            else
            {
                slot_map[k] = static_cast<int>(views.size());
                views.push_back(Bs.views[k]);
                vsrc_node.push_back(static_cast<int>(bi));
                vsrc_slot.push_back(static_cast<std::uint8_t>(k));
                if (dep < 0)
                    inputs.push_back(FusedKernelInput{
                        /*node=*/-1,
                        /*external=*/(k < B.input_tensors.size()) ? B.input_tensors[k] : Tensor{},
                        /*ext_node=*/static_cast<int>(bi),
                        /*ext_slot=*/static_cast<int>(k)});
                else inputs.push_back(FusedKernelInput{/*node=*/dep, /*external=*/Tensor{}});
            }
        }

        // 预算预检（保守：按拼接后原始计数；上限 = validate_expr_spec 同源）
        if (cur.spec.instrs.size() + Bs.instrs.size() > EXPR_MAX_INSTRS) return false;
        if (cur.spec.num_regs + Bs.num_regs > 255) return false;
        if (cur.spec.consts.size() + Bs.consts.size() > EXPR_MAX_CONSTS) return false;
        if (cur.spec.rparams.size() + Bs.rparams.size() > EXPR_MAX_CONSTS) return false;
        if (views.size() > EXPR_MAX_INPUTS) return false;

        std::vector<Scalar> consts = cur.spec.consts;
        const std::size_t b_const_base = consts.size();
        consts.insert(consts.end(), Bs.consts.begin(), Bs.consts.end());
        // ⚠ RParam 与 Const 同理：B 的槽必须偏移拼接（漏掉 = 运行期 rp 槽全 0，
        //   融合 kernel 静默用错超参——P2 实测把 GPU 字节锚打偏的真凶）
        std::vector<Scalar> rparams = cur.spec.rparams;
        const std::size_t b_rp_base = rparams.size();
        rparams.insert(rparams.end(), Bs.rparams.begin(), Bs.rparams.end());
        const std::size_t reg_base = cur.spec.num_regs;
        std::vector<ExprInstr> instrs = cur.spec.instrs;
        for (const auto& ins : Bs.instrs)
        {
            ExprInstr ni = ins;
            ni.dst = static_cast<std::uint8_t>(ni.dst + reg_base);
            const auto remap = [&](ExprOperand o) -> ExprOperand
            {
                if (o.kind == static_cast<std::uint8_t>(ExprOperandKind::Input))
                {
                    const std::size_t k = o.idx;
                    if (slot_map[k] == -2)
                    {
                        const int m = member_idx(B.dep_of_input[k]);
                        return expr::reg(outs[static_cast<std::size_t>(m)]);
                    }
                    return expr::input(static_cast<std::uint8_t>(slot_map[k]));
                }
                if (o.kind == static_cast<std::uint8_t>(ExprOperandKind::Const))
                    return expr::cst(static_cast<std::uint8_t>(o.idx + b_const_base));
                if (o.kind == static_cast<std::uint8_t>(ExprOperandKind::RParam))
                    return {o.kind, static_cast<std::uint8_t>(o.idx + b_rp_base)};
                if (o.kind == static_cast<std::uint8_t>(ExprOperandKind::Reg) ||
                    o.kind == static_cast<std::uint8_t>(ExprOperandKind::Fanout) ||
                    o.kind == static_cast<std::uint8_t>(ExprOperandKind::Reduce))
                    return {o.kind, static_cast<std::uint8_t>(o.idx + reg_base)};
                return o;
            };
            const std::size_t nops = expr_instr_num_operands(static_cast<ExprOp>(ins.op));
            ni.a = remap(ins.a);
            if (nops >= 2) ni.b = remap(ins.b);
            if (nops >= 3) ni.c = remap(ins.c);
            instrs.push_back(ni);
        }

        ExprSpec fused;
        fused.views = std::move(views);
        fused.consts = std::move(consts);
        fused.rparams = std::move(rparams);
        fused.instrs = std::move(instrs);
        fused.num_regs = static_cast<std::uint32_t>(reg_base + Bs.num_regs);
        // P10-①：保留头成员的前置 matmul 段（与 try_append 的 S5 拼接同款）——
        // matmul 头进 P2 分量后，尾链 instrs 的 matmul_op 操作数靠该段解析；
        // 漏拷 = validate 拒绝 = 静默分裂回改动前形态。
        fused.matmul = cur.spec.matmul;
        outs.push_back(static_cast<std::uint8_t>(Bs.instrs.back().dst + reg_base));
        fused.extras.assign(outs.begin(), outs.end() - 1);
        if (auto v = validate_expr_spec(fused, fused.views.size()); !v)
            return false;   // 超限/非法 → 放弃并入（保守）

        cur.spec = std::move(fused);
        cur.view_src_node = std::move(vsrc_node);
        cur.view_src_slot = std::move(vsrc_slot);
        cur.inputs = std::move(inputs);
        cur.rows = B.rows;
        cur.cols = B.cols;
        cur.prec = B.prec;
        cur.tail = static_cast<int>(bi);
        cur.members.push_back(static_cast<int>(bi));
        mem.push_back(static_cast<int>(bi));   // 簿记同步（供后续成员的依赖查找）
        kernels[ki] = std::move(cur);
        k_members[ki] = std::move(mem);
        k_out_reg[ki] = std::move(outs);
        return true;
    };

    // ── 主循环（双规则）────────────────────────────────────────────────
    // ① S5 例外：matmul 头链优先按 P1 链语义拼（逐元素尾链附在 matmul 段后，
    //    单输出——matmul 输出无寄存器可写穿）；② P2 分量（写穿全输出，支持
    //    多消费者/菱形合并与超预算分裂，F32/F16 存储精度）；③ 其余
    //    （非存储精度/matmul/fold/归约）按 P1 链语义。分量 kernel 与 P1
    //    kernel 互不混拼。
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
    {
        if (!kernels.empty() && kernels.back().spec.matmul && !k_is_comp.back() &&
            try_append(kernels.back(), static_cast<int>(i)))
        {
            k_members.back().push_back(static_cast<int>(i));
            k_out_reg.back().clear();   // P1 单输出（不写穿）
            continue;
        }

        // ② P10：归约头 + 广播应用（LayerNorm/CE 形态）——归约向量 kernel 的
        //    唯一消费者是逐元素广播应用时拼成单 kernel（vector_out 翻转为广播
        //    网格）。不命中（多消费者 / 非匹配广播 / 形状或精度不符）→ 保持
        //    两个独立 kernel，各自按现有路径派发（JIT 兜底不变）。
        if (!kernels.empty() && kernels.back().vector_out && !k_is_comp.back() &&
            try_append(kernels.back(), static_cast<int>(i)))
        {
            k_members.back().push_back(static_cast<int>(i));
            k_out_reg.back().clear();   // P1 单输出（广播应用）
            continue;
        }

        // ②b P10-③：fold 头 + 逐元素尾链——fold kernel 的唯一消费者是逐元素
        //    应用时拼成单 kernel（fold spec 顶层 instrs = finalize 后的尾链）。
        //    必须先于 P2 分量判定：消费者通常 p2_eligible，否则会先开分量
        //    kernel、永远走不到下方通用 P1 拼接分支（matmul 头 ① / 归约头 ②
        //    的前置拼接同一动机）。不命中（多消费者 / 非其消费者 / 形状精度
        //    不符 / 尾链域非法）→ 消费者照常走 P2 分量或独立 kernel（兜底）。
        if (!kernels.empty() && kernels.back().spec.fold && !k_is_comp.back() &&
            try_append(kernels.back(), static_cast<int>(i)))
        {
            k_members.back().push_back(static_cast<int>(i));
            k_out_reg.back().clear();   // P1 单输出（fold+尾链）
            continue;
        }

        if (p2_eligible(i))
        {
            const int root = uf_find(static_cast<int>(i));
            const auto it = comp_kernel.find(root);
            if (it == comp_kernel.end())
            {
                comp_kernel.emplace(root, open_kernel(i, /*comp=*/true));
                continue;
            }
            if (comp_append(it->second, i)) continue;
            // 预算不足：分裂——同分量余下成员进新 kernel（跨 kernel 依赖经
            // 写穿输出读取），映射顶替为新 kernel
            it->second = open_kernel(i, /*comp=*/true);
            continue;
        }

        if (!kernels.empty() && !k_is_comp.back() &&
            try_append(kernels.back(), static_cast<int>(i)))
        {
            k_members.back().push_back(static_cast<int>(i));
            k_out_reg.back().clear();   // P1 单输出（不写穿）
            continue;
        }
        (void)open_kernel(i, /*comp=*/false);
    }
    return kernels;
}

// ── 切点枚举（D04 第二轮：枚举合法切点，先证合法再谈代价）──────────────────
// 产物是**动作表候选**。每张表都由现有的融合生产者（`fuse_expr_graph`，融合决策的
// 唯一真源）按切口重新产出——本函数不拼 spec、不判合法性，合法性一律交
// `dispatch_actions_legal`（唯一权威）。所以"三个生产者、一个产物、一个判据"里的
// 生产者仍然只有一份，这里只是**选**切哪条边。
//
// 切口 = 一条依赖边：consumer 从此不再与 producer 同 dispatch，改为读 producer 的
// **输出缓冲**。切成不切更快是**代价模型**的事，本函数不预测，也不按预测筛边：
//   · 分量组（P2 写穿）里的非尾成员本来就把值写进了自己的存储，切口只多一次派发；
//   · 单读寄存器链上切口则把一次寄存器直读换成一次缓冲读。
// 两种都合法、收益符号还相反，所以一律"先产表、再分类"——分类只依据两条**实测**事实：
// 划分是否变化（不变 ⇒ `already_separate`）与判据是否接受（`rejected`）。不预判
// "切了也没用"：预算分裂出来的分量里两端已分属两个动作却同属一个并查集分量，切它
// 仍会改变别的节点归属，预判会丢掉这种合法表。
//
// 一条依赖边只有四种出路：成为候选 / 划分不变 / 与更早候选划分相同（去重）/ 被拒
// （`rejected` 只在 base 表本身非法时出现——切分只放松约束，不会让合法表变非法）。
//
// `base_cuts`（联合候选 / 逐档细化）：已选中的切口。每张候选表都带着它，再额外试
// 一条边——"逐档放粗/细化"就是反复调用并把选中的切口并进 base_cuts。每次只加一条
// 边，不枚举全部子集（2^n 不可用），也不承诺搜索顺序最优（那是代价模型的事）。
//
// **尚未接线**：派发路径（`execute_fused_graph`）与计划缓存都不消费候选表；接线的
// 前置正是第二轮的资源枚举与代价模型。
//
// 未实现（显式登记，不得当成已通过）：① 输入域逆推与 tile 级再切分（第二轮后半与
// 第三轮）；② 归约切点（C4/C5：段数 + 段升序合并要表达成动作）。
enum class DispatchCandidateKind : std::uint8_t
{
    WholeFusion,   // 融合器的答案：只施加 base_cuts、不额外选切口的那张表
    PerNode,       // 最小划分：一节点一动作（不是"恒合法"，见 struct 说明）
    BoundaryCut,   // 沿一条依赖边再切一刀
};

// 一个候选 = 一张完整的动作表 + 它是怎么来的。
struct DispatchCandidate
{
    DispatchCandidateKind kind = DispatchCandidateKind::WholeFusion;
    DispatchCut cut;   // 仅 BoundaryCut 有意义
    std::vector<FusedKernel> actions;
};

// 没有成为候选的边；`reason` 是第一处失败条件（目前只有判据会拒：生产者交出的表
// 本身非法，例如单节点输入槽超预算）。
struct DispatchRejection
{
    DispatchCut cut;
    std::string reason;
};

struct DispatchEnumeration
{
    // 每张表都过了判据（外来的候选也按同一条契约读）。**可能为空**：空图直接返回空；
    // 若所有候选都被判据拒（base 表自己就非法，例如某节点超预算），这里也会是空的——
    // 枚举器不伪造回退表，非法就是非法。两表划分相同时只留第一张（融合器的答案）。
    std::vector<DispatchCandidate> candidates;
    std::vector<DispatchRejection> rejected;
    // 切了之后划分不变（实测）：这条边已经是动作边界，不是失败。
    std::vector<DispatchCut> already_separate;
    std::size_t duplicate_tables = 0;            // 与更早候选划分相同（已去重）

    // ── D04：选择与只读披露（默认不参与任何行为）─────────────────────────
    // 两个入口都只读本枚举 + 图：不改候选表、不碰引擎、不计时、不读环境变量。
    // 派发路径不调用 ⇒ 默认路径一个分支都不多（无观测、无选择）。
    //
    // select_cuts：确定性纯函数（判据与平局全序见 dispatch_split_detail 的头注），
    // 返回选中那张表**相对不切**多施加的切点集 —— 整段融合 = 空集、边界切口 =
    // 那一条边、逐节点 = 全部依赖边。基枚举自带的 base_cuts 不在返回值里（它们
    // 本来就由调用方持有）。找不到可证的更优划分 ⇒ 返回空集，理由写进 *why。
    //
    // disclose：稳定文本（谁被选中、为什么、被拒候选的最先失败条件）。只给诊断与
    // 测试读；承诺"同输入同输出"，不承诺机器可解析的长期格式。
    [[nodiscard]] std::vector<DispatchCut> select_cuts(const ExprGraph& g,
                                                       std::string* why = nullptr) const;
    [[nodiscard]] std::string disclose(const ExprGraph& g) const;
};

[[nodiscard]] inline DispatchEnumeration
enumerate_dispatch_candidates(const ExprGraph& g, std::span<const DispatchCut> base_cuts = {})
{
    DispatchEnumeration out;
    if (g.nodes.empty()) return out;

    // 依赖边（确定性：按消费者节点序、按输入槽序；同一对 (producer, consumer) 只留一条）
    std::vector<DispatchCut> edges;
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
        for (const int dep : g.nodes[i].dep_of_input)
            if (dep >= 0) edges.emplace_back(dep, static_cast<int>(i));
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    // 划分身份 = 每个动作的成员序列。合并序由节点下标唯一确定，所以划分相同
    // ⇒ 表内容相同；反过来"表内容相同但划分不同"在生产者的确定性下不成立。
    const auto same_partition =
        [](const std::vector<FusedKernel>& a, const std::vector<FusedKernel>& b)
    {
        if (a.size() != b.size()) return false;
        for (std::size_t k = 0; k < a.size(); ++k)
            if (a[k].members != b[k].members) return false;
        return true;
    };
    // 同一张表只留一份：重复是候选表语义（去重），不是失败。
    const auto admit = [&out, &same_partition](DispatchCandidate&& c)
    {
        for (const DispatchCandidate& prior : out.candidates)
            if (same_partition(prior.actions, c.actions))
            {
                ++out.duplicate_tables;
                return;
            }
        out.candidates.push_back(std::move(c));
    };
    // 唯一合法性权威：生产者交出的每张表都过判据，非法即如实记录第一处条件。
    const auto judge_and_admit = [&g, &out, &admit](DispatchCandidate&& c, std::string origin)
    {
        const DispatchLegality legal = dispatch_actions_legal(g, c.actions);
        if (!legal.legal)
        {
            out.rejected.push_back(
                DispatchRejection{c.cut, std::move(origin) + "：" + legal.reason});
            return;
        }
        admit(std::move(c));
    };

    // 基线 ①：融合器在 base_cuts 下的答案（不再额外选任何切口）。
    const std::vector<FusedKernel> base_table = fuse_expr_graph(g, base_cuts);
    judge_and_admit(
        DispatchCandidate{DispatchCandidateKind::WholeFusion, DispatchCut{}, base_table},
        "整段融合");

    // 基线 ②：一节点一动作 = **最小**划分。把每条依赖边都当切口即可——融合器的每条
    // 拼入路径都要求"被拼节点经依赖边读当前 tail"（P1 的 tail_slots / 分量组的并查集），
    // 因此全被拒。最小不等于必然合法：单节点自己超预算时判据会拒，此时它进 `rejected`
    // （枚举器不替判据兜底）。
    judge_and_admit(
        DispatchCandidate{DispatchCandidateKind::PerNode, DispatchCut{}, fuse_expr_graph(g, edges)},
        "逐节点");

    // 每条依赖边都试一刀：先产表、再分类。分类只用实测事实（划分变没变、判据接不接受），
    // 因为"两端已跨动作 ⇒ 切了也没用"是假的——预算分裂出的分量里两端已分属两个动作却
    // 同属一个并查集分量，切它仍会改变别的节点归属。
    for (const DispatchCut& cut : edges)
    {
        std::vector<DispatchCut> forced(base_cuts.begin(), base_cuts.end());
        forced.push_back(cut);
        std::vector<FusedKernel> table = fuse_expr_graph(g, forced);
        if (same_partition(table, base_table))
        {
            out.already_separate.push_back(cut);   // 切了划分不变：这条边已经是动作边界
            continue;
        }
        judge_and_admit(
            DispatchCandidate{DispatchCandidateKind::BoundaryCut, cut, std::move(table)},
            "边界切口 (" + std::to_string(cut.producer) + " → " + std::to_string(cut.consumer) +
                ")");
    }
    return out;
}

// ── 归约切点（D04 第二轮后半：C4/C5）──────────────────────────────────────
// 只回答"一条归约能不能按行分段、再用同种归约把段结果合并"，不回答"切了快不快"
// （代价模型的事）。可切的代数条件 = 结合 + 交换 + 有单位元，因此只有求和类与
// max 类；顺序即数学的形态一律拒绝并给理由（D04 第三轮：无法证明归约次序合法就
// 拒绝更长方案）。
//
// **扫描类不进图**：`ScanPrefix` / `ScanSuffix` / `OuterCol` / `Scatter` 是引擎原语
// （`ModelProgram::Op` 已把它们登记为禁区），`begin_expr` 只拦 eval_expr 族、不录
// 这些原语，所以本函数看不到那样的节点，也不复制 model_program 里那份禁区表。
// 它们在 ExprSpec 里的可表达等价形态是"归约体按行位置取值"（`Row`/`Batch` 操作数、
// 行坐标视图 = 读取地址含行号、背块状态的 fold = 三态合并）——三者都按同一条结构判据
// （行域不可平移）拒绝，判据见 probe。
//
// 段 = 归约的**行域**被分成 k 个升序区间（列归约沿 r 累加，只有行域可切）。为什么
// 段不是"同一节点写多次"：`dispatch_actions_legal` 要求每个节点恰好属于一个动作，
// 所以候选表里归约节点仍只出现一次，段是**被重放的派发**（从 `first_action` 起
// `segment_actions` 个动作，重放时用 `RowAccess(offset, mod)` 给出本段的行偏移）。
// 于是同一张 `actions` 承载多个段数：**段数不同 = 不同候选**，本函数不按表去重。
//
// 未实现（显式登记，不得当成已通过）：① 合并派发本身（`execute_fused_graph` 与
// 计划缓存都不消费候选表）；② `merge_node != -1` 的形态——IR 没有把段输出堆成一行
// 网格的节点种类，对已归约的 (1,cols) 向量再归约是恒等，故今日恒 -1；③ 三态合并
// （logsumexp / fold，属 D03）；④ "先把生产者物化、再只对归约动作分段"的另一种
// 切法（它不需要"生产者无第二消费者"这条前提，成本口径也不同）；⑤ matmul 头归约
// （行域是 batch 内 M，切分必须对齐 batch 边界 = 位置分块，归 D02）。
enum class ReductionKind : std::uint8_t
{
    Sum,
    Max,
};

struct ReductionSplitCandidate
{
    int reduce_node = -1;
    ReductionKind kind = ReductionKind::Sum;
    int segments = 0;
    std::vector<int> segment_rows;     // 每段覆盖的输入行数（行序升序）
    int merge_node = -1;               // -1 = 合并由"对段输出再做同种归约"表达
    std::vector<FusedKernel> actions;  // 被切的动作表（与 DispatchCandidate 同形态）
    int first_action = -1;             // 段重放的动作起点（actions 下标）
    int segment_actions = 0;           // 每段重放的动作个数（今日恒 1，见上）
};

struct ReductionSplitRejection
{
    int reduce_node = -1;  // -1 = 表级拒绝（动作表本身非法，切任何归约都无从谈起）
    std::string reason;
};

struct ReductionSplitEnumeration
{
    // 按 reduce_node 升序分组，组内按段数**降序**（段数多 = 切得细，排在前）。
    std::vector<ReductionSplitCandidate> candidates;
    std::vector<ReductionSplitRejection> rejected;
};

namespace reduction_split_detail
{

// 节点 → 消费者表（与 fuse_expr_graph 的 consumers 同口径：dep_of_input 引用）。
[[nodiscard]] inline std::vector<std::vector<int>> consumers_of(const ExprGraph& g)
{
    std::vector<std::vector<int>> consumers(g.nodes.size());
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
        for (const int dep : g.nodes[i].dep_of_input)
            if (dep >= 0) consumers[static_cast<std::size_t>(dep)].push_back(static_cast<int>(i));
    return consumers;
}

// 一个节点作为归约切点对象的判定结果。`is_reduction == false` = 该节点根本不是
// 归约（逐元素节点不该被记成"拒绝"）；`is_reduction && !splittable` = 是归约但
// 按结构不能切，`reason` 是第一处失败条件。
struct ReductionProbe
{
    bool is_reduction = false;
    bool splittable = false;
    ReductionKind kind = ReductionKind::Sum;
    std::string reason;
};

// 归约体是否**按行位置取值**（ExprSpec 里"顺序即数学"的可表达形态）：
//   · `Row` / `Batch` 操作数：行号/批次下标直接参与算术，分段后索引域被平移；
//   · 行坐标视图：RotateHalf（块内位置）、RowMod / RowAccess（按行取模+偏移）、
//     Transpose（读取地址含行号）、GroupedReduce*（按行分组）、RowBroadcast
//     （按行号取小向量）、BatchMod / BatchCol（按行派生出的批次下标取值）。
// 白名单之外的视图一律按行位置相关处理：新增视图种类必须显式评审其可切性，
// 不靠"没列进黑名单"默认放行。
[[nodiscard]] inline const char* row_indexed_reason(const ExprSpec& s)
{
    for (const auto& v : s.views)
    {
        const auto vk = static_cast<ExprViewKind>(v.kind);
        if (vk == ExprViewKind::Linear || vk == ExprViewKind::HeadGroup ||
            vk == ExprViewKind::ColBroadcast || vk == ExprViewKind::RowGather)
            continue;
        return "reduction body reads rows through a position-dependent view, "
               "banding would shift the row domain";
    }
    for (const auto& in : s.instrs)
    {
        const ExprOperand* ops[3] = {&in.a, &in.b, &in.c};
        const std::size_t nops = expr_instr_num_operands(static_cast<ExprOp>(in.op));
        for (std::size_t o = 0; o < nops; ++o)
        {
            const auto k = ops[o]->kind;
            if (k == static_cast<std::uint8_t>(ExprOperandKind::Row) ||
                k == static_cast<std::uint8_t>(ExprOperandKind::Batch))
                return "reduction body reads the row index (order-bearing scan), "
                       "banding shifts the index domain";
        }
    }
    return nullptr;
}

// 该节点是不是"可切的列归约"：全部判据都是结构判据（归约轴 / 输出形态 / 末指令 /
// 归约种类 / 归约贡献个数 / 行位置相关），不含形状常量、层名、文件名与设备量。
[[nodiscard]] inline ReductionProbe probe_reduction(const ExprGraphNode& n)
{
    ReductionProbe p;
    const ExprSpec& s = n.spec;

    // ① fold = 背块状态的归约（logsumexp 三态合并的唯一形态），归 D03
    if (s.fold)
    {
        p.is_reduction = true;
        p.reason = "logsumexp three-state state merge belongs to the deduction card, deferred";
        return p;
    }
    const int axis = expr_spec_reduce_axis(s);
    if (axis == -1) return p;   // 逐元素节点：不是归约，不进 rejected
    p.is_reduction = true;
    if (axis == -2)
    {
        p.reason = "expression mixes row and column reductions";
        return p;
    }
    if (axis == 0)
    {
        p.reason = "reduction axis is row-wise, only column reductions are splittable";
        return p;
    }
    // ② 归约向量必须是节点输出：广播项（如 x / colsum(x) 的整网格输出）不是可切的归约
    if (!n.vector_out)
    {
        p.reason = "column reduction is a broadcast term, the node output is the full grid";
        return p;
    }
    // ③ 末指令必须是列归约（引擎的向量输出语义：末指令为归约时直接取归约向量）
    if (s.instrs.empty())
    {
        p.reason = "column reduction is a view reduction, not a trailing reduction of the output";
        return p;
    }
    const ExprOp last_op = static_cast<ExprOp>(s.instrs.back().op);
    if (!expr_op_is_reduce(last_op))
    {
        p.reason = "reduction is not the trailing instruction of the output vector";
        return p;
    }
    if (!expr_op_reduces_cols(last_op))
    {
        p.reason = "trailing instruction reduces the row axis, the column reduction is a broadcast term";
        return p;
    }
    p.kind = (last_op == ExprOp::ColMax) ? ReductionKind::Max : ReductionKind::Sum;
    // ④ 除末指令外不得再有归约贡献：体里的归约按段算会缩小域（静默错值）
    std::size_t contributions = 0;
    for (const auto& v : s.views)
        if (expr_view_is_reduce(static_cast<ExprViewKind>(v.kind))) ++contributions;
    for (const auto& in : s.instrs)
        if (expr_op_is_reduce(static_cast<ExprOp>(in.op))) ++contributions;
    if (contributions != 1)
    {
        p.reason = "expression carries another row-domain reduction, per-segment domains would shrink";
        return p;
    }
    // ⑤ 顺序即数学的形态
    if (const char* why = row_indexed_reason(s))
    {
        p.reason = why;
        return p;
    }
    // ⑥ matmul 头的行域是 batch 内 M，切分要对齐 batch 边界 = 位置分块（D02）
    if (s.matmul)
    {
        p.reason = "matmul-headed reduction needs position blocking, owned by the streaming loss card";
        return p;
    }
    // ⑦ 至少要 2 行才可能有 2 段（段数 1 = 没切，不是候选）
    if (n.rows < 2)
    {
        p.reason = "segment count 1 is the unsplit baseline";
        return p;
    }
    p.splittable = true;
    return p;
}

// 段行数 = 等分 + 余数摊到前若干段：每段至少 1 行、段序 = 行序升序、和 = 行数。
// 不引入设备量（工作组大小/寄存器）——那些属代价模型。
[[nodiscard]] inline std::vector<int> band_rows(std::size_t rows, int segments)
{
    if (segments <= 0) return {};
    const auto k = static_cast<std::size_t>(segments);
    std::vector<int> out(k, 0);
    const std::size_t base = rows / k;
    const std::size_t rem = rows % k;
    for (std::size_t i = 0; i < k; ++i)
        out[i] = static_cast<int>(base + (i < rem ? 1 : 0));
    return out;
}

// 段划分不变量：非空、每段 > 0、和 = 输入行数（升序由生成序给出）。
[[nodiscard]] inline bool partition_covers(const std::vector<int>& parts, std::size_t rows)
{
    if (parts.empty()) return false;
    std::size_t sum = 0;
    for (const int v : parts)
    {
        if (v <= 0) return false;
        sum += static_cast<std::size_t>(v);
    }
    return sum == rows;
}

// 段重放的闭包：被重放的成员（归约节点除外）不得有动作外的消费者——重放会复制
// 它的计算，并让外部读者只看到某一段的值（静默错值）；也不得是目标传递节点
// （写穿到图外持久存储的成员被重放一次就等于把那份存储写成某一段的值）。
[[nodiscard]] inline const char* replay_not_closed(const ExprGraph& g, const FusedKernel& act,
                                                   const std::vector<std::vector<int>>& consumers)
{
    for (const int m : act.members)
    {
        if (m == act.tail) continue;   // 尾节点即将归约，其输出由合并写回（见下一条）
        const auto mi = static_cast<std::size_t>(m);
        if (g.nodes[mi].dst_id != 0)
            return "a replayed member writes a persistent target, banding would split those writes";
        for (const int c : consumers[mi])
        {
            bool inside = false;
            for (const int mm : act.members)
                if (mm == c) { inside = true; break; }
            if (!inside)
                return "a replayed member has another consumer, splitting would duplicate work";
        }
    }
    return nullptr;
}

} // namespace reduction_split_detail

[[nodiscard]] inline ReductionSplitEnumeration
enumerate_reduction_splits(const ExprGraph& g, std::span<const FusedKernel> base_actions)
{
    ReductionSplitEnumeration out;
    if (g.nodes.empty()) return out;

    // 动作表只有一个生产者（fuse_expr_graph）：空入参 = 融合器的答案，本函数不拼 spec
    const std::vector<FusedKernel> owned_base =
        base_actions.empty() ? fuse_expr_graph(g) : std::vector<FusedKernel>{};
    const std::span<const FusedKernel> table =
        base_actions.empty() ? std::span<const FusedKernel>{owned_base} : base_actions;

    // 判据唯一权威：表本身非法就没有归约切点可谈（切分只放松约束，不救非法表）
    const DispatchLegality legal = dispatch_actions_legal(g, table);
    if (!legal.legal)
    {
        out.rejected.push_back(
            ReductionSplitRejection{-1, "base action table is not legal: " + legal.reason});
        return out;
    }

    const std::vector<std::vector<int>> consumers = reduction_split_detail::consumers_of(g);

    for (int r = 0; r < static_cast<int>(g.nodes.size()); ++r)
    {
        const auto ri = static_cast<std::size_t>(r);
        const reduction_split_detail::ReductionProbe probe =
            reduction_split_detail::probe_reduction(g.nodes[ri]);
        if (!probe.is_reduction) continue;   // 逐元素节点：不是归约，不进 rejected
        if (!probe.splittable)
        {
            out.rejected.push_back(ReductionSplitRejection{r, probe.reason});
            continue;
        }

        // 归约节点所在的动作：判据已证覆盖唯一，找不到就是判据与枚举不一致
        int act = -1;
        for (std::size_t k = 0; k < table.size(); ++k)
            for (const int m : table[k].members)
                if (m == r) act = static_cast<int>(k);
        EX_ASSERT_ALWAYS(act >= 0,
                         "归约切点：判据已证每个节点恰好属于一个动作，归约节点却不在任何动作里");

        const FusedKernel& act_k = table[static_cast<std::size_t>(act)];
        // 重放的动作必须以归约节点为尾：同动作内的融合消费者（归约头 + 广播应用）
        // 会读到本段的部分值，而它要的是合并后的完整归约
        if (act_k.tail != r)
        {
            out.rejected.push_back(ReductionSplitRejection{
                r, "reduction is not the tail of its action, a fused consumer would read band partials"});
            continue;
        }
        if (const char* why = reduction_split_detail::replay_not_closed(g, act_k, consumers))
        {
            out.rejected.push_back(ReductionSplitRejection{r, why});
            continue;
        }
        // 归约的输入生产者不得有第二消费者：段读要按行偏移取该存储，本轮不证明
        // 那份布局能同时服务别的读者（跨动作时同样拒绝，见文件头的未实现 ④）
        bool shared = false;
        for (const int dep : g.nodes[ri].dep_of_input)
            if (dep >= 0 && consumers[static_cast<std::size_t>(dep)].size() != 1) shared = true;
        if (shared)
        {
            out.rejected.push_back(ReductionSplitRejection{
                r, "reduced input has another consumer, splitting would duplicate work"});
            continue;
        }

        // 段数上限：每段至少一行（= 一个非空归约）；段序列重放的总指令量
        // segments * 段动作指令数 不得超过既有指令预算 EXPR_MAX_INSTRS（不引入设备量）
        const std::size_t rows = g.nodes[ri].rows;
        const std::size_t band_instrs = std::max<std::size_t>(1, act_k.spec.instrs.size());
        const std::size_t max_segments = std::min(rows, EXPR_MAX_INSTRS / band_instrs);
        if (max_segments < 2)
        {
            out.rejected.push_back(ReductionSplitRejection{
                r, "segment count 1 is the unsplit baseline"});
            continue;
        }
        // 降序：段数多 = 切得细，排在前（每档都是独立候选，同一张表不去重）
        for (std::size_t seg = max_segments; seg >= 2; --seg)
        {
            std::vector<int> parts = reduction_split_detail::band_rows(rows, static_cast<int>(seg));
            if (!reduction_split_detail::partition_covers(parts, rows))
            {
                out.rejected.push_back(ReductionSplitRejection{
                    r, "segment partition is not a positive ascending cover of the input rows"});
                break;   // 段数再小也不会更好，这一档之后的划分问题属生成器缺陷
            }
            ReductionSplitCandidate c;
            c.reduce_node = r;
            c.kind = probe.kind;
            c.segments = static_cast<int>(seg);
            c.segment_rows = std::move(parts);
            c.merge_node = -1;
            c.actions.assign(table.begin(), table.end());
            c.first_action = act;
            c.segment_actions = 1;
            out.candidates.push_back(std::move(c));
        }
    }
    return out;
}

// ── 输入域逆推（D04 第四轮：输出 tile → 输入域）──────────────────────────
// 给定图里某个节点 + 该节点输出的一个 tile（行 × 列半开区间），按 ExprSpec 的视图
// 寻址规则逆推**每个输入槽**必须读到的输入域：能证明就给精确区间，证不出就带理由
// 拒绝（与归约切点同一风格：`proven == false` 时 `domains` 为空、`reason` 非空）。
//
// 为什么以「输入槽」为单位：视图是逐槽的寻址规则（`spec.views[i]` 与
// `dep_of_input[i]` / `input_tensors[i]` 一一对应），域也只能逐槽给出。指令里的
// `Input(i)` 操作数只表示"读第 i 槽"，不改变该槽的寻址规则。
//
// 只证地址与行位置无关的视图（判据只看结构：视图种类、指令算子种类、有无 matmul
// 段、有无 fold；不含设备量、名字、文件名）：
//   · Linear / HeadGroup：恒等寻址 ⇒ 输入 tile 就是输出 tile（**不扩也不缩**）；
//   · ColBroadcast：输入是 (1, cols) 列向量，读 b[c] ⇒ 行域恒为整行（[0,1)）、
//     列域 = 输出列 tile；
//   · ColReduceSum / ColReduceMax：该输入先被归约成 (1, cols) 再广播，每个输出元素
//     都依赖整列 ⇒ 返回该输入列的**完整行域**。它与"节点输出是归约向量"是两件事
//     （后者见下面的拒绝项）：广播形态的节点输出仍是整网格，逐 tile 的域有界。
// 其余视图（RowMod / RotateHalf / RowAccess / Transpose / GroupedReduce* /
// RowBroadcast / RowReduce* / BatchMod / RowGather / BatchCol）的读取地址含行号，
// 或按行分组、跨行取值，输出 tile 不约束输入行域 ⇒ 拒绝。白名单之外的视图种类同样
// 拒绝：新增视图必须显式评审可逆推性，不靠"没列进黑名单"默认放行。
//
// 归约**指令**（ColSum/ColMax/RowSum/RowMax）是视图之外的第二条扩域来源：输出元素
// 读的是归约结果，它依赖被归约寄存器所引用的每个槽的整条归约轴。这里按寄存器 → 槽
// 的依赖掩码把它折成"该槽整列 / 整行"，与视图域取**并**（同一槽可能既被逐元素读、
// 又被归约读，覆盖会让域变小 = 少读）。掩码按指令序前向传递；canonical spec 的
// 依赖序由 validate 保证，前向引用属非法 spec，不在本函数重复判定。
//
// 不在本函数范围内：① 跨线程 / 跨工作组 / 跨队列 / 宿主可见的依赖标注（D04 的另一
// 半）；② 输入存储形状的核对——域只在"视图映射"这一层给出，存储形状对不上属录制期
// 错误；③ 行归约视图（RowReduce*）的域本可给出（行带 × 整列），但本卡只落列域规则，
// 故记为拒绝而不给一个没人验证的形态。
struct InputDomainRect
{
    std::size_t row_begin = 0;
    std::size_t row_end = 0;   // 半开
    std::size_t col_begin = 0;
    std::size_t col_end = 0;   // 半开
};

// 一个输入槽的域。`operand_index` = **输入槽下标**（与 `spec.views` / 节点的
// `dep_of_input` / `input_tensors` 同序，不是指令里操作数的位置）；`node` = 该槽的
// 来源图节点下标，-1 = 图外输入。
struct InputDomainOperand
{
    int operand_index = 0;
    int node = -1;
    InputDomainRect rect;
};

struct InputDomainDerivation
{
    bool proven = false;
    std::string reason;                        // proven == true 时为空
    std::vector<InputDomainOperand> domains;   // 按 operand_index 升序；proven == false 时为空
};

namespace input_domain_detail
{

// 视图种类名：只用于拒绝理由的可定位文本（判据本身只认枚举值）。逐枚举显式列出、
// 末尾再兜底——将来新增视图种类会因 -Wswitch 编译失败而必须过一遍可逆推性评审。
[[nodiscard]] inline const char* view_name(ExprViewKind k) noexcept
{
    switch (k)
    {
    case ExprViewKind::Linear: return "Linear";
    case ExprViewKind::HeadGroup: return "HeadGroup";
    case ExprViewKind::ColBroadcast: return "ColBroadcast";
    case ExprViewKind::ColReduceSum: return "ColReduceSum";
    case ExprViewKind::ColReduceMax: return "ColReduceMax";
    case ExprViewKind::RowReduceSum: return "RowReduceSum";
    case ExprViewKind::RowReduceMax: return "RowReduceMax";
    case ExprViewKind::RotateHalf: return "RotateHalf";
    case ExprViewKind::RowMod: return "RowMod";
    case ExprViewKind::RowAccess: return "RowAccess";
    case ExprViewKind::RowBroadcast: return "RowBroadcast";
    case ExprViewKind::RowGather: return "RowGather";
    case ExprViewKind::BatchMod: return "BatchMod";
    case ExprViewKind::BatchCol: return "BatchCol";
    case ExprViewKind::GroupedReduceSum: return "GroupedReduceSum";
    case ExprViewKind::GroupedReduceMax: return "GroupedReduceMax";
    case ExprViewKind::Transpose: return "Transpose";
    }
    return "Unknown";
}

} // namespace input_domain_detail

[[nodiscard]] inline InputDomainDerivation derive_input_domains(const ExprGraph& g, int node,
                                                               const InputDomainRect& output_tile)
{
    InputDomainDerivation out;
    if (g.nodes.empty())
    {
        out.reason = "graph has no nodes";
        return out;
    }
    if (node < 0 || static_cast<std::size_t>(node) >= g.nodes.size())
    {
        out.reason = "node index " + std::to_string(node) + " is outside the graph (" +
                     std::to_string(g.nodes.size()) + " nodes)";
        return out;
    }
    const ExprGraphNode& n = g.nodes[static_cast<std::size_t>(node)];
    const ExprSpec& s = n.spec;

    // 归约向量的输出不是可切网格：每个 tile 都要整条归约轴，切了不缩小读集；段合并的
    // 代数前提（结合 + 交换 + 单位元）归归约切点（C4/C5），本卡不重复判定。
    if (n.vector_out)
    {
        out.reason = "the node output is a reduction vector, one output tile cannot be pushed back "
                     "to a bounded input domain, segmented merge belongs to the reduction "
                     "split card";
        return out;
    }
    // fold：行标量态跨块进位 ⇒ 每个输出行依赖整条收缩轴，(行, 列) tile 不起约束作用
    if (s.fold)
    {
        out.reason = "the node carries a fold segment, cross-block state makes every output row "
                     "depend on the whole contraction axis, no tile-local input domain";
        return out;
    }
    // matmul 头：元素链读的是 C(r,c)，每个输出元素都要整条收缩轴 K；沿 K 切属位置分块
    if (s.matmul)
    {
        out.reason = "the node carries a matmul segment, the elementwise chain reads the whole "
                     "contraction axis, per-tile domains need position blocking";
        return out;
    }
    // 多输出（写穿 extras）：一个输出 tile 不描述其它输出槽的输入需求，域会算小
    if (!s.extras.empty())
    {
        out.reason =
            "the spec materialises extra outputs, one output tile does not describe their input "
            "domain";
        return out;
    }
    // 半开区间的两条几何前提。越界 tile 逆推出的域会让读端越界读 ⇒ 拒绝而不钳到边界
    // （钳完是一个没人需要的域，还掩盖了调用方的形状错误）
    if (output_tile.row_begin >= output_tile.row_end ||
        output_tile.col_begin >= output_tile.col_end)
    {
        out.reason = "output tile is not a non-empty half-open rectangle";
        return out;
    }
    if (output_tile.row_end > n.rows || output_tile.col_end > n.cols)
    {
        out.reason = "output tile exceeds the node output grid (" + std::to_string(n.rows) + ", " +
                     std::to_string(n.cols) + "), a derived domain would read out of bounds";
        return out;
    }
    if (s.views.size() != n.dep_of_input.size())
    {
        out.reason = "node input slots do not match the spec views, the input grid is unbound";
        return out;
    }
    const std::size_t slots = s.views.size();
    if (slots > 32)
    {
        out.reason = "the spec has more input slots than the dependency mask carries (" +
                     std::to_string(slots) + ")";
        return out;
    }

    // 每槽的域规则：in_rows = 该槽存储的行数；rows_all / cols_all = "整条轴"（视图或
    // 归约指令要求的），否则取输出 tile 的对应边。
    std::vector<std::size_t> in_rows(slots, n.rows);
    std::vector<std::uint8_t> rows_all(slots, 0);
    std::vector<std::uint8_t> cols_all(slots, 0);

    for (std::size_t i = 0; i < slots; ++i)
    {
        const auto vk = static_cast<ExprViewKind>(s.views[i].kind);
        switch (vk)
        {
        case ExprViewKind::Linear:
        case ExprViewKind::HeadGroup:
            break;   // 恒等寻址：行 / 列边界都直接来自 tile
        case ExprViewKind::ColBroadcast:
            in_rows[i] = 1;   // (1, cols) 列向量：唯一那一行就是整行
            rows_all[i] = 1;
            break;
        case ExprViewKind::ColReduceSum:
        case ExprViewKind::ColReduceMax:
            rows_all[i] = 1;   // 归约视图：每个输出元素依赖该列的整条行轴
            break;
        default:
            out.reason = "input slot " + std::to_string(i) +
                         " reads through a position-dependent view (" +
                         input_domain_detail::view_name(vk) +
                         "), the address depends on the output row, no tile-local domain";
            return out;
        }
    }

    // 归约指令的扩域（见上方说明）：按寄存器 → 槽的掩码传递，只置"整条轴"标志，
    // 与视图域取并（覆盖 = 少读）。
    std::vector<std::uint32_t> slot_mask_of_reg(s.num_regs, 0);
    for (const ExprInstr& ins : s.instrs)
    {
        const ExprOp op = static_cast<ExprOp>(ins.op);
        if (ins.dst >= s.num_regs)
        {
            out.reason = "instruction writes register " + std::to_string(ins.dst) +
                         ", the spec declares " + std::to_string(s.num_regs);
            return out;
        }
        const std::size_t nops = expr_instr_num_operands(op);
        const ExprOperand* ops[3] = {&ins.a, &ins.b, &ins.c};
        std::uint32_t mask = 0;
        for (std::size_t o = 0; o < nops; ++o)
        {
            const ExprOperand& src = *ops[o];
            switch (static_cast<ExprOperandKind>(src.kind))
            {
            case ExprOperandKind::Input:
                if (src.idx >= slots)
                {
                    out.reason = "instruction reads input slot " + std::to_string(src.idx) +
                                 ", the node has " + std::to_string(slots) + " input slots";
                    return out;
                }
                mask |= 1u << src.idx;
                break;
            case ExprOperandKind::Reg:
            case ExprOperandKind::Fanout:
                if (src.idx >= s.num_regs)
                {
                    out.reason = "instruction reads register " + std::to_string(src.idx) +
                                 ", the spec declares " + std::to_string(s.num_regs);
                    return out;
                }
                mask |= slot_mask_of_reg[src.idx];
                break;
            default:
                break;   // 常量 / 运行时参数 / 网格下标 / matmul 与 fold 态都不指向输入槽
            }
        }
        slot_mask_of_reg[ins.dst] = mask;
        if (!expr_op_is_reduce(op)) continue;
        // ColSum / ColMax 沿行轴归约（读结果要整列），RowSum / RowMax 反之（整行）
        const bool over_rows = expr_op_reduces_cols(op);
        for (std::size_t i = 0; i < slots; ++i)
        {
            if ((mask & (1u << i)) == 0) continue;
            if (over_rows) rows_all[i] = 1;
            else cols_all[i] = 1;
        }
    }

    out.domains.reserve(slots);
    for (std::size_t i = 0; i < slots; ++i)
    {
        InputDomainOperand d;
        d.operand_index = static_cast<int>(i);
        d.node = n.dep_of_input[i];   // 与 operand_index 同序：dep_of_input 与 views 一一对应
        d.rect.row_begin = (rows_all[i] != 0) ? 0 : output_tile.row_begin;
        d.rect.row_end = (rows_all[i] != 0) ? in_rows[i] : output_tile.row_end;
        d.rect.col_begin = (cols_all[i] != 0) ? 0 : output_tile.col_begin;
        d.rect.col_end = (cols_all[i] != 0) ? n.cols : output_tile.col_end;
        out.domains.push_back(d);
    }
    out.proven = true;
    return out;
}

// ── 输出 tile 的所有权分配（D04 第四轮后半）─────────────────────────────────
// 任务卡：「若某输出需要未结束的其它工作组结果，尝试可证明合法的重新分配所有权或
// 局部重算，否则切分并加显式依赖。」本函数就是那一句的**判据**：给定图里某个节点 +
// 该节点输出的一个 tile，逐输入槽回答"这个槽的输入由谁负责"。
//   · Owned —— 本工作组自己就有它：图外绑定的输入，或生产者只喂本节点且无顺序隐患
//     ⇒ 生产者并进本工作组；
//   · Recompute —— 本工作组按需局部重算 producer 的这块。前提 = 该槽的输入域**可证
//     且有界**（只需生产者网格的一部分，重算才"局部"）；
//   · ExplicitDependency —— 前两条都不成立 = 任务卡的兜底：切分并加显式依赖。
// 两条正交前提（全部是结构判据：视图/指令种类、消费者计数、顺序隐患边、有无图外绑定。
// 不含设备量、层名、文件名、形状常量）：
//   ① 能否**拥有**：生产者只有本节点一个消费者，且与本节点之间没有 `dst_order_constraints`
//      的隐患边。隐患边表示"两者的相对执行序对外可观测"，把生产者并进本工作组就改写了
//      这个序。重算**不读**生产者的写目标存储，所以隐患不否决 Recompute，只否决 Owned。
//   ② 能否**重算**：`derive_input_domains` 可证的本槽域**不等于**生产者的整个输出网格。
//      域不可证（matmul 头 / fold 段 / 归约向量输出 / 位置相关视图 / 多输出）时不得默默
//      降级成 Recompute —— 那等于"没证明也能跑"。
// 域不可证 ≠ 整份计划不可证：域只约束 in-graph 槽（图外槽与它无关），所以那时照常给出
// 计划，只是 in-graph 槽落 ExplicitDependency。`proven == true` 的含义是「每个槽都拿到了
// 裁决」，不是「全都能融合」；`proven == false` 专门留给调用方错误（空图 / 节点越界 /
// 退化或越界 tile / 槽表与视图不一致），此时 slots 为空、reason 非空。
// 范围外（显式登记，不得当成已覆盖）：① "生产者是否落入结果集合"——ExprGraph 不携带结果
// 集合（`node_outputs` 只是占位注册表，`saves_outputs()` 是"全体保留"的总开关，都给不出
// "哪些节点是声明的结果"），故本函数不拿它当裁决项，也不造恒 false 分支；能证的那一半
// （生产者写图外持有的目标）只作理由里的披露。② 跨线程 / 跨队列的实际同步原语。
// ③ 输入存储形状的核对（域只在"视图映射"这一层给出）。
enum class TileOwnershipVerdict : std::uint8_t
{
    Owned,               // 本工作组自己产出 / 自己就有
    Recompute,           // 本工作组局部重算生产者的一块
    ExplicitDependency,  // 切分 + 显式跨工作组依赖（兜底）
};

struct TileOwnership
{
    int operand_index = 0;   // 输入槽下标（与 spec.views / dep_of_input 同序）
    int node = -1;           // 该槽的来源图节点；-1 = 图外绑定
    TileOwnershipVerdict verdict = TileOwnershipVerdict::Owned;
    std::string reason;      // 恒非空：连 Owned 也要说清凭什么（理由是用例的断言面）
};

struct TileOwnershipPlan
{
    bool proven = false;
    std::string reason;                  // proven == false 时非空
    std::vector<TileOwnership> slots;    // 按 operand_index 升序；proven == false 时为空
};

namespace tile_ownership_detail
{

// 生产者是否只喂本节点。同一节点可以经多个槽读同一个生产者（`consumers_of` 会给重复项），
// 所以判据是"每个消费者都是本节点"，而不是消费者条数 == 1。
[[nodiscard]] inline bool only_consumer_is(const std::vector<std::vector<int>>& consumers,
                                          int producer, int node)
{
    const std::vector<int>& cs = consumers[static_cast<std::size_t>(producer)];
    if (cs.empty()) return false;
    for (const int c : cs)
        if (c != node) return false;
    return true;
}

// 域是否只覆盖生产者网格的一部分。等于整网格 ⇒ 每个 tile 都要重算生产者的全部输出，
// 那不是"局部"重算，所有权也没被重新分配（只是把同一份工作做了 N 遍）。
[[nodiscard]] inline bool domain_is_bounded(const InputDomainRect& r,
                                           const ExprGraphNode& producer) noexcept
{
    return !(r.row_begin == 0 && r.row_end == producer.rows && r.col_begin == 0 &&
             r.col_end == producer.cols);
}

// 两节点之间是否有顺序隐患边。边只编码"谁必须先执行"，两个方向都算隐患。
[[nodiscard]] inline bool hazard_between(std::span<const std::pair<int, int>> edges, int a, int b)
{
    for (const auto& e : edges)
        if ((e.first == a && e.second == b) || (e.first == b && e.second == a)) return true;
    return false;
}

} // namespace tile_ownership_detail

[[nodiscard]] inline TileOwnershipPlan assign_tile_ownership(const ExprGraph& g, int node,
                                                            const InputDomainRect& output_tile)
{
    TileOwnershipPlan out;
    if (g.nodes.empty())
    {
        out.reason = "graph has no nodes";
        return out;
    }
    if (node < 0 || static_cast<std::size_t>(node) >= g.nodes.size())
    {
        out.reason = "node index " + std::to_string(node) + " is outside the graph (" +
                     std::to_string(g.nodes.size()) + " nodes)";
        return out;
    }
    const ExprGraphNode& n = g.nodes[static_cast<std::size_t>(node)];
    // 几何前提在本函数自己判一次（不是重复 derive 的工作）：越界 / 退化 tile 是调用方的
    // 形状错误，不该被 matmul / fold 的结构拒绝抢先报成"域不可证"。derive 的拒绝序里
    // 结构项排在几何项之前，靠它报错就会把调用方错误说成结构事实。
    if (output_tile.row_begin >= output_tile.row_end ||
        output_tile.col_begin >= output_tile.col_end)
    {
        out.reason = "output tile is not a non-empty half-open rectangle";
        return out;
    }
    if (output_tile.row_end > n.rows || output_tile.col_end > n.cols)
    {
        out.reason = "output tile exceeds the node output grid (" + std::to_string(n.rows) + ", " +
                     std::to_string(n.cols) + "), a tile plan would read out of bounds";
        return out;
    }
    if (n.spec.views.size() != n.dep_of_input.size())
    {
        out.reason = "node input slots do not match the spec views, the input slot table is unbound";
        return out;
    }
    const std::size_t slots = n.dep_of_input.size();

    // 域只取一次（逐槽调用会让理由随调用次数漂移、32 槽就是 32 次重推）。域是"每槽一条"
    // 的契约：条数对不上就退回"域不可用"，不按 operand_index 猜。
    const InputDomainDerivation domains = derive_input_domains(g, node, output_tile);
    const bool domains_usable = domains.proven && domains.domains.size() == slots;
    const std::vector<std::vector<int>> consumers = reduction_split_detail::consumers_of(g);
    const std::vector<std::pair<int, int>> hazards = dst_order_constraints(g);

    out.slots.reserve(slots);
    for (std::size_t i = 0; i < slots; ++i)
    {
        TileOwnership slot;
        slot.operand_index = static_cast<int>(i);
        slot.node = n.dep_of_input[i];
        if (slot.node < 0)
        {
            slot.verdict = TileOwnershipVerdict::Owned;
            slot.reason = "外部绑定：槽 " + std::to_string(i) + " 读的是图外输入，本工作组直接拥有";
            out.slots.push_back(std::move(slot));
            continue;
        }
        const int producer = slot.node;
        const ExprGraphNode& p = g.nodes[static_cast<std::size_t>(producer)];
        const bool bounded =
            domains_usable && tile_ownership_detail::domain_is_bounded(domains.domains[i].rect, p);
        const bool hazard = tile_ownership_detail::hazard_between(hazards, producer, node);
        const bool sole_consumer =
            tile_ownership_detail::only_consumer_is(consumers, producer, node);
        if (sole_consumer && !hazard)
        {
            slot.verdict = TileOwnershipVerdict::Owned;
            slot.reason = "single consumer: 节点 " + std::to_string(producer) +
                          " 只喂本节点且无顺序隐患，它的这块由本工作组自己产出";
            out.slots.push_back(std::move(slot));
            continue;
        }
        if (bounded)
        {
            slot.verdict = TileOwnershipVerdict::Recompute;
            slot.reason =
                (sole_consumer ? std::string("顺序隐患挡住所有权，但域有界")
                               : std::string("多消费者 + 域有界")) +
                "：本工作组局部重算节点 " + std::to_string(producer) +
                " 的这块 (bounded input domain, local recompute)";
            out.slots.push_back(std::move(slot));
            continue;
        }
        // 兜底 = 切分 + 显式依赖。理由按固定优先级取"最先挡住所有权的那条结构事实"（隐患
        // → 域），同一张图因此在任何调用序下都给同一句文本。走到这里而隐患为假时 `bounded`
        // 必然为假（有界已被上一支接走），故只有域的两种形态：不可证 / 可证但无界。
        slot.verdict = TileOwnershipVerdict::ExplicitDependency;
        std::string why;
        if (hazard)
            why = "hidden order hazard: nodes " + std::to_string(producer) + " and " +
                  std::to_string(node) + " are tied by a destination-write order edge";
        else
            why = "unbounded input domain: " +
                  (domains_usable
                       ? std::string("the derived domain covers the whole producer grid")
                       : domains.reason);
        // 披露而非判据（见上方"范围外 ①"）：dst_id != 0 证明生产者的写目标是图外持有的
        // 既有张量，其结果外部可见。ExprGraph 给不出结果集合，所以它只进理由、不改裁决。
        if (p.dst_id != 0)
            why += "; the producer result is externally visible (it writes a storage held "
                   "outside the graph)";
        slot.reason = std::move(why);
        out.slots.push_back(std::move(slot));
    }
    out.proven = true;
    return out;
}

// ── 资源枚举与静态代价（D04 第二轮前半）──────────────────────────────────
// 只吃 (图, 动作表)，只数**结构上确定**的量。四条设计线：
//   · 不猜设备量：工作组大小、共享区、每线程活值、寄存器压力与溢出、并行度、编译
//     与提交耗时一律不出现——它们要么依赖设备能力（第二轮后半的实测），要么依赖
//     生成器实现细节（E02 的代价模型）。静态造出来的数不可复现，只会变成"按猜测
//     调参"；同理不按模型名/层名/形状特判，估计只在图结构与动作表上取值。
//   · 不重复判定：资源是否越限的唯一权威仍是 `dispatch_actions_legal` 的预算项；
//     这里只**披露**每个动作的槽位/指令数，不重新判合法、也不改判据。
//   · 前提是入参已合法：`actions` 应取自 `enumerate_dispatch_candidates`（那里的每
//     张表都过判据）。本函数不校验覆盖/次序/依赖——重叠或漏项的输入会算出无意义
//     的数，它不是校验器。
//   · 排序用**偏序**而不是加权标量：真实总代价要给各维度定权重，而权重是设备相关
//     的，只能来自实测（E02/E03）。给一个标量顺序键 = 把未测的权重编进默认路径，
//     也就会"为了减少派发而强推融合"。`dominates()` 只在四项都不劣且至少一项更优
//     时为真，因此"派发更少但边界物化更多"的两张表互不支配，留给实测裁决。
//
// 未知量（显式登记，不得当成已覆盖）：P1 链成员间的寄存器直读与 P2 写穿的存储流量
// 记在动作内部，静态判不出融合产物走哪条路，故不计入任何字节数；每线程活值、共享
// 区与寄存器溢出风险本函数不估计。
struct DispatchActionResource
{
    int first_node = -1;   // members 首项（动作里最靠前的节点）
    int tail = -1;         // 动作输出节点（FusedKernel::tail）
    std::size_t nodes = 0;
    std::size_t input_slots = 0;   // spec.views.size()（上限 EXPR_MAX_INPUTS）
    std::size_t const_slots = 0;   // spec.consts.size()（上限 EXPR_MAX_CONSTS）
    std::size_t instrs = 0;        // spec.instrs.size()（上限 EXPR_MAX_INSTRS）
    std::uint64_t external_read_bytes = 0;  // 读图外输入：外部张量网格 × 精度字节
    std::uint64_t output_write_bytes = 0;   // 本动作输出：动作网格 × 精度字节
};

struct DispatchCostEstimate
{
    std::vector<DispatchActionResource> actions;   // 与入参同序同长
    std::size_t dispatch_count = 0;                 // == actions.size()
    std::size_t total_instrs = 0;                   // 各动作指令数之和
    std::size_t boundary_edges = 0;                 // 跨动作依赖边数
    std::uint64_t boundary_bytes = 0;        // 边界上的**单份**物化字节（每个 producer 一次）
    std::uint64_t boundary_read_bytes = 0;   // 消费者重读边界值的字节（按边累加）
    std::uint64_t external_read_bytes = 0;
    std::uint64_t output_write_bytes = 0;

    // Pareto 偏序：四维（派发数 / 指令数 / 边界物化 / 外部读写）都不劣且至少一维更优。
    // 无权重、无阈值，故不表达"哪个更快"，只表达"哪个不必实测就能排除"。
    [[nodiscard]] bool dominates(const DispatchCostEstimate& other) const noexcept
    {
        const std::uint64_t flow = boundary_bytes + boundary_read_bytes;
        const std::uint64_t io = external_read_bytes + output_write_bytes;
        const std::uint64_t other_flow = other.boundary_bytes + other.boundary_read_bytes;
        const std::uint64_t other_io = other.external_read_bytes + other.output_write_bytes;
        const bool no_worse = dispatch_count <= other.dispatch_count &&
                              total_instrs <= other.total_instrs && flow <= other_flow &&
                              io <= other_io;
        const bool better = dispatch_count < other.dispatch_count ||
                            total_instrs < other.total_instrs || flow < other_flow || io < other_io;
        return no_worse && better;
    }
};

// 一个网格的存储字节数；算术溢出与"非存储精度"都显式拒绝（不饱和、不静默归零）。
[[nodiscard]] inline exstl::Result<std::uint64_t>
dispatch_grid_bytes(std::size_t rows, std::size_t cols, Precision prec)
{
    const std::size_t bpp = precision_bytes(prec);
    if (bpp == 0)
        EX_FAIL(std::string("代价估计遇到非存储精度：") + precision_name(prec) +
                "（保留值/T1_58 不是张量存储精度，字节数无定义）");
    constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
    const std::uint64_t r = static_cast<std::uint64_t>(rows);
    const std::uint64_t c = static_cast<std::uint64_t>(cols);
    if (c != 0 && r > kMax / c)
        EX_FAIL("代价估计的网格算术溢出：" + std::to_string(rows) + " × " + std::to_string(cols));
    const std::uint64_t elems = r * c;
    if (elems > kMax / bpp)
        EX_FAIL("代价估计的字节数算术溢出：" + std::to_string(elems) + " 元素 × " +
                std::to_string(bpp));
    return elems * static_cast<std::uint64_t>(bpp);
}

[[nodiscard]] inline exstl::Result<DispatchCostEstimate>
estimate_dispatch_cost(const ExprGraph& g, std::span<const FusedKernel> actions)
{
    DispatchCostEstimate out;
    out.actions.reserve(actions.size());

    // 节点输出字节按**图节点**算（= 该节点作为其动作 tail 时的输出规模）。边界两侧
    // 的字节必须用同一份口径，否则"切一刀多多少物化"没法配对比较。
    std::vector<std::uint64_t> node_bytes(g.nodes.size(), 0);
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
    {
        EX_TRY(nb, dispatch_grid_bytes(g.nodes[i].rows, g.nodes[i].cols, g.nodes[i].prec));
        node_bytes[i] = *nb;
    }

    std::vector<std::int64_t> action_of(g.nodes.size(), -1);
    for (std::size_t k = 0; k < actions.size(); ++k)
        for (const int m : actions[k].members)
            if (m >= 0 && static_cast<std::size_t>(m) < g.nodes.size())
                action_of[static_cast<std::size_t>(m)] = static_cast<std::int64_t>(k);

    // 边界 producer 去重：一个 producer 的输出被多个动作/多槽读，物化只有一份。
    std::vector<std::uint8_t> boundary_producer(g.nodes.size(), 0);

    for (std::size_t k = 0; k < actions.size(); ++k)
    {
        const FusedKernel& a = actions[k];
        DispatchActionResource r;
        r.first_node = a.members.empty() ? -1 : a.members.front();
        r.tail = a.tail;
        r.nodes = a.members.size();
        r.input_slots = a.spec.views.size();
        r.const_slots = a.spec.consts.size();
        r.instrs = a.spec.instrs.size();
        EX_TRY(ow, dispatch_grid_bytes(a.rows, a.cols, a.prec));
        r.output_write_bytes = *ow;

        for (const FusedKernelInput& in : a.inputs)
        {
            if (in.node >= 0)
            {
                const auto pi = static_cast<std::size_t>(in.node);
                if (pi < g.nodes.size() && action_of[pi] == static_cast<std::int64_t>(k))
                    continue;   // 动作内输入：融合产物的内部流量，静态判不出形态
                ++out.boundary_edges;
                if (pi < g.nodes.size())
                {
                    out.boundary_read_bytes += node_bytes[pi];
                    if (boundary_producer[pi] == 0)
                    {
                        boundary_producer[pi] = 1;
                        out.boundary_bytes += node_bytes[pi];
                    }
                }
            }
            else if (in.external.valid())
            {
                EX_TRY(eb, dispatch_grid_bytes(in.external.rows(), in.external.cols(),
                                               in.external.precision()));
                r.external_read_bytes += *eb;
            }
        }
        out.external_read_bytes += r.external_read_bytes;
        out.output_write_bytes += r.output_write_bytes;
        out.total_instrs += r.instrs;
        out.actions.push_back(r);
    }
    out.dispatch_count = actions.size();
    return out;
}

// ── D04 选择：判据、平局全序与披露的唯一实现（内部命名空间，不导出）─────────
// 判据三档，顺序即优先级（前一档不满足就不进入后一档）：
//   ① 硬约束：每张候选表按**唯一合法性权威** dispatch_actions_legal 重判。"挂在
//      候选表里"不等于"可执行"——枚举器只准入它判过的表，但候选表也可能由调用方
//      手工装配；非法的一律不参与比较，第一处失败条件进披露。
//   ② 静态代价：estimate_dispatch_cost 的四维（派发数 / 指令数 / 边界物化 /
//      外部读写）按 DispatchCostEstimate::dominates 求 Pareto 前沿——无权重、无
//      阈值，不表达"哪个更快"，只表达"哪个不必实测就能排除"。
//   ③ 平局：前沿内按显式全序取最小。全序 = 派发数 → 边界流量 → 指令数 → 外部
//      读写 → 切点数 → 划分成员序 → 候选种类 → 切口。全部是结构/整数量，与候选
//      到达顺序无关（铁律 8：同一批候选换个顺序必须选出同一张表）。
//
// 采用规则（"找不到证明保留原序"）：非空切点集只有在**严格支配不切基线**时才被
// 采用。基线另外三维按节点守恒——每个节点恰好是一个动作的 tail（输出写一次）、
// 每条外部输入只被它自己的消费者读一次、指令数随节点走——所以切分唯一可能的收益
// 方向是派发数变少；证明不了就返回空集（不切 = 融合器的答案）。基线缺失（调用方
// 只交了切分表）时退化为"前沿全序取最小"，理由里如实写明这不是证明。
namespace dispatch_split_detail
{

// 候选表**相对不切**多施加的切点集（枚举序 → 排序去重，便于直接进计划键）。
[[nodiscard]] inline std::vector<DispatchCut> extra_cuts(const ExprGraph& g,
                                                         const DispatchCandidate& c)
{
    std::vector<DispatchCut> cuts;
    if (c.kind == DispatchCandidateKind::WholeFusion) return cuts;
    if (c.kind == DispatchCandidateKind::BoundaryCut)
    {
        if (c.cut.producer >= 0 && c.cut.consumer >= 0) cuts.push_back(c.cut);
        return cuts;
    }
    // 逐节点表 = 每条依赖边都切开（与枚举器产出它的方式同源）。
    for (std::size_t i = 0; i < g.nodes.size(); ++i)
        for (const int dep : g.nodes[i].dep_of_input)
            if (dep >= 0) cuts.emplace_back(dep, static_cast<int>(i));
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}

[[nodiscard]] inline const char* kind_name(DispatchCandidateKind k) noexcept
{
    switch (k)
    {
    case DispatchCandidateKind::WholeFusion:
        return "whole-fusion";
    case DispatchCandidateKind::PerNode:
        return "per-node";
    case DispatchCandidateKind::BoundaryCut:
        return "boundary-cut";
    }
    return "unknown";
}

[[nodiscard]] inline std::uint64_t flow_bytes(const DispatchCostEstimate& c) noexcept
{ return c.boundary_bytes + c.boundary_read_bytes; }

[[nodiscard]] inline std::uint64_t io_bytes(const DispatchCostEstimate& c) noexcept
{ return c.external_read_bytes + c.output_write_bytes; }

// 划分比较（长度定界 + 逐动作成员序）：严格弱序，且只依赖表内容。
[[nodiscard]] inline int compare_partition(const std::vector<FusedKernel>& a,
                                           const std::vector<FusedKernel>& b) noexcept
{
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t k = 0; k < a.size(); ++k)
    {
        if (a[k].members == b[k].members) continue;
        return a[k].members < b[k].members ? -1 : 1;
    }
    return 0;
}

struct Choice
{
    bool adopted = false; // true = 采用非空切点集
    std::size_t candidate = 0; // 选中的候选下标（candidates 序）
    std::vector<DispatchCut> cuts; // adopted 时的切点集；否则空
    DispatchCostEstimate cost; // 选中候选的静态代价（未选中时为零值）
    std::size_t considered = 0; // 过了硬约束、进入代价比较的候选数
    std::string reason; // 选择理由 / 空集理由（稳定文本）
    std::vector<std::string> rejected; // 未参与比较的最先失败条件（含原枚举的）
};

[[nodiscard]] inline Choice choose(const ExprGraph& g, const DispatchEnumeration& e)
{
    Choice out;
    out.rejected.reserve(e.rejected.size());
    for (const DispatchRejection& r : e.rejected)
        out.rejected.push_back(r.reason);

    const auto no_candidate_reason = [&out]() -> std::string
    {
        if (out.rejected.empty()) return "没有合法候选（枚举为空）";
        return "没有合法候选，最先失败条件：" + out.rejected.front();
    };

    if (g.nodes.empty())
    {
        out.reason = "空图没有候选（没有可切的依赖边）";
        return out;
    }
    if (e.candidates.empty())
    {
        out.reason = no_candidate_reason();
        return out;
    }

    // ① 硬约束 → ② 静态代价。两趟失败都只意味着"这个候选被拒"，不是函数失败，
    // 所以这里不用传播宏（EX_TRY 会把整张表一起带走）。
    struct Scored
    {
        std::size_t index = 0;
        DispatchCostEstimate cost;
        std::size_t cut_count = 0;
    };
    std::vector<Scored> scored;
    scored.reserve(e.candidates.size());
    for (std::size_t i = 0; i < e.candidates.size(); ++i)
    {
        const DispatchLegality legal = dispatch_actions_legal(g, e.candidates[i].actions);
        if (!legal.legal)
        {
            out.rejected.push_back("候选 " + std::to_string(i) + " 非法：" + legal.reason);
            continue;
        }
        exstl::Result<DispatchCostEstimate> est =
            estimate_dispatch_cost(g, e.candidates[i].actions);
        if (!est)
        {
            out.rejected.push_back("候选 " + std::to_string(i) + " 代价不可估：" +
                                   est.error().message);
            continue;
        }
        scored.push_back(Scored{i, std::move(*est), extra_cuts(g, e.candidates[i]).size()});
    }
    if (scored.empty())
    {
        out.reason = no_candidate_reason();
        return out;
    }
    out.considered = scored.size();

    // Pareto 前沿（四维、无权重）。相等代价的候选互不支配，全部留在前沿里。
    std::vector<std::size_t> front;
    front.reserve(scored.size());
    for (std::size_t i = 0; i < scored.size(); ++i)
    {
        bool dominated = false;
        for (std::size_t j = 0; j < scored.size() && !dominated; ++j)
            if (i != j && scored[j].cost.dominates(scored[i].cost)) dominated = true;
        if (!dominated) front.push_back(i);
    }
    EX_ASSERT_ALWAYS(!front.empty(), "切分选择：Pareto 偏序无环，前沿不可能为空");

    // ③ 前沿内全序最小：显式逐字段比较，不依赖 front 的填充顺序。
    const auto less = [&scored, &e](std::size_t a, std::size_t b) -> bool
    {
        const DispatchCostEstimate& ca = scored[a].cost;
        const DispatchCostEstimate& cb = scored[b].cost;
        if (ca.dispatch_count != cb.dispatch_count) return ca.dispatch_count < cb.dispatch_count;
        if (flow_bytes(ca) != flow_bytes(cb)) return flow_bytes(ca) < flow_bytes(cb);
        if (ca.total_instrs != cb.total_instrs) return ca.total_instrs < cb.total_instrs;
        if (io_bytes(ca) != io_bytes(cb)) return io_bytes(ca) < io_bytes(cb);
        if (scored[a].cut_count != scored[b].cut_count)
            return scored[a].cut_count < scored[b].cut_count;
        const DispatchCandidate& da = e.candidates[scored[a].index];
        const DispatchCandidate& db = e.candidates[scored[b].index];
        const int part = compare_partition(da.actions, db.actions);
        if (part != 0) return part < 0;
        if (da.kind != db.kind) return static_cast<int>(da.kind) < static_cast<int>(db.kind);
        if (da.cut.producer != db.cut.producer) return da.cut.producer < db.cut.producer;
        return da.cut.consumer < db.cut.consumer;
    };
    std::size_t best = front.front();
    for (const std::size_t k : front)
        if (less(k, best)) best = k;

    const Scored& pick = scored[best];
    out.candidate = pick.index;
    out.cost = pick.cost;
    std::vector<DispatchCut> pick_cuts = extra_cuts(g, e.candidates[pick.index]);

    // 不切基线 = 融合器的答案（整段融合候选）。
    const Scored* base = nullptr;
    for (const Scored& s : scored)
        if (e.candidates[s.index].kind == DispatchCandidateKind::WholeFusion)
        {
            base = &s;
            break;
        }
    if (base == nullptr)
    {
        // 没有不切基线可比：只能按全序取最小，理由里如实说明这不是证明。
        out.adopted = !pick_cuts.empty();
        out.cuts = std::move(pick_cuts);
        out.reason = "没有不切基线可比较，按静态代价全序取候选 " + std::to_string(pick.index) +
                     "（" + kind_name(e.candidates[pick.index].kind) + "）";
        return out;
    }
    if (pick.index == base->index || pick_cuts.empty())
    {
        out.reason = "不切基线在前沿且居全序最前（切分不能证明更少派发，保留原序）";
        return out;
    }
    if (pick.cost.dominates(base->cost))
    {
        out.adopted = true;
        out.cuts = std::move(pick_cuts);
        out.reason = "候选 " + std::to_string(pick.index) + "（" +
                     kind_name(e.candidates[pick.index].kind) + "）严格支配不切基线";
        return out;
    }
    out.reason = "前沿里的切分候选没有严格支配不切基线（收益方向未证明，保留原序）";
    return out;
}

} // namespace dispatch_split_detail

[[nodiscard]] inline std::vector<DispatchCut>
DispatchEnumeration::select_cuts(const ExprGraph& g, std::string* why) const
{
    const dispatch_split_detail::Choice c = dispatch_split_detail::choose(g, *this);
    if (why != nullptr) *why = c.reason;
    return c.cuts;
}

[[nodiscard]] inline std::string DispatchEnumeration::disclose(const ExprGraph& g) const
{
    const dispatch_split_detail::Choice c = dispatch_split_detail::choose(g, *this);
    std::string out;
    out += "[d04-split] nodes=" + std::to_string(g.nodes.size()) +
           " candidates=" + std::to_string(candidates.size()) +
           " considered=" + std::to_string(c.considered) +
           " rejected=" + std::to_string(c.rejected.size()) +
           " already-separate=" + std::to_string(already_separate.size()) +
           " duplicates=" + std::to_string(duplicate_tables) +
           " pick=" + std::to_string(c.candidate) + " kind=" +
           (candidates.empty()
                ? std::string("-")
                : std::string(dispatch_split_detail::kind_name(candidates[c.candidate].kind))) +
           " adopted=" + (c.adopted ? "1" : "0") +
           " dispatch=" + std::to_string(c.cost.dispatch_count) +
           " cuts=" + std::to_string(c.cuts.size()) + "\n";
    out += "[d04-split] why: " + c.reason + "\n";
    for (std::size_t i = 0; i < candidates.size(); ++i)
    {
        const DispatchCandidate& cd = candidates[i];
        std::string cut_txt = "-";
        if (cd.kind == DispatchCandidateKind::BoundaryCut)
            cut_txt = std::to_string(cd.cut.producer) + " -> " + std::to_string(cd.cut.consumer);
        out += "[d04-split] cand " + std::to_string(i) + ": " +
               dispatch_split_detail::kind_name(cd.kind) +
               " actions=" + std::to_string(cd.actions.size()) + " cut=" + cut_txt + "\n";
    }
    for (std::size_t i = 0; i < c.rejected.size(); ++i)
        out += "[d04-split] reject " + std::to_string(i) + ": " + c.rejected[i] + "\n";
    return out;
}

// ═══════════════════════════════════════════════════════════════════════════
//  P2-12 图级缓存跨 step 复用
//
//  训练每 step 的表达式结构高度重复（Layer 结构固定），但 `fuse_expr_graph`
//  每 step 都重跑：融合分析 + 拼接 canonicalize + validate。这属于训练热路径
//  上的纯 CPU 开销。为消除它，这里缓存"整图结构 key → 融合 kernel 计划"：
//    - key 覆盖所有影响融合决策的因素（节点 canonical key + 形状 + 拓扑），
//      同一结构必然产出同一 kernel 计划（确定性铁律 8 保证）。
//    - 计划只存结构（spec/shape/tail/members/输入来源），不存运行时张量；
//      命中后由 instantiate_plan 绑定当前图的 node_outputs 与外部输入。
//  不改变任何融合决策或计算，故不引入数值差异，不影响逐字节确定性。
// ═══════════════════════════════════════════════════════════════════════════

// 缓存的 kernel 计划（不含运行时张量）
struct FusedKernelPlan
{
    ExprSpec spec;             // 复合 spec（拼接形态）
    ExprSpec canon;            // P4：canonical 形态（运行期值随实例化重填）
    std::string spec_key;      // P4：canon 的结构 key（计划创建时算一次）
    std::vector<int> input_node;       // 每输入槽：来源节点 idx（>=0）或 -1（外部）
    std::vector<int> input_ext_node;   // 外部时：来源原图节点 idx
    std::vector<int> input_ext_slot;   // 外部时：来源节点输入槽 index
    std::size_t rows = 0, cols = 0;
    bool vector_out = false;
    Precision prec = Precision::F32;
    int tail = -1;
    std::vector<int> members;
    // #M1：fused views 的来源（命中时按当前图重取 views[].param/param2）
    std::vector<int> view_src_node;
    std::vector<std::uint8_t> view_src_slot;
};

// 整图结构 key（FNV-1a）：覆盖节点 spec 结构哈希、形状、vector_out、精度、依赖拓扑。
// P11：不再逐节点 `expr_spec_key`（那会每 step 每节点堆分配一个 16 位 hex 串）；
// 节点结构哈希在录制期（add_node）算好存进 ExprGraphNode，这里是纯数值混合。
// dst 分组簿记用 thread_local 容器 clear 复用（稳态零分配）。
// D04/E5：`selected_cuts` = 本帧**实际选中**的切点集。切分是计划的一部分（决定划分
// 与内存布局），因此它必须进键——否则换切分后命中会沿用上一版的划分，与"每次换
// 切分重做 D01"直接冲突。**空集一个字都不混** ⇒ 旧键逐字节不变（默认路径没有切点
// 选择器，恒传空集）。非空集先排序去重再混：切点的到达顺序（枚举序/拼接序）不是
// 身份，同一集合换个到达顺序不得分裂计划缓存。
[[nodiscard]] inline std::uint64_t graph_cache_key(const ExprGraph& g,
                                                   std::span<const DispatchCut> selected_cuts = {})
{
    constexpr std::uint64_t kFnvOffset = 14695981039346656037ull;
    constexpr std::uint64_t kFnvPrime = 1099511628211ull;
    std::uint64_t h = kFnvOffset;
    const auto mix_u64 = [&](std::uint64_t v)
    {
        for (int b = 0; b < 8; ++b)
        {
            h ^= static_cast<std::uint8_t>(v >> (8 * b));
            h *= kFnvPrime;
        }
    };
    mix_u64(static_cast<std::uint64_t>(g.nodes.size()));
    if (g.saves_outputs()) mix_u64(0x5341564500000000ull | static_cast<std::uint64_t>(g.saved_mode));
    // RV-03：写目标按**共享结构**进 key —— 同 dst 的节点归同一个组号（按首次出现
    // 顺序编号 1,2,…；0 = 新占位存储）。直接用指针值会让"每步新建的目标张量"
    // （Muon 的临时累加器等）每步产生新 key，白白丢掉 P2-12 的图级计划缓存。
    static thread_local std::unordered_map<std::uintptr_t, int> dst_group;
    dst_group.clear();
    for (const auto& n : g.nodes)
    {
        mix_u64(static_cast<std::uint64_t>(n.rows));
        mix_u64(static_cast<std::uint64_t>(n.cols));
        mix_u64(n.vector_out ? 1ull : 0ull);
        mix_u64(static_cast<std::uint64_t>(n.prec));
        // RV-03：融合决策（是否因顺序隐患拆分 kernel）依赖"哪些节点写同一目标"，
        // 遗漏会让"结构相同但写目标共享关系不同"的图错误命中缓存的合并计划。
        {
            int grp = 0;
            if (n.dst_id != 0)
            {
                const auto [it, inserted] =
                    dst_group.emplace(n.dst_id, static_cast<int>(dst_group.size()) + 1);
                (void)inserted;
                grp = it->second;
            }
            mix_u64(static_cast<std::uint64_t>(grp));
        }
        mix_u64(n.spec_hash);   // P11：录制期已算好的结构哈希（替代 expr_spec_key 字符串）
        // #M1：const 值也必须进 key。canonicalize 里 consts 池要经"相等值去重 +
        // 按首次引用紧凑"，**池布局依赖值本身** → 命中时无法按下标回填值；
        // 而 consts 是每结构的固定字面量（RParam 才是每步变的），进 key 不损失
        // 训练热路径的命中率（每层一份计划）。
        mix_u64(static_cast<std::uint64_t>(n.spec.consts.size()));
        for (const Scalar c : n.spec.consts)
        {
            std::uint32_t bits = 0;
            static_assert(sizeof(Scalar) == sizeof(bits), "Scalar 需为 32 位");
            std::memcpy(&bits, &c, sizeof(bits));
            mix_u64(bits);
        }
        mix_u64(static_cast<std::uint64_t>(n.dep_of_input.size()));
        for (const int d : n.dep_of_input)
            mix_u64(static_cast<std::uint64_t>(d));
    }
    // E5：切点集排在节点混流**之后** —— 空集这条路径一个字节都不动，已有键全部保持原值。
    if (!selected_cuts.empty())
    {
        // thread_local 复用：接入选择器后这是每图每步的路径，稳态不再分配。
        static thread_local std::vector<DispatchCut> canon;
        canon.assign(selected_cuts.begin(), selected_cuts.end());
        std::sort(canon.begin(), canon.end());
        canon.erase(std::unique(canon.begin(), canon.end()), canon.end());
        // 标签 + 条数：与"空集（上面直接跳过、不混任何东西）"区分开，且条数不同必不同。
        mix_u64(0x4355545300000000ull | static_cast<std::uint64_t>(canon.size()));
        for (const DispatchCut& c : canon)
        {
            mix_u64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.producer)));
            mix_u64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.consumer)));
        }
    }
    return h;
}

// ── 引擎侧取"本帧选中切点集"的唯一入口（D04/E5 的消费端）──────────────────
// 选择是**结构**的纯函数（DispatchEnumeration::select_cuts），所以按不含切分的
// 结构键记忆化一层就够：命中只花一次结构键 + 一次查找；未命中才跑候选枚举（枚举
// 成本 = 每条依赖边一趟融合，见 enumerate_dispatch_candidates 头注）。
// 与 graph_plan_cache / canon_key_memo 同口径：thread_local、超限清空、**按值
// 返回**（清空会让容器内引用失效；一次小向量拷贝远小于一次枚举）。空图直接返回
// 空集，连结构键都不算。
//
// 已知副作用（登记，不是缺陷）：未命中时的 e+2 趟融合会走 fuse_expr_graph 的
// NN_IRC_TRACE 打印，于是在 trace 会话里能看到"从未成为派发"的融合决策行。发生
// 频率 = 每个新结构一次（记忆化后不再出现）。
inline constexpr std::size_t DISPATCH_CUT_MEMO_MAX = 512;

[[nodiscard]] inline std::vector<DispatchCut> selected_dispatch_cuts(const ExprGraph& g)
{
    if (g.nodes.empty()) return {};
    static thread_local std::unordered_map<std::uint64_t, std::vector<DispatchCut>> memo;
    const std::uint64_t base = graph_cache_key(g);
    const auto it = memo.find(base);
    if (it != memo.end()) return it->second;
    std::vector<DispatchCut> cuts = enumerate_dispatch_candidates(g).select_cuts(g);
    if (memo.size() >= DISPATCH_CUT_MEMO_MAX) memo.clear(); // 同 graph_plan_cache 口径
    memo.emplace(base, cuts);
    return cuts;
}

// 从 fused kernel 提取计划（不含运行时张量）。
[[nodiscard]] inline FusedKernelPlan plan_from_kernel(const FusedKernel& k)
{
    FusedKernelPlan p;
    p.spec = k.spec;
    // P4：canonical 形态 + 结构 key 在这里算**一次**并随计划缓存。
    // fold spec 的 canonicalize 是恒等（原样保留），与 run_graph_kernel_into_
    // 的选路同源；p2 复合 spec 的 key 必须建立在 canonical 形态上（与运行期
    // 一致）。运行期 rparams 值不进 key，实例化时替换为当前值。
    p.canon = k.spec.fold ? k.spec : nn::canonicalize_expr_spec(k.spec);
    p.spec_key = nn::expr_spec_key(p.canon);
    p.rows = k.rows;
    p.cols = k.cols;
    p.vector_out = k.vector_out;
    p.prec = k.prec;
    p.tail = k.tail;
    p.members = k.members;
    p.view_src_node = k.view_src_node;
    p.view_src_slot = k.view_src_slot;
    p.input_node.reserve(k.inputs.size());
    p.input_ext_node.reserve(k.inputs.size());
    p.input_ext_slot.reserve(k.inputs.size());
    for (const auto& in : k.inputs)
    {
        p.input_node.push_back(in.node);
        p.input_ext_node.push_back(in.ext_node);
        p.input_ext_slot.push_back(in.ext_slot);
    }
    return p;
}

// 从计划实例化 kernel，绑定当前图的运行时张量（node 输出 / 外部输入）。
// P11：原位填充既有 kernel（`k` 的向量容量跨 step 复用，命中路径不再每
// kernel 重新分配）。`k` 的旧内容被覆盖，容量保留。
inline void instantiate_plan_into(const FusedKernelPlan& p, const ExprGraph& g, FusedKernel& k)
{
    k.spec = p.spec;
    k.canon = p.canon;          // P4：canonical 形态复用（不重新 canonicalize）
    k.spec_key = p.spec_key;    // P4：结构 key 复用（不重新格式化）
    k.rows = p.rows;
    k.cols = p.cols;
    k.vector_out = p.vector_out;
    k.prec = p.prec;
    k.tail = p.tail;
    k.members = p.members;
    k.inputs.resize(p.input_node.size());
    for (std::size_t i = 0; i < p.input_node.size(); ++i)
    {
        FusedKernelInput& in = k.inputs[i];
        in.node = p.input_node[i];
        if (in.node < 0)
        {
            in.ext_node = p.input_ext_node[i];
            in.ext_slot = p.input_ext_slot[i];
            in.external = (in.ext_node >= 0 && in.ext_slot >= 0)
                              ? g.nodes[static_cast<std::size_t>(in.ext_node)]
                                    .input_tensors[static_cast<std::size_t>(in.ext_slot)]
                              : Tensor{};
        }
        else
        {
            in.ext_node = -1;
            in.ext_slot = -1;
            in.external = Tensor{};
        }
    }
    // ⚠ rparams 是**每步变化的运行时值**（Adam 的 inv_bc1/inv_bc2 等）：
    // 计划缓存只复用结构，值必须按成员序从当前图节点重拼（拼接规则 =
    // 成员序各池顺序追加，与 fuse 侧 concat 同源；canonicalize 对 rparams
    // 原样透传、顺序稳定）。否则缓存命中的 kernel 永远用第 1 步的超参
    // （P2 实测：GPU 字节锚偏移的真凶）。
    k.spec.rparams.clear();
    for (const int m : k.members)
    {
        const auto& nd = g.nodes[static_cast<std::size_t>(m)];
        k.spec.rparams.insert(k.spec.rparams.end(), nd.spec.rparams.begin(), nd.spec.rparams.end());
    }
    // P4：canonical 形态共用同一份当前 rparams（结构相同、只是值随步变）。
    k.canon.rparams = k.spec.rparams;

    // ── #M1：其余**运行期值**同样必须按当前图重推导 ──────────────────────
    // 图 key 只覆盖结构（节点结构哈希 + 形状 + 精度 + 依赖拓扑），而
    // `expr_spec_struct_hash`/`expr_spec_key` 明确把下列字段排除在结构外：
    //   · `views[].param/param2`（RowMod 的 d_k、RowAccess 的 mod/offset、
    //     HeadGroup 的 n_rep、Transpose 的行距、GroupedReduce 的 R …）；
    //   · 顶层 `matmul->k/batch/transA/transB`；
    //   · `fold->k` 与 fold 内 `matmul->k/batch`。
    // 沿用首次建计划的值 = 同结构不同 K/不同形状静默用错参数（K 更大时
    // GPU 越界读）。const 值不在此列：池布局经 dedupe/renumber 后依赖值
    // 本身、无法按下标回填，已改为进 graph_cache_key（见那里）。
    for (std::size_t i = 0; i < p.view_src_node.size() && i < k.spec.views.size(); ++i)
    {
        const std::size_t sn = static_cast<std::size_t>(p.view_src_node[i]);
        const std::size_t slot = p.view_src_slot[i];
        if (sn >= g.nodes.size()) continue;
        const auto& src_views = g.nodes[sn].spec.views;
        if (slot < src_views.size()) k.spec.views[i] = src_views[slot];
    }
    if (!k.members.empty())
    {
        // matmul 段恒在链首成员（融合只允许 matmul 位于头部）；fold kernel
        // 不参与融合（恒单成员），两者都取首成员的当前值。
        const auto& head = g.nodes[static_cast<std::size_t>(k.members.front())].spec;
        if (k.spec.matmul && head.matmul) k.spec.matmul = head.matmul;
        if (k.spec.fold && head.fold)
        {
            k.spec.fold->k = head.fold->k;
            if (k.spec.fold->matmul && head.fold->matmul)
            {
                k.spec.fold->matmul->k = head.fold->matmul->k;
                k.spec.fold->matmul->batch = head.fold->matmul->batch;
            }
        }
    }
    // P4：canonical 形态与 spec 结构同构（canonicalize 不改 views/matmul/fold
    // 的顺序与个数），逐字段同源刷新 —— 批量组键 `batch_group_key_` 读的是
    // canon 的 vp/consts/rparams，漏刷新会把"结构同、运行期值不同"的批并错。
    k.canon.views.resize(k.spec.views.size());
    std::copy(k.spec.views.begin(), k.spec.views.end(), k.canon.views.begin());
    k.canon.matmul = k.spec.matmul;
    if (k.canon.fold && k.spec.fold)
    {
        k.canon.fold->k = k.spec.fold->k;
        if (k.canon.fold->matmul && k.spec.fold->matmul)
        {
            k.canon.fold->matmul->k = k.spec.fold->matmul->k;
            k.canon.fold->matmul->batch = k.spec.fold->matmul->batch;
        }
    }
}

[[nodiscard]] inline FusedKernel instantiate_plan(const FusedKernelPlan& p, const ExprGraph& g)
{
    FusedKernel k;
    instantiate_plan_into(p, g, k);
    return k;
}

// ── 图级缓存容器（thread_local，与录制图同线程隔离，D3 一致） ──────────
// 容量受限：结构种类（每 Layer 一种图结构）通常很少，但防御性地设上限，
// 超限清空（等价于重建缓存，不影响正确性）。
namespace fused
{

[[nodiscard]] inline std::unordered_map<std::uint64_t, std::vector<FusedKernelPlan>>&
graph_plan_cache()
{
    static thread_local std::unordered_map<std::uint64_t, std::vector<FusedKernelPlan>> c;
    return c;
}
inline constexpr std::size_t GRAPH_PLAN_CACHE_MAX = 512;

} // namespace fused

// ── #P4 残余：直派路径 canonical spec + 结构 key 备忘录 ────────────────────
// 图计划缓存（上文）只覆盖 execute_fused_graph；直派路径（eval_expr /
// eval_expr_into / eval_expr_reduce / eval_expr_multi_into / 降级派发的
// run_graph_kernel_into_ 无 hint 分支 / composite_kernel_available_）每次
// 调用仍 canonicalize（5 道 pass + CSE 哈希表 + 多次 ExprSpec 物化）+
// expr_spec_key（FNV + snprintf + 堆分配）。本备忘录把 raw spec →
// {canonical spec, 结构 key} 按 thread_local 缓存（与 graph_plan_cache 同
// 口径：同线程隔离、超限清空、纯性能层）。
//
// 正确性不变量（回归：expr_graph_test::test_canon_key_memo）：
//   · 查找键 = expr_spec_struct_hash（字段口径镜像 expr_spec_key，见其头注）
//     **再混入 const 值位型**——与 graph_cache_key 的 #M1 同因：常量池经
//     dedupe/常量折叠后布局依赖值本身，结构同而 const 值不同的 spec 绝不
//     能合并（否则命中后静默用错常量池）。
//   · 命中 ⇒ 返回值与 `canonicalize_expr_spec(raw)` /
//     `expr_spec_key(canonical)` **逐字节相同**：canonicalize 的输出是
//     (结构, const 值) 的纯函数；其余字段（views / matmul / rparams）逐
//     pass 原样透传——由返回前按当前 raw 刷新保证（与 instantiate_plan_into
//     的运行期值重填同一教义；这些刷新字段全部不进 expr_spec_key，故缓存
//     的 key 刷新后依然一致）。
//   · **不改任何 key 值**：缓存的 key 一律来自 expr_spec_key(canon)；查找
//     键只是进程内缓存索引，不是 shader 身份（shader 身份仍由 expr_spec_key
//     字符串承担）。折叠为 raw 的恒等（fold 段不参与 IR-A/B）。
//   · fold spec：直派路径本就跳过 canonicalize（恒等）、只差一个
//     expr_spec_key——查找键成本 ≈ key 成本，备忘录无净收益 → 按恒等返回、
//     不进缓存（调用方对 fold 走 raw + expr_spec_key 原路径）。
// 返回**按值拷贝**：超限清空会使引用失效；一次向量拷贝远小于 5 道 pass + CSE。
struct CanonKey
{
    ExprSpec canon;
    std::string key;
};

namespace fused
{

[[nodiscard]] inline std::unordered_map<std::uint64_t, CanonKey>& canon_key_memo()
{
    static thread_local std::unordered_map<std::uint64_t, CanonKey> c;
    return c;
}
inline constexpr std::size_t CANON_KEY_MEMO_MAX = 512;

} // namespace fused

// 查找键：结构哈希（镜像 expr_spec_key 口径）+ const 值位型混入。
// 指纹域 = canonicalize 的全部纯函数输入（结构 + const 值；views/matmul/
// rparams 为透传字段、命中时按 raw 刷新，不进索引）。
[[nodiscard]] inline std::uint64_t canon_key_memo_index(const ExprSpec& raw) noexcept
{
    std::uint64_t h = expr_spec_struct_hash(raw);   // FNV-1a 64 终值
    constexpr std::uint64_t kFnvPrime = 1099511628211ull;
    const auto mix_u64 = [&h](std::uint64_t v)
    {
        for (int b = 0; b < 8; ++b)
        {
            h ^= static_cast<std::uint8_t>(v >> (8 * b));
            h *= kFnvPrime;
        }
    };
    // struct_hash 已混入 consts **个数**（长度定界）→ 此处逐值定宽混入
    // 不会与"值拼接"歧义（同 graph_cache_key 对 const 的处理）。
    for (const Scalar c : raw.consts)
    {
        std::uint32_t bits = 0;
        static_assert(sizeof(Scalar) == sizeof(bits), "Scalar 需为 32 位");
        std::memcpy(&bits, &c, sizeof(bits));
        mix_u64(bits);
    }
    return h;
}

// 备忘录查询：命中返回缓存 {canon, key} + 按 raw 刷新透传字段；未命中现算
// （canonicalize + expr_spec_key）并回填。与两步原调用逐字等价。
[[nodiscard]] inline CanonKey canonicalize_with_key(const ExprSpec& raw)
{
    CanonKey out;
    if (raw.fold)
    {
        // fold：canonicalize 恒等（expr_opt 入口 early-return）；见头注——
        // 不进缓存（查找键成本 ≈ expr_spec_key 成本，无净收益）。
        out.canon = raw;
        out.key = expr_spec_key(raw);
        return out;
    }
    auto& memo = fused::canon_key_memo();
    const std::uint64_t idx = canon_key_memo_index(raw);
    const auto it = memo.find(idx);
    if (it != memo.end())
    {
        out.canon = it->second.canon;
        out.key = it->second.key;
        // 透传字段按当前 raw 刷新（canonicalize 逐 pass 原样透传；全部不进
        // expr_spec_key → 刷新不改 key，与 instantiate_plan_into 同款）。
        out.canon.rparams = raw.rparams;
        out.canon.views = raw.views;
        out.canon.matmul = raw.matmul;
        return out;
    }
    out.canon = canonicalize_expr_spec(raw);
    out.key = expr_spec_key(out.canon);
    if (memo.size() >= fused::CANON_KEY_MEMO_MAX) memo.clear();   // 同 graph_plan_cache 口径
    memo.emplace(idx, out);   // miss 冷路径：一次拷贝可接受
    return out;
}

} // namespace nn
