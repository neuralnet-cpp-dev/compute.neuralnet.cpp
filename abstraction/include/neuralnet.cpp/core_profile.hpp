// ─────────────────────────────────────────────────────────────────────────────
//  core_profile.hpp — 训练 step 剖析器（host 侧聚合计时 + Chrome trace 输出）
//
//  目的：回答"一个训练 step 里各阶段/各原语的开销构成、GPU 利用率是多少"，
//  让性能优化方向由数据决定而不是猜。剖析器本身**不进入任何计算路径**：
//
//  · 默认关闭（零开销：构造体只读一个 bool，不调时钟）；
//  · `NN_PROFILE=1` 开启聚合计时，进程结束前由入口程序调 `nn::prof::dump()`
//    打表（stage 表 = 各阶段墙钟构成、op 表 = 各原语净归属、GPU 表 = 设备侧
//    kernel 时间与 busy%、per-key 表 = 逐 shader key 的设备耗时细分）；
//  · `NN_PROFILE_TRACE=<path>` 额外记录逐事件时间轴，`dump()` 时写 Chrome
//    trace JSON（chrome://tracing / Perfetto 直接打开）。
//
//  计时语义（帧栈实现，见 Frame 注释）：
//  · 每个计时点 = 一"帧"，停止时算 inclusive（自身墙钟）与 exclusive
//    （inclusive − 直接子帧 inclusive 之和，即净归属时间）；
//  · stage 表打 inclusive（阶段占 step 墙钟多少），op 表打 exclusive
//    （原语净归属，跨线程求和 ≤ 墙钟，不重复计数）；
//  · op 的归属 stage = 停止时所在线程的**最内层** stage 帧（stage::op 两级聚合）。
//
//  线程模型：计时帧栈是 thread_local（parallel_for 工作线程各自独立），聚合表
//  由互斥锁保护（算子粒度调用，锁开销 ~30ns，相对算子耗时可忽略）。
//
//  设备侧（Vulkan timestamp query）不在本文件实现：后端把逐 kernel 耗时经
//  `device_add()` 回填，报告统一由 `dump()` 输出。
//
//  命名约束：所有 name/stage 参数必须是**字符串字面量或静态存储**——聚合表
//  以 string_view 引用其地址作为 key，不拷贝（传临时 std::string 会悬垂）。
//
//  确定性：纯观测，不改任何计算结果/字节锚（铁律 #8）；关闭时编译产物不含
//  任何时钟调用路径。
// ─────────────────────────────────────────────────────────────────────────────
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core_env.hpp"   // RV-09：环境变量读取唯一入口

// ── 跨模块挂钩的平台依赖 ───────────────────────────────────────────────────
// attach_host_to_modules() 需要在**每个加载了本头的模块**里按已加载模块名
// 取引擎导出（GetProcAddress / dlopen RTLD_NOLOAD）。NOMINMAX 必须先于
// windows.h——本头被 compute_engine.hpp 广泛引入，min/max 宏会炸后续 TU 的
// std::min/std::max（主仓此前无任何 TU 引入 windows.h，此处是唯一入口）。
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace nn::prof
{

// ── 环境变量（沿用 NN_MEM_STATS / NN_PREC_TRACE 的门控惯例）────────────────
//   NN_PROFILE=1              开启 host + 设备侧聚合计时
//   NN_PROFILE_TRACE=<path>   额外写 Chrome trace JSON 到 <path>（隐含开启）
//   NN_PROFILE_EVERY=<n>      每 n 次 dump() 打一次阶段表（默认 0 = 仅显式 dump）

// ── 全局开关（静态初始化期读环境变量，进程内恒定）─────────────────────────
namespace detail
{
// Windows Clang 多个 BMI 导入同一动态初始化的 inline string 时会重复登记析构。
// 由函数局部静态量持有字符串，一次初始化，长路径的堆存储也只释放一次。
[[nodiscard]] inline const std::string& trace_path()
{
    static const std::string path = ::exstl::env::str("NN_PROFILE_TRACE");
    return path;
}
} // namespace detail
inline const std::string& g_trace_path = detail::trace_path();
// 各 BMI 的动态初始化顺序不确定，初始化开关时直接取局部静态量。
inline const bool g_enabled = ::exstl::env::flag("NN_PROFILE") || !detail::trace_path().empty();

[[nodiscard]] inline bool enabled() noexcept
{ return g_enabled; }

// 逐事件时间轴是否在记录（= 设了 NN_PROFILE_TRACE）。结构化阶段事件只在此时
// 才值得格式化字段（CLI 等不能吃宏的消费方用本谓词 + EventBody + event()）。
[[nodiscard]] inline bool tracing() noexcept
{ return g_enabled && !g_trace_path.empty(); }

// ── 聚合桶 ──────────────────────────────────────────────────────────────────
struct Bucket
{
    std::uint64_t calls = 0;
    std::uint64_t incl_ns = 0;   // inclusive 总耗时（阶段墙钟）
    std::uint64_t excl_ns = 0;   // exclusive 总耗时（净归属，跨行可加总）
    std::uint64_t max_ns = 0;    // 单次 inclusive 最大值
};

// 设备侧桶（GPU kernel：无嵌套，inclusive == exclusive）
struct DeviceBucket
{
    std::uint64_t calls = 0;
    std::uint64_t total_ns = 0;
    std::uint64_t max_ns = 0;
};

namespace detail
{

// key = 字符串字面量地址（见文件头"命名约束"）
using StageMap = std::unordered_map<std::string_view, std::unordered_map<std::string_view, Bucket>>;

// Chrome trace 逐事件（仅 NN_PROFILE_TRACE 时记录）
//   args 非空 = "即时事件"（ph="i"，无时长），承载结构化诊断字段（见 EventBody）。
//   普通计时事件的 args 为空串，序列化口径与以前逐字相同。
struct Event
{
    const char* name = "";
    const char* cat = "";
    std::uint64_t ts_us = 0;
    std::uint64_t dur_us = 0;
    std::uint32_t tid = 0;
    std::string args;

    Event() = default;
    Event(const char* n, const char* c, std::uint64_t ts, std::uint64_t d, std::uint32_t t)
        : name(n), cat(c), ts_us(ts), dur_us(d), tid(t)
    {
    }
    Event(const char* n, const char* c, std::uint64_t ts, std::uint32_t t, std::string a)
        : name(n), cat(c), ts_us(ts), dur_us(0), tid(t), args(std::move(a))
    {
    }
};

struct State
{
    std::mutex mu;
    StageMap stages; // stage → op → 桶（op=="" = stage 本身）
    std::unordered_map<std::string_view, DeviceBucket> device;
    // per-key 归因（"shader_key@label@stage" → 桶）：device 表按 label 聚合后
    // 看不出 fused@fwd.blk 这类大桶由哪些结构贡献——此表把逐 dispatch 的
    // 运行期 shader key（expr_spec_key[#x/#b/#f] 或原语变体名）细分进去。
    // 只增不改：device 表口径不变（两表可对账：device_keys 合计 ≤ device 合计）。
    std::unordered_map<std::string_view, DeviceBucket> device_keys;
    std::vector<Event> trace;
};

// ── 计时帧栈的帧类型 ────────────────────────────────────────────────────────
//   push 时记 start；stop 时 dur = now − start，把 dur 计入父帧 child_ns，
//   自身 exclusive = dur − child_ns。嵌套调用（如 dsl::compute 内部过引擎
//   入口）天然不重复计数。
struct Frame
{
    const char* stage; // 静态字符串；op 帧沿用最内层 stage
    const char* op; // nullptr = 纯 stage 帧
    std::uint64_t start_ns;
    std::uint64_t child_ns;
};

// ── 跨模块聚合挂钩（Windows DLL / ELF .so 状态分裂修复）────────────────────
// state()/stack() 的 static/thread_local 在 PE 上**每模块各一份**：引擎 .so
// 侧的 device_add / 嵌套 Op 写进自己的 State，主程序退出时 dump 只见宿主侧
// → 设备表恒空、DLL 侧计数全部丢失（2026-11-12 基准 §4.2 的根因；与
// C1-调查④「Windows/DLL TLS 独立」同类——方案 A 只修了录制状态，剖析器未修）。
// 协议：首个启用剖析的模块把自己的 state()/stack() **路由访问器**注册给其它
// 已加载模块（按模块名 GetProcAddress/dlsym 取引擎导出 nn_prof_set_hooks，
// 不经链接器——两引擎同名导出不会撞 import 符号）；被注册模块此后全部读写
// 宿主的同一份状态与帧栈（同线程内跨模块帧嵌套天然正确）。链式注册也能
// 收敛到宿主：注册的是**路由**访问器（层层转发），宿主自身永不被注册，
// 不会自指递归。
using StateFn = State& (*)();
using StackFn = std::vector<Frame>& (*)();

inline StateFn& host_state_fn() noexcept
{
    static StateFn f = nullptr;
    return f;
}
inline StackFn& host_stack_fn() noexcept
{
    static StackFn f = nullptr;
    return f;
}

inline State& own_state()
{
    static State s;
    return s;
}
inline std::vector<Frame>& own_stack()
{
    thread_local std::vector<Frame> st;
    return st;
}

// 引擎 SO 导出面的实现（extern "C" nn_prof_set_hooks 定义在
// cpu_engine_so.cpp / gpu_engine_so.cpp，宿主按模块句柄取址调用）。
inline void set_host_hooks(void* state_fn, void* stack_fn) noexcept
{
    host_state_fn() = reinterpret_cast<StateFn>(state_fn);
    host_stack_fn() = reinterpret_cast<StackFn>(stack_fn);
}

// 本模块首触时把**本模块的路由访问器**注册给其它已加载模块（幂等一次）。
inline void attach_host_to_modules() noexcept;
inline void attach_once() noexcept
{
    static std::once_flag once;
    std::call_once(once, [] { attach_host_to_modules(); });
}

inline State& state()
{
    attach_once();
    StateFn f = host_state_fn();
    return f != nullptr ? f() : own_state();
}

inline std::vector<Frame>& stack()
{
    attach_once();
    StackFn f = host_stack_fn();
    return f != nullptr ? f() : own_stack();
}

inline void attach_host_to_modules() noexcept
{
#ifdef _WIN32
    // 本模块句柄（按本函数地址识别 → 跳过自注册；UNCHANGED_REFCOUNT 防泄漏）
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&attach_host_to_modules), &self);
    using SetFn = void (*)(void*, void*);
    const wchar_t* names[] = {L"nn-cpu.dll", L"nn-gpu.dll"};
    for (const wchar_t* name : names)
    {
        HMODULE h = GetModuleHandleW(name);
        if (h == nullptr || h == self) continue;
        auto fn = reinterpret_cast<SetFn>(GetProcAddress(h, "nn_prof_set_hooks"));
        if (fn != nullptr)
            fn(reinterpret_cast<void*>(&state), reinterpret_cast<void*>(&stack));
    }
#else
    ::Dl_info self_info{};
    void* self = nullptr;
    if (::dladdr(reinterpret_cast<void*>(&attach_host_to_modules), &self_info) != 0)
        self = self_info.dli_fbase;
    using SetFn = void (*)(void*, void*);
    const char* names[] = {"libnn-cpu.so", "libnn-gpu.so"};
    for (const char* name : names)
    {
        void* h = ::dlopen(name, RTLD_NOW | RTLD_NOLOAD);
        if (h == nullptr) continue;
        auto fn = reinterpret_cast<SetFn>(::dlsym(h, "nn_prof_set_hooks"));
        ::Dl_info fn_info{};
        if (fn != nullptr && ::dladdr(reinterpret_cast<void*>(fn), &fn_info) != 0 &&
            fn_info.dli_fbase != self)
        {
            fn(reinterpret_cast<void*>(&state), reinterpret_cast<void*>(&stack));
        }
        ::dlclose(h);
    }
#endif
}

[[nodiscard]] inline std::uint64_t now_ns() noexcept
{
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

inline void accumulate(const char* stage, const char* op, std::uint64_t incl_ns,
                       std::uint64_t excl_ns)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    Bucket& b = s.stages[stage][op != nullptr ? std::string_view(op) : std::string_view()];
    ++b.calls;
    b.incl_ns += incl_ns;
    b.excl_ns += excl_ns;
    if (incl_ns > b.max_ns) b.max_ns = incl_ns;
}

// ── Chrome trace ────────────────────────────────────────────────────────────
inline std::uint32_t current_tid() noexcept
{
    thread_local const std::uint32_t hashed =
        static_cast<std::uint32_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    return hashed;
}

inline void trace_event(const char* name, const char* cat, std::uint64_t ts_us,
                        std::uint64_t dur_us)
{
    if (g_trace_path.empty()) return;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.trace.push_back(Event{name, cat, ts_us, dur_us, current_tid()});
}

} // namespace detail

// ── 动态名驻留（层号等非字面量名）──────────────────────────────────────────
//   返回 "prefix#idx" 的稳定 const char*（首次生成后驻留，之后零分配）；
//   供 Scope/Op 使用动态名的场景（如 Model 逐层归因）。有锁，仅每层每步一次。
[[nodiscard]] inline const char* interned(const char* prefix, std::size_t idx)
{
    static std::mutex mu;
    static std::deque<std::string> pool; // 地址稳定
    static std::unordered_map<std::string, const char*> seen;
    std::string key = std::string(prefix) + "#" + std::to_string(idx);
    std::lock_guard<std::mutex> lock(mu);
    auto it = seen.find(key);
    if (it != seen.end()) return it->second;
    pool.push_back(std::move(key));
    const char* p = pool.back().c_str();
    seen.emplace(pool.back(), p);
    return p;
}

// ── 设备侧归因：录制期 stage 取值 + "label@stage" 驻留 ─────────────────────
//   timestamp 在 fence 之后 resolve，彼时 scope 栈已出栈——dispatch 录制期
//   （vkCmdDispatch 前）必须先把当前 stage 抓下来并驻留，device_add 才能把
//   设备 kernel 时间归到 step 阶段（fwd.blk#0 / optimizer / …），与 host 侧
//   阶段表同维度对账。仅剖析开启时被调用（调用点在 ts_enabled_ 分支内）。
[[nodiscard]] inline const char* current_stage() noexcept
{
    if (!g_enabled) return "";
    const auto& st = detail::stack();
    return (st.empty() || st.back().stage == nullptr) ? "" : st.back().stage;
}

[[nodiscard]] inline const char* interned_pair(const char* a, const char* b)
{
    static std::mutex mu;
    static std::deque<std::string> pool; // 地址稳定
    static std::unordered_map<std::string, const char*> seen;
    std::string key = std::string(a) + "@" + b;
    std::lock_guard<std::mutex> lock(mu);
    auto it = seen.find(key);
    if (it != seen.end()) return it->second;
    pool.push_back(std::move(key));
    const char* p = pool.back().c_str();
    seen.emplace(pool.back(), p);
    return p;
}

// ── 设备侧 per-key 归因：detail@label@stage 驻留 ───────────────────────────
//   detail = 运行期 shader key（expr_spec_key 及 #x/#b/#f 变体后缀）或原语
//   变体名（tiled/gemv/fine…）——都是 dispatch 时才确定的运行期字符串，
//   必须拷进稳定池才能当聚合表 key（见文件头"命名约束"）。suffix 单列是为了
//   让调用点零分配传细 tile 变体（detail=shader_name、suffix="#f"）。
//   产出 "detail[suffix]@label[@stage]"；仅剖析开启时被调用。
[[nodiscard]] inline const char* interned_detail(std::string_view detail, const char* suffix,
                                                 const char* label, const char* stage)
{
    static std::mutex mu;
    static std::deque<std::string> pool; // 地址稳定
    static std::unordered_map<std::string, const char*> seen;
    std::string key(detail);
    if (suffix != nullptr && suffix[0] != '\0') key += suffix;
    key += '@';
    key += label;
    if (stage != nullptr && stage[0] != '\0')
    {
        key += '@';
        key += stage;
    }
    std::lock_guard<std::mutex> lock(mu);
    auto it = seen.find(key);
    if (it != seen.end()) return it->second;
    pool.push_back(std::move(key));
    const char* p = pool.back().c_str();
    seen.emplace(pool.back(), p);
    return p;
}

// ── RAII 计时器 ─────────────────────────────────────────────────────────────

namespace detail
{

// 收掉栈顶帧并记账（Scope::stop 与 Phase::stop 共用）。
// 幂等契约：name != nullptr 表示"本句柄仍持有一个未结束的段"；收口后置空
// （经引用）→ 再次调用（析构后再显式 stop）直接返回。
inline void close_frame(const char*& name) noexcept
{
    if (!g_enabled || name == nullptr) return;
    name = nullptr;
    auto& st = stack();
    const Frame f = st.back();
    st.pop_back();
    const std::uint64_t end = now_ns();
    const std::uint64_t dur = end - f.start_ns;
    const std::uint64_t excl = dur >= f.child_ns ? dur - f.child_ns : 0;
    if (!st.empty()) st.back().child_ns += dur;
    accumulate(f.stage, nullptr, dur, excl);
    trace_event(f.stage, "stage", f.start_ns / 1000, dur / 1000);
}

} // namespace detail

// Scope：阶段/层级计时（forward / backward / L3 …），name 必须静态存储。
// 析构自动停止；跨语句的大区域可用同名变量 + 显式 stop()（幂等）划分
// 连续阶段（训练 step 里各阶段共享局部变量、不能用花括号块隔开）。
class Scope
{
public:
    explicit Scope(const char* name) noexcept
    {
        if (!g_enabled) return;
        start_ = detail::now_ns();
        name_ = name;
        detail::stack().push_back(detail::Frame{name, nullptr, start_, 0});
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() { stop(); }

    void stop() noexcept { detail::close_frame(name_); }

private:
    const char* name_ = nullptr;
    std::uint64_t start_ = 0;
};

// Phase：可重启的连续阶段句柄——start() 自动收掉上一段，供"各阶段共享局部
// 变量、不能用花括号块隔开"的大区域（训练 step 的 data/forward/backward/…）
// 划分连续阶段。析构自动收口。
class Phase
{
public:
    Phase() noexcept = default;
    Phase(const Phase&) = delete;
    Phase& operator=(const Phase&) = delete;
    ~Phase() { stop(); }

    void start(const char* name)
    {
        stop();
        if (!g_enabled) return;
        start_ = detail::now_ns();
        name_ = name;
        detail::stack().push_back(detail::Frame{name, nullptr, start_, 0});
    }
    void stop() { detail::close_frame(name_); }

private:
    // ⚠ 不用 `std::optional<Scope>`：GCC 15 的 -Wmaybe-uninitialized 会在
    //   `~optional` → `_M_destroy` → `~Scope` → stop() 的内联链上误报
    //   "payload 未初始化"（libstdc++ optional 的 emplace 先置 engaged 后构造
    //   载荷，GCC 据此认为存在"engaged 但未构造"的路径）→ g++ 的 -Werror 构建
    //   直接失败。状态内联成两个 POD 成员后语义完全一致（stop 幂等）。
    const char* name_ = nullptr;
    std::uint64_t start_ = 0;
};

// Op：引擎原语计时，归属到最内层 stage（stage::op 聚合），name 必须静态存储。
class Op
{
public:
    explicit Op(const char* name) noexcept
    {
        if (!g_enabled) return;
        auto& st = detail::stack();
        stage_ = st.empty() ? "" : st.back().stage;
        op_ = name;
        start_ = detail::now_ns();
        st.push_back(detail::Frame{stage_, name, start_, 0});
    }
    Op(const Op&) = delete;
    Op& operator=(const Op&) = delete;
    ~Op()
    {
        if (!g_enabled || op_ == nullptr) return;
        auto& st = detail::stack();
        const detail::Frame f = st.back();
        st.pop_back();
        const std::uint64_t end = detail::now_ns();
        const std::uint64_t dur = end - f.start_ns;
        const std::uint64_t excl = dur >= f.child_ns ? dur - f.child_ns : 0;
        if (!st.empty()) st.back().child_ns += dur;
        detail::accumulate(f.stage, f.op, dur, excl);
        detail::trace_event(f.op, f.stage, f.start_ns / 1000, dur / 1000);
    }

private:
    const char* stage_ = "";
    const char* op_ = nullptr;
    std::uint64_t start_ = 0;
};

// ── 结构化阶段事件（诊断字段，与计时分离）─────────────────────────────────
//
// 计时表回答"花了多少时间"，本通道回答"这一步到底发生了什么"：组号、微批号、
// 真实有效单位、更新前后步号、执行计划来源、归一化单位、LR、结果。事件以
// Chrome trace 的**即时事件**（ph="i"）写进同一个 trace 文件，分析脚本按
// tid + ts 建嵌套关系（cli_updates.py）。
//
// 三条约束：
//   · 关闭（未设 NN_PROFILE / NN_PROFILE_TRACE）时零开销——调用方必须先查
//     `enabled()`（宏 NN_PROF_EVENT 已代劳），body 的构造不得发生在参数之外。
//   · 只观测：不读回张量、不加同步、不碰计算（铁律 #8）。
//   · 字段名 = 稳定的脚本契约（改名前先改 research/training-step-graph 的
//     读取方）。数值字段用 u/f，布尔用 b，字符串用 s（s 负责 JSON 转义）。
class EventBody
{
public:
    EventBody() = default;

    EventBody& u(const char* key, std::uint64_t v) { return num_(key, v); }
    EventBody& i(const char* key, std::int64_t v) { return signed_(key, v); }
    EventBody& b(const char* key, bool v) { return raw_(key, v ? "true" : "false"); }
    EventBody& f(const char* key, double v, int precision = 6)
    {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.*f", precision, v);
        return raw_(key, buf);
    }
    EventBody& s(const char* key, std::string_view v)
    {
        body_ += sep_();
        body_ += '"';
        body_ += key;
        body_ += "\":\"";
        for (char ch : v)
        {
            switch (ch)
            {
            case '"': body_ += "\\\""; break;
            case '\\': body_ += "\\\\"; break;
            case '\n': body_ += "\\n"; break;
            case '\r': body_ += "\\r"; break;
            case '\t': body_ += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20)
                {
                    char esc[8];
                    std::snprintf(esc, sizeof esc, "\\u%04x", static_cast<unsigned>(ch));
                    body_ += esc;
                }
                else body_ += ch;
            }
        }
        body_ += '"';
        return *this;
    }

    [[nodiscard]] const std::string& body() const noexcept { return body_; }

private:
    [[nodiscard]] const char* sep_()
    {
        const char* s = first_ ? "" : ",";
        first_ = false;
        return s;
    }
    EventBody& raw_(const char* key, const char* value)
    {
        body_ += sep_();
        body_ += '"';
        body_ += key;
        body_ += "\":";
        body_ += value;
        return *this;
    }
    EventBody& num_(const char* key, std::uint64_t v)
    {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%llu", static_cast<unsigned long long>(v));
        return raw_(key, buf);
    }
    EventBody& signed_(const char* key, std::int64_t v)
    {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(v));
        return raw_(key, buf);
    }

    std::string body_;
    bool first_ = true;
};

// 记一条阶段事件。body 为空 = 纯标记事件（name 本身就带语义）。
inline void event(const char* name, const EventBody& body = {})
{
    if (!g_enabled || g_trace_path.empty()) return;
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.trace.push_back(
        detail::Event{name, "phase", detail::now_ns() / 1000, detail::current_tid(), body.body()});
}

// ── 设备侧回填（Vulkan timestamp query 解析后调用）─────────────────────────
//   detail：可选的 per-key 归因串（已驻留，见 interned_detail）——非空时同时
//   计入 device_keys 表；device 表口径不变。
inline void device_add(const char* name, std::uint64_t ns, const char* detail = nullptr)
{
    if (!g_enabled) return;
    detail::State& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mu);
    DeviceBucket& b = s.device[name];
    ++b.calls;
    b.total_ns += ns;
    if (ns > b.max_ns) b.max_ns = ns;
    if (detail != nullptr && detail[0] != '\0')
    {
        DeviceBucket& d = s.device_keys[detail];
        ++d.calls;
        d.total_ns += ns;
        if (ns > d.max_ns) d.max_ns = ns;
    }
}

// ── 宏（__LINE__ 拼接出唯一变量名）──────────────────────────────────────────
#define NN_PROF_CONCAT_(a, b) a##b
#define NN_PROF_CONCAT(a, b) NN_PROF_CONCAT_(a, b)
#define NN_PROF_SCOPE(name) ::nn::prof::Scope NN_PROF_CONCAT(nn_prof_scope_, __LINE__)(name)
#define NN_PROF_OP(name) ::nn::prof::Op NN_PROF_CONCAT(nn_prof_op_, __LINE__)(name)
// 结构化阶段事件：关闭时整块不执行（body 的构造在 blk 内，零开销）。
//   NN_PROF_EVENT("train.micro", { b.u("group", g); b.f("lr", lr, 8); });
#define NN_PROF_EVENT(name, blk)                                                                   \
    do                                                                                             \
    {                                                                                              \
        if (::nn::prof::g_enabled)                                                                 \
        {                                                                                          \
            ::nn::prof::EventBody nn_prof_body_;                                                   \
            blk                                                                                    \
            ::nn::prof::event((name), nn_prof_body_);                                              \
        }                                                                                          \
    } while (false)

// ── 报告 ────────────────────────────────────────────────────────────────────
//   out        : 打表文件（默认 stderr）
//   wall_ns    : 本次剖析覆盖的墙钟（调用方传入，如 step 循环总时长）；>0 时
//                报告尾部给出 GPU busy% / host 构成占比
//   reset      : 打完清零（周期性打表用）；默认不清
void dump(std::FILE* out, std::uint64_t wall_ns = 0, bool reset = false);

//   把逐事件时间轴写成 Chrome trace JSON（dump() 在设置了 NN_PROFILE_TRACE
//   时也会自动调用它）。
void write_trace(const std::string& path);

} // namespace nn::prof

// ── dump / write_trace 实现（放头尾部，header-only 需 inline）───────────────
namespace nn::prof
{

inline void write_trace(const std::string& path)
{
    if (path.empty()) return;
    detail::State& s = detail::state();
    std::vector<detail::Event> events;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        events = s.trace;
    }
#if defined(_MSC_VER)
    std::FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "wb") != 0) f = nullptr;
#else
    std::FILE* f = std::fopen(path.c_str(), "wb");
#endif
    if (f == nullptr)
    {
        std::fprintf(stderr, "[profile] 无法写 trace 文件: %s\n", path.c_str());
        return;
    }
    std::fprintf(f, "{\"traceEvents\":[");
    bool first = true;
    for (const auto& e : events)
    {
        if (e.args.empty())
        {
            std::fprintf(f,
                         "%s{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\","
                         "\"ts\":%llu,\"dur\":%llu,\"pid\":0,\"tid\":%u}",
                         first ? "" : ",", e.name, e.cat, static_cast<unsigned long long>(e.ts_us),
                         static_cast<unsigned long long>(e.dur_us), e.tid);
        }
        else
        {
            // 结构化阶段事件：即时事件（ph="i"），字段在 args 里。
            std::fprintf(f,
                         "%s{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"i\","
                         "\"ts\":%llu,\"pid\":0,\"tid\":%u,\"s\":\"t\",\"args\":{%s}}",
                         first ? "" : ",", e.name, e.cat, static_cast<unsigned long long>(e.ts_us),
                         e.tid, e.args.c_str());
        }
        first = false;
    }
    std::fprintf(f, "]}\n");
    std::fclose(f);
    std::fprintf(stderr, "[profile] trace 已写入 %s（%zu 事件）\n", path.c_str(), events.size());
}

inline void dump(std::FILE* out, std::uint64_t wall_ns, bool reset)
{
    if (!g_enabled) return;
    if (out == nullptr) out = stderr;

    detail::State& s = detail::state();
    detail::StageMap stages;
    std::unordered_map<std::string_view, DeviceBucket> device;
    std::unordered_map<std::string_view, DeviceBucket> device_keys;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        stages = s.stages;
        device = s.device;
        device_keys = s.device_keys;
    }

    std::fprintf(out, "\n[profile] ══════ 训练 step 剖析 ══════\n");

    // ── 表 1：stage（inclusive = 阶段墙钟；% 相对墙钟，嵌套阶段可读）──────
    std::fprintf(out, "[profile] ── 阶段构成（inclusive 墙钟）──\n");
    std::fprintf(out, "[profile] %-28s %10s %8s %12s\n", "stage", "ms", "%wall", "calls");
    // 收集 stage 行（op 键为空串 = stage 本身），按耗时降序
    std::vector<std::pair<std::string_view, Bucket>> stage_rows;
    std::uint64_t stage_sum = 0;
    for (const auto& [st, ops] : stages)
    {
        auto it = ops.find(std::string_view());
        if (it == ops.end()) continue;
        stage_rows.emplace_back(st, it->second);
        stage_sum += it->second.incl_ns;
    }
    std::sort(stage_rows.begin(), stage_rows.end(),
              [](const auto& a, const auto& b) { return a.second.incl_ns > b.second.incl_ns; });
    for (const auto& [st, b] : stage_rows)
    {
        const double ms = static_cast<double>(b.incl_ns) / 1e6;
        // 分母 = 调用方给的墙钟；没给墙钟时退回 stage 合计
        const double denom =
            wall_ns > 0 ? static_cast<double>(wall_ns) : static_cast<double>(stage_sum);
        const double pct = denom > 0 ? 100.0 * static_cast<double>(b.incl_ns) / denom : 0.0;
        std::fprintf(out, "[profile] %-28s %10.2f %7.1f%% %12llu\n", std::string(st).c_str(), ms,
                     pct, static_cast<unsigned long long>(b.calls));
    }

    // ── 表 2：op 跨 stage 汇总（exclusive = 净归属）────────────────────────
    std::fprintf(out, "[profile] ── 原语净归属（exclusive，跨 stage 汇总）──\n");
    std::fprintf(out, "[profile] %-24s %10s %12s %10s %8s\n", "op", "ms", "calls", "avg_us",
                 "%wall");
    std::unordered_map<std::string_view, Bucket> op_rollup;
    for (const auto& [st, ops] : stages)
    {
        (void)st;
        for (const auto& [op, b] : ops)
        {
            if (op.empty()) continue;
            Bucket& r = op_rollup[op];
            r.calls += b.calls;
            r.incl_ns += b.incl_ns;
            r.excl_ns += b.excl_ns;
            if (b.max_ns > r.max_ns) r.max_ns = b.max_ns;
        }
    }
    std::vector<std::pair<std::string_view, Bucket>> op_rows(op_rollup.begin(), op_rollup.end());
    std::sort(op_rows.begin(), op_rows.end(),
              [](const auto& a, const auto& b) { return a.second.excl_ns > b.second.excl_ns; });
    for (const auto& [op, b] : op_rows)
    {
        const double ms = static_cast<double>(b.excl_ns) / 1e6;
        const double avg_us =
            b.calls > 0 ? static_cast<double>(b.excl_ns) / 1e3 / static_cast<double>(b.calls) : 0.0;
        const double pctw =
            wall_ns > 0 ? 100.0 * static_cast<double>(b.excl_ns) / static_cast<double>(wall_ns)
                        : 0.0;
        std::fprintf(out, "[profile] %-24s %10.2f %12llu %10.1f %7.1f%%\n", std::string(op).c_str(),
                     ms, static_cast<unsigned long long>(b.calls), avg_us, pctw);
    }

    // ── 表 3：stage × op 明细（top 40，exclusive 降序）────────────────────
    std::fprintf(out, "[profile] ── stage × op 明细（exclusive，top 40）──\n");
    std::fprintf(out, "[profile] %-28s %-20s %10s %12s\n", "stage", "op", "ms", "calls");
    std::vector<std::pair<std::string, Bucket>> mix_rows;
    for (const auto& [st, ops] : stages)
    {
        for (const auto& [op, b] : ops)
        {
            if (op.empty()) continue;
            mix_rows.emplace_back(std::string(st) + "::" + std::string(op), b);
        }
    }
    std::sort(mix_rows.begin(), mix_rows.end(),
              [](const auto& a, const auto& b) { return a.second.excl_ns > b.second.excl_ns; });
    for (std::size_t i = 0; i < mix_rows.size() && i < 40; ++i)
    {
        const auto& [key, b] = mix_rows[i];
        const auto pos = key.find("::");
        const std::string st = key.substr(0, pos);
        std::fprintf(out, "[profile] %-28s %-20s %10.2f %12llu\n",
                     st.empty() ? "(step 外)" : st.c_str(), key.substr(pos + 2).c_str(),
                     static_cast<double>(b.excl_ns) / 1e6,
                     static_cast<unsigned long long>(b.calls));
    }

    // ── 表 4：GPU 设备侧 kernel ────────────────────────────────────────────
    if (!device.empty())
    {
        std::fprintf(out, "[profile] ── GPU 设备侧 kernel（timestamp query）──\n");
        std::fprintf(out, "[profile] %-28s %10s %12s %10s\n", "kernel", "ms", "calls", "avg_us");
        std::uint64_t dev_sum = 0;
        std::vector<std::pair<std::string_view, DeviceBucket>> dev_rows;
        for (const auto& [name, b] : device)
        {
            dev_rows.emplace_back(name, b);
            dev_sum += b.total_ns;
        }
        std::sort(dev_rows.begin(), dev_rows.end(), [](const auto& a, const auto& b)
                  { return a.second.total_ns > b.second.total_ns; });
        for (const auto& [name, b] : dev_rows)
        {
            std::fprintf(
                out, "[profile] %-28s %10.2f %12llu %10.1f\n", std::string(name).c_str(),
                static_cast<double>(b.total_ns) / 1e6, static_cast<unsigned long long>(b.calls),
                b.calls > 0 ? static_cast<double>(b.total_ns) / 1e3 / static_cast<double>(b.calls)
                            : 0.0);
        }
        if (wall_ns > 0)
        {
            std::fprintf(out,
                         "[profile] GPU busy%% = %.1f%%（设备 kernel %.2f ms / 墙钟 %.2f ms）\n",
                         100.0 * static_cast<double>(dev_sum) / static_cast<double>(wall_ns),
                         static_cast<double>(dev_sum) / 1e6, static_cast<double>(wall_ns) / 1e6);
        }

        // ── 表 5：per-key 归因（key@label@stage，逐结构细分 top 60）────────
        //   用途：表 4 里 fused@fwd.blk 这类大桶看不出由哪些结构贡献；此表把
        //   运行期 shader key（含 #x/#b/#f 变体后缀）细分进去，直接指向可优化
        //   的表达式结构。合计 ≤ 表 4 合计（仅被 dispatch 点带 detail 的行入表）。
        if (!device_keys.empty())
        {
            std::fprintf(out, "[profile] ── 设备侧 per-key 归因（key@label@stage，top 60）──\n");
            std::fprintf(out, "[profile] %-52s %10s %12s %10s\n", "key@label@stage", "ms", "calls",
                         "avg_us");
            std::vector<std::pair<std::string_view, DeviceBucket>> key_rows(device_keys.begin(),
                                                                            device_keys.end());
            std::sort(key_rows.begin(), key_rows.end(), [](const auto& a, const auto& b)
                      { return a.second.total_ns > b.second.total_ns; });
            for (std::size_t i = 0; i < key_rows.size() && i < 60; ++i)
            {
                const auto& [name, b] = key_rows[i];
                std::fprintf(out, "[profile] %-52s %10.2f %12llu %10.1f\n",
                             std::string(name).c_str(), static_cast<double>(b.total_ns) / 1e6,
                             static_cast<unsigned long long>(b.calls),
                             b.calls > 0 ? static_cast<double>(b.total_ns) / 1e3 /
                                               static_cast<double>(b.calls)
                                         : 0.0);
            }
            if (key_rows.size() > 60)
                std::fprintf(out, "[profile]（共 %zu 条，仅显示 top 60）\n", key_rows.size());
        }
    }

    if (wall_ns > 0)
        std::fprintf(out, "[profile] 墙钟合计 %.2f ms\n", static_cast<double>(wall_ns) / 1e6);
    std::fprintf(out, "[profile] ════════════════════════\n");
    std::fflush(out);

    // 设置了 NN_PROFILE_TRACE 时把逐事件时间轴落盘（Chrome trace JSON）；
    // 须在 reset 清空 trace 之前写出。
    if (!g_trace_path.empty()) write_trace(g_trace_path);

    if (reset)
    {
        std::lock_guard<std::mutex> lock(s.mu);
        s.stages.clear();
        s.device.clear();
        s.device_keys.clear();
        s.trace.clear();
    }
}

} // namespace nn::prof
