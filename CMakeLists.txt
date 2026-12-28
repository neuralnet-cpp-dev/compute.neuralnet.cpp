# ═══════════════════════════════════════════════════════════════════════════
#  compute.neuralnet.cpp — 计算引擎（引擎 LGPL + 抽象层 MIT）
#
#  目标：引擎实现编进独立 .so（libnn-cpu.so / libnn-gpu.so），以抽象层（MIT）
#  的 neuralnet::ComputeEngine C++ 接口直出。消费方只 include 抽象层头 + 链接 .so
#  —— 纯接口头（expr_dsl / expr_fold / expr_registry / ternary_pack / int8_pack /
#  kernel_cache）单一真源也在 abstraction/，该承诺对全部消费方成立。
#
#  目录：
#    engine/       LGPL —— 真实引擎实现（CpuEngine/GpuEngine + 原语 + DSL 求值 + shader）
#    abstraction/  MIT  —— 公共 C++ 抽象接口（compute_engine / expr_spec / expr_dsl 等）
#    tests/        消费方验证
# ═══════════════════════════════════════════════════════════════════════════
cmake_minimum_required(VERSION 3.30)
project(compute_neuralnet_cpp VERSION 0.1.0 LANGUAGES CXX)

# 默认 Release（同主仓库口径：-O3 优化；scan_bitwise_test 等逐位测试
# 依赖 Release 的 CPU FMA 路径，Debug 下按设计 SKIP）
if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# C++ 标准：Clang/GCC 走标准 CMAKE_CXX_STANDARD=26；MSVC 同主仓口径
#（CMake 4.3 尚未内置 MSVC 的 CXX26 方言标志映射，VS2026 cl 19.51 也不认
# /std:c++26，C++26 特性走 /std:c++latest）→ MSVC 用 23 让方言探测通过，
# 再显式传 /std:c++latest（发布门禁 MSVC 矩阵实测，2026-11）。
if(MSVC)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED OFF)
    set(CMAKE_CXX_EXTENSIONS OFF)
    add_compile_options(/std:c++latest)
else()
    set(CMAKE_CXX_STANDARD 26)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
endif()
set(CMAKE_CXX_EXTENSIONS OFF)

# 严格旗标：Clang/GCC 用 -fno-exceptions（ABI 前提：消费方与 .so 必须同款）
# + -Wall -Wextra -Wpedantic；MSVC 同主仓口径（/W4 /permissive- /Zc:preprocessor
# /utf-8 /bigobj；保留异常，ppltasks.h 需要；/STACK 对齐 Linux 8 MB），
# 发布门禁 MSVC 矩阵实测，2026-11。
if(MSVC)
    add_compile_options(/W4 /permissive- /Zc:preprocessor /utf-8 /bigobj)
    add_link_options(/STACK:8388608)
else()
    add_compile_options(-fno-exceptions -Wall -Wextra -Wpedantic)
endif()
find_package(Threads REQUIRED)

# ── Release 优化（同主仓库口径）───────────────────────────────────────────
# -O3 -fno-math-errno -fno-trapping-math -funroll-loops [-march=native]。
# ⚠ -march=native 是**逐位锚前提**：CPU 参考必须走 FMA 收缩（Haswell+），
#   否则与 GPU kernel（glslc 默认 FMA 收缩）累加路径不同 → scan_bitwise_test
#   等逐位测试 1-2 ULP 漂移（实测：裸 -O3 下 57/61 用例位型不同）。
# MSVC 对应 /O2 /fp:precise（/fp:fast 禁用 NaN 语义，同铁律 8）。
option(NN_ENABLE_PROBES "Compile diagnostic probes in engines and consumers" OFF)
if(NN_ENABLE_PROBES)
    add_compile_definitions(NN_ENABLE_PROBES=1)
endif()
option(NN_ENABLE_NATIVE "Enable -march=native (max perf, non-portable binary)" ON)
if(MSVC)
    set(NN_RELEASE_FLAGS /O2 /fp:precise)
else()
    set(NN_RELEASE_FLAGS -O3 -fno-math-errno -fno-trapping-math -funroll-loops)
    if(NN_ENABLE_NATIVE)
        list(APPEND NN_RELEASE_FLAGS -march=native)
    endif()
endif()
add_compile_options("$<$<CONFIG:Release>:${NN_RELEASE_FLAGS}>")

# std::stacktrace 探测已随 tools/scan_exprs 删除（P3/D4，docs/internal/35）：
# 引擎库与测试零 std::stacktrace 使用（全仓 grep 证实）。

set(ABST_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/abstraction/include)
set(ENGINE_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
set(GENERATED_INCLUDE ${CMAKE_CURRENT_BINARY_DIR}/generated)

# ── exSTL（foundation：errors/assert/threadpool/parallel/observer_ptr/env）──
# 嵌入主仓时目标已由主仓 add_subdirectory(exstl) 创建；独立构建时从 sibling
# ../exstl 拉入。零嵌套 submodule——只消费目标，不 git pin。
if(NOT TARGET exstl::exstl)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../exstl/CMakeLists.txt)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../exstl ${CMAKE_CURRENT_BINARY_DIR}/exstl)
    else()
        find_package(exstl REQUIRED)
    endif()
endif()

# ── KVRecord（kvrec：KeyValueRecord v1/v2，kernel_cache 依赖）────────────────
# 嵌入主仓时目标已由主仓 add_subdirectory(kvrec) 创建；独立构建时从 sibling
# ../kvrec 拉入（其内部再解析 exstl）。零嵌套 submodule——只消费目标，不 git pin。
if(NOT TARGET kvrec::kvrec)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../kvrec/CMakeLists.txt)
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../kvrec ${CMAKE_CURRENT_BINARY_DIR}/kvrec)
    else()
        find_package(kvrec REQUIRED)
    endif()
endif()

# 消费侧头（层/模型/训练/数据集/分词器/优化器）单一真源在主仓 include/，
# engine/engine/include 只保留引擎实现头，不再保存层/模型头副本；
# 纯接口头（expr_dsl / expr_fold / expr_registry / ternary_pack / int8_pack /
# kernel_cache）单一真源在 abstraction/include。
# 引擎测试按消费方形态编译（含 compute_layer.hpp / compute_optimizer.hpp），
# 嵌入主仓构建时直接引用主仓 include；独立 clone（无主仓）时跳过这些用例。
set(NN_MAIN_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
if(EXISTS ${NN_MAIN_INCLUDE}/neuralnet.cpp/compute_layer.hpp)
    set(NN_HAVE_MAIN_HEADERS TRUE)
else()
    set(NN_HAVE_MAIN_HEADERS FALSE)
endif()

# ── libnn-cpu.so（LGPL）：CPU 引擎 + 原语，C++ 直出 ───────────────────────
add_library(nn_cpu SHARED engine/src/cpu_engine_so.cpp)
# Windows/MSVC：SHARED 库无导出符号不生成 .lib 导入库（链接方 LNK1104）。
# 与 Linux .so 默认全导出对齐 → WINDOWS_EXPORT_ALL_SYMBOLS（发布门禁 MSVC 实测）。
if(WIN32)
    # clang（GNU 驱动）下 CMake 的 MSVC 变量为 FALSE，但 Windows DLL 同样
    # 需要导出（40HX 实测：if(MSVC) 使 create_cpu_engine 未导出 → 主仓链接
    # undefined symbol）
    set_target_properties(nn_cpu PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
# abstraction 公开头（precision/kernel_cache/…）include exstl/kvrec ⇒ 消费方
# 测试必须拿到它们的 INTERFACE include；PRIVATE 只链会让 consumer_test 等
# 「只 link nn_cpu」的目标缺 -I（CI 实测 exstl/errors.hpp not found）。
target_include_directories(nn_cpu PRIVATE ${ABST_INCLUDE} ${ABST_INCLUDE}/neuralnet.cpp ${ENGINE_INCLUDE} ${ENGINE_INCLUDE}/neuralnet.cpp)
target_link_libraries(nn_cpu PUBLIC exstl::exstl kvrec::kvrec PRIVATE Threads::Threads)
set_target_properties(nn_cpu PROPERTIES
    OUTPUT_NAME nn-cpu
    CXX_VISIBILITY_PRESET default
    BUILD_RPATH ${CMAKE_CURRENT_BINARY_DIR})
install(TARGETS nn_cpu LIBRARY DESTINATION lib)

# ═══════════════════════════════════════════════════════════════════════════
#  libnn-gpu.so（LGPL）：GPU 引擎 + Vulkan backend + 原语 shader
#  构建期 glslc 管线生成 *_spv.hpp（NN_SPV_GETTER_LIST 用 __has_include 探测）。
# ═══════════════════════════════════════════════════════════════════════════
option(NN_ENABLE_GPU "构建 GPU 引擎 libnn-gpu.so" ON)
option(NN_BUILD_TESTS "构建自带消费方测试（consumer_test / gpu_consumer_test / kernelgen_smoke）" OFF)
if(NN_ENABLE_GPU)
    find_package(Vulkan QUIET)
    find_program(GLSLC glslc HINTS /home/ethan/vulkan/1.4.357.1/x86_64/bin ${Vulkan_GLSLC_EXECUTABLE})
    if(Vulkan_FOUND AND GLSLC)
        set(SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/engine/shaders)

        # glslc → .spv → embed_spirv.cmake → C++ 头文件（同源仓库 nn_embed_shader）
        # 用 macro（非 function）：宏在调用方作用域展开，list(APPEND ...) 直接累积
        # 到调用方的 GPU_GENERATED_HPP，确保 gpu_generated 依赖全部生成头。
        set(GPU_GENERATED_HPP "")
        macro(nn_embed_shader SHADER_NAME SRC_FILE)
            set(SPV ${CMAKE_CURRENT_BINARY_DIR}/${SHADER_NAME}.spv)
            set(HPP ${GENERATED_INCLUDE}/${SHADER_NAME}_spv.hpp)
            set(FUNC "nn_${SHADER_NAME}_spirv_bytecode")
            add_custom_command(
                OUTPUT ${SPV}
                COMMAND ${GLSLC} -I ${SHADER_DIR} ${ARGN} -o ${SPV} ${SRC_FILE}
                DEPENDS ${SRC_FILE} ${SHADER_DIR}/nn_f16_rne.glsl ${SHADER_DIR}/mm_swz.glsl
                COMMENT "[GPU] Compiling ${SHADER_NAME}.comp → ${SHADER_NAME}.spv")
            add_custom_command(
                OUTPUT ${HPP}
                COMMAND ${CMAKE_COMMAND} -E make_directory ${GENERATED_INCLUDE}
                COMMAND ${CMAKE_COMMAND}
                    -DSPV_INPUT=${SPV} -DHPP_OUTPUT=${HPP} -DFUNC_NAME=${FUNC}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/engine/cmake/embed_spirv.cmake
                DEPENDS ${SPV} ${CMAKE_CURRENT_SOURCE_DIR}/engine/cmake/embed_spirv.cmake
                COMMENT "[GPU] Embedding ${SHADER_NAME} SPIR-V into C++ header")
            list(APPEND GPU_GENERATED_HPP ${HPP})
        endmacro()

        # 1. 普通（手写）纯原语 shader
        set(GPU_SHADERS
            matmul matmul_tiled batched_matmul rearrange_3d elementwise_v2 transpose
            gather scatter_add im2col col2im group_reduce scan_prefix_outer
            scan_suffix_outer scan_prefix_outer_gen scan_suffix_outer_gen
            outer_col trit_pack matmul_q cast quantize_i8 unpack_i8 matmul_q_i8
            quantized_adamw_step)
        foreach(SHADER_NAME ${GPU_SHADERS})
            nn_embed_shader(${SHADER_NAME} ${SHADER_DIR}/${SHADER_NAME}.comp)
        endforeach()

        # 1b. 小 N GEMV / reduce：subgroup 归约 → SPIR-V ≥1.3 → vulkan1.2
        nn_embed_shader(matmul_gemv ${SHADER_DIR}/matmul_gemv.comp --target-env=vulkan1.2)
        nn_embed_shader(matmul_q_gemv ${SHADER_DIR}/matmul_q_gemv.comp --target-env=vulkan1.2)
        nn_embed_shader(reduce ${SHADER_DIR}/reduce.comp --target-env=vulkan1.2)

        # 1d. 精度/网格变体（-DNN_SHADER_F16 / -DNN_MM_FINE / -DNN_SCAN_DK_MAX）
        nn_embed_shader(batched_matmul_f16 ${SHADER_DIR}/batched_matmul.comp -DNN_SHADER_F16=1)
        nn_embed_shader(matmul_tiled_f16 ${SHADER_DIR}/matmul_tiled.comp -DNN_SHADER_F16=1)
        nn_embed_shader(matmul_tiled_fine ${SHADER_DIR}/matmul_tiled.comp -DNN_MM_FINE=1)
        nn_embed_shader(matmul_tiled_wide ${SHADER_DIR}/matmul_tiled.comp -DNN_MM_WIDE=1)
        nn_embed_shader(matmul_gemv_f16 ${SHADER_DIR}/matmul_gemv.comp --target-env=vulkan1.2 -DNN_SHADER_F16=1)
        nn_embed_shader(matmul_q_i8_f16 ${SHADER_DIR}/matmul_q_i8.comp -DNN_SHADER_F16=1)
        nn_embed_shader(scan_prefix_outer_f16 ${SHADER_DIR}/scan_prefix_outer.comp -DNN_SHADER_F16=1)
        nn_embed_shader(scan_suffix_outer_f16 ${SHADER_DIR}/scan_suffix_outer.comp -DNN_SHADER_F16=1)
        nn_embed_shader(scan_prefix_outer_d32 ${SHADER_DIR}/scan_prefix_outer.comp -DNN_SCAN_DK_MAX=32)
        nn_embed_shader(scan_prefix_outer_d32_f16 ${SHADER_DIR}/scan_prefix_outer.comp -DNN_SCAN_DK_MAX=32 -DNN_SHADER_F16=1)
        nn_embed_shader(scan_prefix_outer_gen_f16 ${SHADER_DIR}/scan_prefix_outer_gen.comp -DNN_SHADER_F16=1)
        nn_embed_shader(scan_suffix_outer_gen_f16 ${SHADER_DIR}/scan_suffix_outer_gen.comp -DNN_SHADER_F16=1)
        nn_embed_shader(outer_col_f16 ${SHADER_DIR}/outer_col.comp -DNN_SHADER_F16=1)
        nn_embed_shader(transpose_f16 ${SHADER_DIR}/transpose.comp -DNN_SHADER_F16=1)
        nn_embed_shader(rearrange_3d_f16 ${SHADER_DIR}/rearrange_3d.comp -DNN_SHADER_F16=1)
        nn_embed_shader(gather_f16 ${SHADER_DIR}/gather.comp -DNN_SHADER_F16=1)
        nn_embed_shader(elementwise_v2_f16 ${SHADER_DIR}/elementwise_v2.comp -DNN_SHADER_F16=1)
        nn_embed_shader(reduce_f16 ${SHADER_DIR}/reduce.comp --target-env=vulkan1.2 -DNN_SHADER_F16=1)
        nn_embed_shader(scatter_add_f16 ${SHADER_DIR}/scatter_add.comp -DNN_SHADER_F16=1)
        nn_embed_shader(group_reduce_f16 ${SHADER_DIR}/group_reduce.comp -DNN_SHADER_F16=1)
        nn_embed_shader(im2col_f16 ${SHADER_DIR}/im2col.comp -DNN_SHADER_F16=1)
        nn_embed_shader(col2im_f16 ${SHADER_DIR}/col2im.comp -DNN_SHADER_F16=1)
        nn_embed_shader(matmul_q_f16 ${SHADER_DIR}/matmul_q.comp -DNN_SHADER_F16=1)
        nn_embed_shader(matmul_q_gemv_f16 ${SHADER_DIR}/matmul_q_gemv.comp --target-env=vulkan1.2 -DNN_SHADER_F16=1)

        # （P3/D4，docs/internal/35）AOT 收集链已删：scan_exprs 目标与
        # fused_registry.hpp 生成命令不再存在——融合 shader 改由运行期 JIT
        #（libnn-kernelgen.so + .nnk 缓存，model_warmup 预热）提供。

        # 3. libnn-gpu.so：依赖全部生成头
        add_library(nn_gpu SHARED engine/src/gpu_engine_so.cpp)
        if(WIN32)
            set_target_properties(nn_gpu PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
            # Vulkan 头（vulkan.h → windows.h）定义 min/max 宏会炸 std::min/max；
            # MSVC CRT 的 getenv 弃用 + -Werror 也需逃生阀（40HX 实测，clang GNU）
            target_compile_definitions(nn_gpu PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
        endif()
        target_include_directories(nn_gpu PRIVATE ${ABST_INCLUDE} ${ABST_INCLUDE}/neuralnet.cpp ${ENGINE_INCLUDE} ${ENGINE_INCLUDE}/neuralnet.cpp ${GENERATED_INCLUDE})
        target_link_libraries(nn_gpu PUBLIC exstl::exstl kvrec::kvrec PRIVATE Threads::Threads Vulkan::Vulkan)
        target_compile_definitions(nn_gpu PRIVATE NN_HAS_VULKAN=1)
        add_custom_target(gpu_generated DEPENDS ${GPU_GENERATED_HPP})
        add_dependencies(nn_gpu gpu_generated)
        set_target_properties(nn_gpu PROPERTIES
            OUTPUT_NAME nn-gpu
            CXX_VISIBILITY_PRESET default
            BUILD_RPATH ${CMAKE_CURRENT_BINARY_DIR})
        install(TARGETS nn_gpu LIBRARY DESTINATION lib)
        message(STATUS "libnn-gpu.so 启用（Vulkan + glslc + ${GPU_SHADERS}；融合走 JIT）")
    else()
        message(STATUS "Vulkan/glslc 不可用，跳过 libnn-gpu.so")
    endif()
endif()

# ── libnn-kernelgen.so（LGPL）：运行期 JIT 算子生成器（GPU 引擎运行期 dlopen）──
# 引擎 .nnk 缓存 miss → dlopen 本 .so → nnk_generate_spirv 现编 SPIR-V。
# 内嵌 GlslEmitter（IR→GLSL）+ shaderc（GLSL→SPIR-V），与构建期 glslc 同源。
find_path(SHADERC_INCLUDE_DIR shaderc/shaderc.h
    HINTS ${Vulkan_INCLUDE_DIRS} /home/ethan/vulkan/1.4.357.1/x86_64/include)
get_filename_component(_vk_lib_dir "${Vulkan_LIBRARY}" DIRECTORY)
find_library(SHADERC_LIBRARY NAMES shaderc_shared
    HINTS ${Vulkan_LIBRARY_DIR} ${_vk_lib_dir}
    /home/ethan/vulkan/1.4.357.1/x86_64/lib)
if(SHADERC_INCLUDE_DIR AND SHADERC_LIBRARY)
    add_library(nn_kernelgen SHARED engine/src/kernelgen.cpp)
    if(WIN32)
        # kernelgen 的 nnk_* C ABI 符号必须导出（运行期 LoadLibrary 取地址，
        # 40HX 实测缺 WINDOWS_EXPORT_ALL_SYMBOLS 时 GetProcAddress 全空）
        set_target_properties(nn_kernelgen PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    endif()
    target_include_directories(nn_kernelgen PRIVATE ${ABST_INCLUDE} ${ABST_INCLUDE}/neuralnet.cpp ${ENGINE_INCLUDE} ${ENGINE_INCLUDE}/neuralnet.cpp ${SHADERC_INCLUDE_DIR})
    target_link_libraries(nn_kernelgen PUBLIC exstl::exstl kvrec::kvrec PRIVATE Threads::Threads ${SHADERC_LIBRARY})
    set_target_properties(nn_kernelgen PROPERTIES
        OUTPUT_NAME nn-kernelgen
        CXX_VISIBILITY_PRESET default
        BUILD_RPATH ${CMAKE_CURRENT_BINARY_DIR})
    install(TARGETS nn_kernelgen LIBRARY DESTINATION lib)
    message(STATUS "libnn-kernelgen.so 启用（JIT 算子生成器，shaderc）")
else()
    message(STATUS "shaderc 未找到，libnn-kernelgen.so 跳过（GPU JIT 不可用，原语不受影响）")
endif()

# ── 消费方验证：只 include 抽象层（MIT）+ 链接 .so ────────────────────────
# 默认 OFF：嵌入消费方（主仓库 add_subdirectory）不拉入本仓测试；本仓独立
# 构建验证时用 -DNN_BUILD_TESTS=ON。
if(NN_BUILD_TESTS)
enable_testing()
add_executable(consumer_test tests/consumer_test.cpp)
target_include_directories(consumer_test PRIVATE ${ABST_INCLUDE})
target_link_libraries(consumer_test PRIVATE nn_cpu)
set_target_properties(consumer_test PROPERTIES
    BUILD_RPATH ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME consumer_test COMMAND consumer_test)

if(TARGET nn_gpu)
    add_executable(gpu_consumer_test tests/gpu_consumer_test.cpp)
    # 跨界 ABI 契约（2026-11 重构后）：Tensor 布局与 NN_HAS_VULKAN **无关**
    # （GpuBuffer PIMPL：Vulkan 句柄藏在引擎侧 Impl）→ 消费方无需同宏编译、
    # 无需 Vulkan SDK。链接 .so 即可。
    target_include_directories(gpu_consumer_test PRIVATE ${ABST_INCLUDE})
    target_link_libraries(gpu_consumer_test PRIVATE nn_gpu)
    set_target_properties(gpu_consumer_test PROPERTIES
        BUILD_RPATH ${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME gpu_consumer_test COMMAND gpu_consumer_test)
    set_tests_properties(gpu_consumer_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(TARGET nn_kernelgen)
    add_executable(kernelgen_smoke tests/kernelgen_smoke.cpp)
    target_include_directories(kernelgen_smoke PRIVATE ${ABST_INCLUDE} ${ABST_INCLUDE}/neuralnet.cpp ${ENGINE_INCLUDE})
    target_link_libraries(kernelgen_smoke PRIVATE nn_kernelgen)
    set_target_properties(kernelgen_smoke PROPERTIES
        BUILD_RPATH ${CMAKE_CURRENT_BINARY_DIR})
    add_test(NAME kernelgen_smoke COMMAND kernelgen_smoke)
endif()

# ── 引擎级回归（从主仓库迁移；消费方形态）──────────────────────────────
# 只 include MIT 抽象层接口头 + 引擎侧 LGPL 头（模型/DSL/emitter：header-only
# 编译进测试，引擎原语虚调用走 .so）。GPU 用例链接 libnn-gpu.so，GPU 不可用时
# 程序自判 77 = SKIP。
set(NN_TESTS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests)
function(nn_add_engine_test name)
    add_executable(${name} ${ARGN})
    # 引号 include（"core_domain.hpp"、主仓头的 "expr_dsl.hpp" / "int8_pack.hpp"
    # 等）需要 abstraction 的 neuralnet.cpp 子目录在 -I 路径（同主仓库 nn_core
    # 教训）——纯接口头单一真源在抽象层，ABST 两条 -I 即可解析；${ENGINE_INCLUDE}
    # 两条供引擎实现头（compute_*_engine / expr_emitter / expr_glsl_gen /
    # backend/*）及其引号兄弟包含使用。
    target_include_directories(${name} PRIVATE
        ${ABST_INCLUDE} ${ABST_INCLUDE}/neuralnet.cpp ${ENGINE_INCLUDE}
        ${ENGINE_INCLUDE}/neuralnet.cpp ${NN_TESTS_DIR})
    # 线程池等直接 include <exstl/…> 的目标不链 nn_cpu，须显式挂上；
    # 其余经 nn_cpu/nn_gpu PUBLIC 已传递，重复链接无害。
    target_link_libraries(${name} PRIVATE exstl::exstl kvrec::kvrec)
    if(NN_HAVE_MAIN_HEADERS)
        target_include_directories(${name} PRIVATE ${NN_MAIN_INCLUDE})
    endif()
    set_target_properties(${name} PROPERTIES
        BUILD_RPATH ${CMAKE_CURRENT_BINARY_DIR})
    # 77 = ctest SKIP 约定（GPU 不可用 / Release 口径不满足等）
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

nn_add_engine_test(expr_graph_test tests/expr_graph_test.cpp)
target_link_libraries(expr_graph_test PRIVATE nn_cpu)

nn_add_engine_test(expr_cpu_reduce_test tests/expr_cpu_reduce_test.cpp)
target_link_libraries(expr_cpu_reduce_test PRIVATE nn_cpu)

foreach(backend IN ITEMS cpu gpu)
    if(TARGET nn_${backend})
        set(test_name model_program_${backend}_test)
        nn_add_engine_test(${test_name} tests/model_program_test.cpp)
        target_link_libraries(${test_name} PRIVATE nn_${backend})
        if(backend STREQUAL "gpu")
            target_compile_definitions(${test_name} PRIVATE NN_TEST_GPU=1)
            set_tests_properties(${test_name} PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endif()
endforeach()

if(NN_ENABLE_PROBES)
    foreach(backend IN ITEMS cpu gpu)
        if(TARGET nn_${backend})
            set(test_name step_trace_${backend}_test)
            nn_add_engine_test(${test_name} tests/step_trace_test.cpp)
            target_link_libraries(${test_name} PRIVATE nn_${backend})
            if(backend STREQUAL "gpu")
                target_compile_definitions(${test_name} PRIVATE NN_TEST_GPU=1)
            endif()
            set_tests_properties(${test_name} PROPERTIES ENVIRONMENT
                "NN_STEP_TRACE=1;NN_PROFILE_TRACE=${test_name}.json")
        endif()
    endforeach()
endif()

# ── 线程池任务异常闸门（审查报告-2026-11-09 #C1）────────────────────────
# 任务体抛异常只在异常构建下可复现：目录级 -fno-exceptions 下 bad_alloc 直接
# terminate、根本没有可捕获的异常。故本目标反向覆盖为 -fexceptions（MSVC 默认
# 开异常，无需处理），专门验证 latch 必归零与异常在调用线程重抛。
nn_add_engine_test(threadpool_exception_test tests/threadpool_exception_test.cpp)
if(NOT MSVC)
    target_compile_options(threadpool_exception_test PRIVATE -fexceptions)
endif()

# ── 嵌套并行的调用者 slot 隔离（审查报告-2026-11-09 #C2）────────────────
nn_add_engine_test(threadpool_nested_test tests/threadpool_nested_test.cpp)

if(TARGET nn_gpu)
    nn_add_engine_test(scan_bitwise_test tests/scan_bitwise_test.cpp)
    target_link_libraries(scan_bitwise_test PRIVATE nn_cpu nn_gpu)

    if(NN_HAVE_MAIN_HEADERS)
        nn_add_engine_test(gpu_test tests/gpu_test.cpp)
        target_link_libraries(gpu_test PRIVATE nn_cpu nn_gpu)

        nn_add_engine_test(gpt_offload_test tests/gpt_offload_test.cpp)
        target_link_libraries(gpt_offload_test PRIVATE nn_gpu nn_cpu)

        nn_add_engine_test(rapt_offload_test tests/rapt_offload_test.cpp)
        target_link_libraries(rapt_offload_test PRIVATE nn_gpu nn_cpu)
    endif()

    nn_add_engine_test(gpu_f16_test tests/gpu_f16_test.cpp)
    target_link_libraries(gpu_f16_test PRIVATE nn_cpu nn_gpu)

    nn_add_engine_test(expr_fuse_test tests/expr_fuse_test.cpp)
    target_link_libraries(expr_fuse_test PRIVATE nn_cpu nn_gpu)
endif()
endif()
