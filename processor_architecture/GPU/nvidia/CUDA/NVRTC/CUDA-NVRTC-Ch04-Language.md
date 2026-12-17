---
title: CUDA NVRTC Ch04 - Language
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#language
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: NVRTC 只編 device 碼：execution space、separate compilation、dynamic parallelism、整數大小、巨集與預設 C++17
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - language
  - predefined-macros
  - nvidia
---

# 第 4 章 Language

> 官方章節：4. Language（4.1–4.9）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 與 nvcc 差異的總前提：NVRTC **只編譯 device CUDA C++**，除非另有說明，**不接受 host 碼或 host compiler 擴充**。

## 4.1 Execution Space
- NVRTC 的**預設 execution space 是 `__host__`**：遇到任何 host 碼就報錯。也就是說，帶明確 `__host__` 標註**或沒有任何 execution space 標註**的實體都會報錯。
- `__host__ __device__` 函式視為 device 函式。
- 若要讓「沒標註的實體」視為 `__device__`，加編譯選項 `--device-as-default-execution-space`。

```cpp
// 會編譯失敗：沒有標註 → 被當成 host 函式
const char *bad  = "float f(float x){ return x*x; }  extern \"C\" __global__ void k(){}";
// OK：明確標 __device__
const char *good = "__device__ float f(float x){ return x*x; } extern \"C\" __global__ void k(){}";
```

## 4.2 Separate Compilation
- NVRTC **本身沒有 linker**。
- 要把產生的 relocatable PTX 與其他 relocatable 碼連結，用 **nvJitLink** 或 Driver API 的 `cuLinkAddData`。
- 產生 relocatable PTX 需要 `--relocatable-device-code=true` 或 `--device-c`。

## 4.3 Dynamic Parallelism
支援動態平行的條件（**三項都要**）：
1. 編譯目標 **compute 35 以上**；
2. 啟用 separate compilation（`--relocatable-device-code=true`／`--device-c`）**或** extensible whole program（`--extensible-whole-program`）；
3. 產生的 PTX 必須連結 **CUDA device runtime（`cudadevrt`）**。

範例見 [[CUDA-NVRTC-Ch13-ExampleDynamicParallelism]]；概念見 [[CUDA-Programming-Guide-09-DynamicParallelism]]。

## 4.4 Integer Size
| 模型 | short | int | long | long long | 指標／size_t |
|------|-------|-----|------|-----------|--------------|
| LLP64（Windows x86_64）| 16 | 32 | 32 | 64 | 64 |
| LP64（Linux x86_64）| 16 | 32 | 64 | 64 | 64 |

- NVRTC 在 Linux 採 LP64、在 Windows 採 LLP64。
- 以 `--device-int128` 開啟 `__int128`；**Windows 不支援 128 位元整數**。

## 4.5 Include Syntax
- 呼叫 `nvrtcCompileProgram()` 時，**目前工作目錄**會在編譯前被加入「以引號語法 include（如 `#include "foo.h"`）」的 header 搜尋路徑。

## 4.6 Predefined Macros

| 巨集 | 說明 |
|------|------|
| `__CUDACC_RTC__` | 在使用者碼中區分「NVRTC 執行期編譯」與「離線 nvcc」|
| `__CUDACC__`、`__CUDACC_RDC__`、`__CUDACC_EWP__`、`__CUDACC_DEBUG__`、`__CUDA_ARCH__`、`__CUDA_ARCH_LIST__`、`__NVCC_DIAG_PRAGMA_SUPPORT__` | 語意與離線 nvcc 相同（見 [[CUDA-NVCC-Ch02-CompilationPhases]] §2.1、[[CUDA-NVCC-Ch05-GPUCompilation]] §5.7.4）|
| `__CUDACC_VER_MAJOR__`／`_MINOR__` | 值同 `nvrtcVersion` 回傳 |
| `__CUDACC_VER_BUILD__` | build 版本號 |
| `__CUDACC_RTC_INT128__` | 指定 `-device-int128` 時定義 |
| `__CUDACC_RTC_MINIMAL__` | 指定 `-minimal` 時定義（CUDA 12.4 起）|
| `NULL`、`va_start`、`va_end`、`va_arg` | 基本定義 |
| `va_copy` | C++11 以上才定義 |
| `__cplusplus` | C++ 版本 |
| `_WIN64` | Windows 平台 |
| `__LP64__` | 非 Windows 平台且 long／指標為 64 位元 |
| `__cdecl` | 所有平台定義為空 |
| `__ptr64` | Windows 平台定義為空 |
| `nv/target` 中的巨集（如 `NV_IF_TARGET`）| 隱含提供 |

```cpp
// 同一份標頭同時給 nvcc 與 NVRTC 使用
#ifdef __CUDACC_RTC__
  // NVRTC 沒有 <cstdint>、<cmath> 等 host 標頭，需自行定義型別
  typedef unsigned int u32;
#else
  #include <cstdint>
  typedef uint32_t u32;
#endif
```

## 4.7 Predefined Types
- `clock_t`、`size_t`、`ptrdiff_t`、`va_list`（**定義可能與 nvcc 選用的不同**）。
- CUDA Runtime 標頭離線提供的 `dim3`、`char4` 等型別，除非另有說明，NVRTC 中也可用。
- `std::initializer_list<T>`：C++11 以上隱含提供，除非 `-builtin-initializer-list=false`。
- `std::move<T>`、`std::forward<T>`：C++11 以上隱含提供，除非 `-builtin-move-forward=false`。

## 4.8 Builtin Functions
- 離線 nvcc 時 CUDA Runtime 標頭提供的內建函式，除非另有說明，NVRTC 也可用。

## 4.9 Default C++ Dialect
- 預設 **C++17**；其他方言用 `-std` 選擇（對照：nvcc 的預設方言跟隨 host compiler，見 [[CUDA-NVCC-Ch04-CommandOptions]] §4.2.3.19）。

上一章：[[CUDA-NVRTC-Ch03-UserInterface]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch05-BasicUsage]]
