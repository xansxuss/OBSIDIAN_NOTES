---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleTemplates_nvrtc
source: cuda-samples-12.5/Samples/0_Introduction/simpleTemplates_nvrtc/simpleTemplates.cpp, simpleTemplates_kernel.cu
author: NVIDIA
published:
created: 2026-12-11
description: simpleTemplates的NVRTC版本，綜合SharedMemory<T>模板特化與extern C包裝函式顯式實例化兩項技巧於NVRTC執行期編譯流程下
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - NVRTC
  - CppTemplate
  - ExplicitTemplateInstantiation
---

# 0_Introduction/simpleTemplates_nvrtc 原始碼解析

> 檔案：`simpleTemplates.cpp`（host端）＋ `simpleTemplates_kernel.cu`（NVRTC編譯的模板化kernel，含 `sharedmem.cuh`）。是整個 0_Introduction 分類中一篇很好的**技巧綜合題**——把 [[CUDA125-SMP-0Intro-42-simpleTemplates]] 的 `SharedMemory<T>` 模板特化技巧、[[CUDA125-SMP-0Intro-43-matrixMul_nvrtc]] 的「具名 extern "C" 包裝函式做顯式模板實例化」技巧，兩者結合在一起，並改用 NVRTC 執行期編譯。三個先前已詳述的技巧在這裡合流，不重複個別細節，只記錄組合後的整體結構。

## 一、三層結構的疊加

```cuda
// 第一層：SharedMemory<T> 模板特化包裝類別（sharedmem.cuh，與simpleTemplates完全相同）
template <typename T> struct SharedMemory { ... };
template <> struct SharedMemory<int> { __device__ int *getPointer() { extern __shared__ int s_int[]; return s_int; } };
template <> struct SharedMemory<float> { ... };

// 第二層：真正的演算法邏輯，寫成__device__模板函式
template <class T>
__device__ void testKernel(T *g_idata, T *g_odata) {
  SharedMemory<T> smem;
  T *sdata = smem.getPointer();     // 依T自動選中對應特化版本，解決extern __shared__限制
  ...
}

// 第三層：具名的extern "C"包裝函式，對每個要支援的型別做顯式實例化
extern "C" __global__ void testFloat(float *p1, float *p2) { testKernel<float>(p1, p2); }
extern "C" __global__ void testInt(int *p1, int *p2) { testKernel<int>(p1, p2); }
```
三層分工：`SharedMemory<T>`（第一層）解決動態 shared memory 不能直接搭配模板型別參數的限制（詳見 [[CUDA125-SMP-0Intro-42-simpleTemplates]]）；`testKernel<T>`（第二層）是通用的模板化演算法本體；`testFloat`/`testInt`（第三層）是具名、不含 C++ 名稱修飾的 `extern "C"` 包裝函式，各自顯式指定模板參數觸發實例化（詳見 [[CUDA125-SMP-0Intro-43-matrixMul_nvrtc]]），確保 NVRTC 編譯完成後，`cuModuleGetFunction()` 能用簡單字串精確查找到每個型別對應的版本。

## 二、Host 端——用 C++ 模板特化選擇要查找的符號字串

```cpp
template <class T>
void getIdentifier(CUmodule in, CUfunction *kernel_addr);   // 通用宣告(未定義本體，防止誤用未支援型別)

template <> void getIdentifier<int>(CUmodule in, CUfunction *kernel_addr) {
  cuModuleGetFunction(kernel_addr, in, "testInt");            // int版本查找"testInt"字串
}
template <> void getIdentifier<float>(CUmodule in, CUfunction *kernel_addr) {
  cuModuleGetFunction(kernel_addr, in, "testFloat");           // float版本查找"testFloat"字串
}
```
有意思的是，host 端程式碼本身也用了一次 **C++ 模板特化**技巧（這次是在一般 host 端 C++ 程式碼中，不受 CUDA 限制）：`getIdentifier<T>()` 這個函式模板，針對 `T=int` 與 `T=float` 各自特化出「該去查找哪一個字串」的版本——這讓呼叫端可以寫成 `getIdentifier<T>(module, &kernel_addr)` 這種與型別無關的泛型呼叫方式，型別推導交給 C++ 編譯器在編譯期完成，不需要像 [[CUDA125-SMP-0Intro-43-matrixMul_nvrtc]] 那樣寫 `if/else` 手動判斷字串。這與 kernel 內部的 `SharedMemory<T>` 技巧遙相呼應——**模板特化**同時被用在裝置端（解決 shared memory 限制）與 host 端（優雅地對應型別到字串）兩個場景。

## 三、技巧總覽——一份範例串起全部相關筆記

這篇筆記的真正價值在於**作為整個「C++模板 × CUDA/NVRTC特殊限制」主題的集大成範例**：
- NVRTC 執行期編譯三部曲：`compileFileToCUBIN()`/`loadCUBIN()`（見 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]]）
- 模板特化解決 `extern __shared__` 限制：`SharedMemory<T>`（見 [[CUDA125-SMP-0Intro-42-simpleTemplates]]）
- `extern "C"` 包裝函式解決 NVRTC 符號查找限制：顯式實例化（見 [[CUDA125-SMP-0Intro-43-matrixMul_nvrtc]]）
- Host 端模板特化對應型別到查找字串：本篇新增的收尾手法

四項技巧疊加在同一份範例中，印證這些技巧並非互斥的替代方案，而是可以依需求**同時並用、疊加組合**的工具箱。

## 相關筆記

- [[CUDA125-SMP-0Intro-42-simpleTemplates]]（SharedMemory<T> 模板特化技巧詳解）
- [[CUDA125-SMP-0Intro-43-matrixMul_nvrtc]]（extern "C" 包裝函式顯式實例化技巧詳解）
- [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]]（NVRTC 編譯三部曲詳解）
