---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/inlinePTX + inlinePTX_nvrtc
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/inlinePTX/inlinePTX.cu, inlinePTX_nvrtc/inlinePTX_kernel.cu
author: NVIDIA
published:
created: 2026-12-11
description: 用asm()內嵌PTX組合語言直接讀取laneid等特殊暫存器，nvrtc版本證實內嵌PTX在NVRTC執行期編譯下同樣可用
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - InlinePTX
  - NVRTC
---

# 2_Concepts_and_Techniques/inlinePTX 與 inlinePTX_nvrtc 原始碼解析

> 檔案：`inlinePTX.cu`（一般 nvcc 編譯版本）＋ `inlinePTX_kernel.cu`（NVRTC 執行期編譯版本，架構與 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] 的三部曲相同）。本範例示範 CUDA C++ 內嵌 **PTX（Parallel Thread Execution）組合語言**的語法——PTX 是 NVIDIA GPU 的中介組合語言層（介於 CUDA C++ 原始碼與實際機器碼 SASS 之間），直接寫 PTX 能存取某些 CUDA C++ 語言本身沒有提供對應內建函式的硬體特殊暫存器或指令。

## 一、asm() 語法——在 CUDA C++ 程式碼中直接嵌入一行 PTX 組合語言

```cuda
__global__ void sequence_gpu(int *d_ptr, int length) {
  int elemID = blockIdx.x * blockDim.x + threadIdx.x;
  if (elemID < length) {
    unsigned int laneid;
    // 取得目前執行緒在其所屬warp內的lane ID（0~31）
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
    d_ptr[elemID] = laneid;
  }
}
```
`asm("PTX指令字串" : 輸出運算元 : 輸入運算元)` 是 CUDA C++（沿用 GCC 內嵌組合語言的語法慣例）嵌入 PTX 指令的標準寫法：`mov.u32 %0, %%laneid;` 是一行讀取 **`%laneid`** 這個 PTX 層級特殊暫存器的指令（`%%` 用來跳脫 `%` 字元，因為單一 `%` 在 `asm()` 語法中保留給運算元佔位符使用），`"=r"(laneid)` 則宣告 `laneid` 這個 C++ 變數對應輸出運算元 `%0`，型別為一般 32 位元暫存器（`r`）。這段程式碼實際做的事情，與直接呼叫 CUDA 內建的 `threadIdx.x % warpSize` 概念上等價，但示範的重點是「當 CUDA C++ 語言本身還沒有內建函式包裝某個 PTX 層級的特殊功能時，可以用 `asm()` 直接繞過 C++ 層，存取底層 PTX 指令」。

## 二、PTX 在 CUDA 編譯流程中的位置

這個小範例背後點出一個重要的架構概念：CUDA C++ 原始碼經過 `nvcc` 編譯，並不是直接產生 GPU 能執行的機器碼（SASS），而是先產生一份 **PTX 中介碼**，PTX 再由驅動程式或編譯工具鏈 JIT（Just-In-Time）編譯成實際的 SASS 機器碼——這個中介層的存在，正是 [[CUDA125-SMP-0Intro-40-matrixMulDynlinkJIT]] 介紹的「PTX JIT 編譯」技巧之所以可行的基礎（驅動程式能把一份通用的 PTX 碼，在執行當下才依照實際硬體世代編譯成對應的 SASS）。`asm()` 內嵌組語讓開發者能在原始碼層級直接插入 PTX 指令，繞過 CUDA C++ 語言本身的抽象層，存取最底層的硬體能力——這在效能極致最佳化或需要存取語言層尚未支援的新硬體功能時非常實用，但也犧牲了可攜性（PTX 語法依賴特定的指令集版本）與可讀性。

## 三、inlinePTX_nvrtc——證實內嵌 PTX 技巧在執行期編譯下同樣有效

`inlinePTX_nvrtc` 版本的 kernel（`inlinePTX_kernel.cu`）內容與 `inlinePTX.cu` 完全相同，只是改用 NVRTC 三部曲（`nvrtcCreateProgram`→`nvrtcCompileProgram`→`nvrtcGetCUBIN`，詳見 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]]）在執行期編譯——這再次印證 [[CUDA125-SMP-0Intro-33-clock_nvrtc]] 提出的觀察：**NVRTC 執行期編譯與 kernel 內部邏輯的複雜度/特殊語法完全正交**，即使是像內嵌 PTX 組合語言這種深入底層的語法，NVRTC 一樣能正確處理，不需要改動任何 kernel 程式碼。

## 相關筆記

- [[CUDA125-SMP-0Intro-40-matrixMulDynlinkJIT]]（PTX JIT編譯技巧，與本篇同樣涉及PTX這個CUDA編譯流程的中介層）
- [[CUDA125-SMP-0Intro-33-clock_nvrtc]]（「NVRTC與kernel邏輯正交」觀察的首次提出處）
- [[CUDA125-SMP-0Intro-31-simpleVoteIntrinsics]]（warp層級操作的另一個例子，本篇取得的laneid常用於warp內協同運算的索引計算）
