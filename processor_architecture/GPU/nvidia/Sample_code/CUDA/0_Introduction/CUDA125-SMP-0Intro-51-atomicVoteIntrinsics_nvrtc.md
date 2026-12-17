---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleAtomicIntrinsics_nvrtc + simpleVoteIntrinsics_nvrtc
source: cuda-samples-12.5/Samples/0_Introduction/simpleAtomicIntrinsics_nvrtc/, simpleVoteIntrinsics_nvrtc/
author: NVIDIA
published:
created: 2026-12-11
description: 原子操作與投票指令兩個範例各自的NVRTC版本，kernel邏輯與Runtime API版本完全相同，僅編譯/載入流程改為NVRTC+Driver API
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - NVRTC
  - AtomicOperations
  - VoteIntrinsics
---

# 0_Introduction/simpleAtomicIntrinsics_nvrtc 與 simpleVoteIntrinsics_nvrtc 原始碼解析

> 這兩個範例分別是 [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]] 與 [[CUDA125-SMP-0Intro-31-simpleVoteIntrinsics]] 的 **NVRTC 版本**——kernel 內部邏輯（`atomicAdd`/`atomicCAS` 等原子函式家族；`__any_sync`/`__all_sync` 等投票指令）與原版**完全相同**，唯一差異是編譯/載入流程改用 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] 介紹過的 NVRTC 三部曲（`compileFileToCUBIN()`→`loadCUBIN()`→`cuModuleGetFunction()`→`cuLaunchKernel()`），而非一般 Runtime API 的 `<<<...>>>` 啟動語法。由於演算法與 NVRTC 流程兩部分都已在各自的筆記中詳述，本篇合併記錄，只強調組合後的意義，避免重複內容。

## 一、兩篇的共通點——kernel 一字未改，只加 extern "C"

```cuda
// simpleAtomicIntrinsics_kernel.cuh（NVRTC版）
extern "C" __global__ void testKernel(int *g_odata) {
  atomicAdd(&g_odata[0], 10);
  atomicSub(&g_odata[1], 10);
  // ...其餘與Runtime API版本完全相同
}

// simpleVote_kernel.cuh（NVRTC版）
extern "C" __global__ void VoteAnyKernel1(unsigned int *input, unsigned int *result, int size) {
  int mask = 0xffffffff;
  result[tx] = __any_sync(mask, input[tx]);   // 與Runtime API版本完全相同
}
```
與 [[CUDA125-SMP-0Intro-33-clock_nvrtc]] 一樣，這兩篇都只是在原本的 kernel 函式簽章前面加上 `extern "C"`（避免 C++ 名稱修飾，讓 `cuModuleGetFunction()` 能用字串查找到，見 [[CUDA125-SMP-0Intro-24-cppIntegration]]），kernel 內部的核心邏輯沒有任何改動——這再次印證 [[CUDA125-SMP-0Intro-33-clock_nvrtc]] 筆記提出的觀察：**NVRTC 是與 kernel 內部邏輯完全正交的編譯基礎設施**，不論是基礎的歸約運算（clock_nvrtc）、原子操作家族（本篇）、還是 warp 層級投票指令（本篇），換成 NVRTC 執行期編譯都不需要改動演算法本體。

## 二、CPU 端對照驗證的延續

```cpp
extern "C" int computeGold(int *gpuData, const int len);   // simpleAtomicIntrinsics_nvrtc沿用
```
`simpleAtomicIntrinsics_nvrtc` 同樣保留了 [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]] 介紹過的 CPU 端 gold reference 驗證（`simpleAtomicIntrinsics_cpu.cpp`）——驗證邏輯與原版完全相同，只是被驗證的 GPU 端結果這次是透過 NVRTC 編譯、Driver API 啟動得到的，而非一般 Runtime API `<<<...>>>` 啟動。

## 三、完整 NVRTC 系列總覽

到此為止，整個 `cuda-samples` 0_Introduction 分類中的 NVRTC 系列範例已全部整理完畢：

| NVRTC 範例 | 對應的 Runtime/Driver API 原版 | 額外驗證的概念 |
|---|---|---|
| vectorAdd_nvrtc | vectorAdd | 最精簡的 NVRTC 流程本身 |
| simpleAssert_nvrtc | simpleAssert | 裝置端 assert() 在 NVRTC 下正常運作 |
| clock_nvrtc | clock | 動態 shared memory 參數傳遞 |
| matrixMul_nvrtc | matrixMul(Drv) | 模板顯式實例化 + extern "C" 包裝 |
| simpleTemplates_nvrtc | simpleTemplates | SharedMemory<T> + 顯式實例化的技巧疊加 |
| simpleAtomicIntrinsics_nvrtc（本篇） | simpleAtomicIntrinsics | 原子操作函式家族 |
| simpleVoteIntrinsics_nvrtc（本篇） | simpleVoteIntrinsics | Warp 層級投票指令 |

七篇合觀，完整證實 NVRTC 這套「執行期編譯」基礎設施，能無差別地套用在任何複雜度、任何技術主題的 kernel 上——從最簡單的向量加法，到涉及模板、原子操作、warp 層級原語的進階範例，NVRTC 外層流程始終一致。

## 相關筆記

- [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]]（原子函式家族完整列舉）
- [[CUDA125-SMP-0Intro-31-simpleVoteIntrinsics]]（投票指令 __any_sync/__all_sync 語意與 mask 參數必要性）
- [[CUDA125-SMP-0Intro-33-clock_nvrtc]]（「NVRTC 與 kernel 邏輯正交」的觀察首次提出處）
