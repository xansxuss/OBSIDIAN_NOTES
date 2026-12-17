---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/vectorAdd_nvrtc
source: cuda-samples-12.5/Samples/0_Introduction/vectorAdd_nvrtc/vectorAdd.cpp, vectorAdd_kernel.cu
author: NVIDIA
published:
created: 2026-12-11
description: vectorAdd的NVRTC版本，是整個NVRTC編譯流程(compileFileToCUBIN/loadCUBIN)最精簡的範例，適合作為學習NVRTC機制的入門模板
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - NVRTC
---

# 0_Introduction/vectorAdd_nvrtc 原始碼解析

> 檔案：`vectorAdd.cpp`（host端）＋ `vectorAdd_kernel.cu`（NVRTC執行期編譯的kernel原始碼）。與 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]]、[[CUDA125-SMP-0Intro-33-clock_nvrtc]] 使用**完全相同**的 NVRTC 編譯流程（`compileFileToCUBIN()`→`loadCUBIN()`→`cuModuleGetFunction()`→`cuLaunchKernel()`），差別只在於被編譯的 kernel 本身換成了最基礎的 [[CUDA125-SMP-0Intro-01-vectorAdd]] 向量加法——這讓本範例成為整個 `cuda-samples` 倉庫中**最精簡、最沒有其他技術細節干擾**的 NVRTC 範例，適合作為初次學習 NVRTC 機制時的入門模板。

## 一、三篇 NVRTC 範例的共通骨架

```cpp
char *cubin, *kernel_file;
size_t cubinSize;
kernel_file = sdkFindFilePath("vectorAdd_kernel.cu", argv[0]);
compileFileToCUBIN(kernel_file, argc, argv, &cubin, &cubinSize, 0);  // NVRTC三部曲：Create/Compile/GetCUBIN
CUmodule module = loadCUBIN(cubin, argc, argv);                      // cuModuleLoadData
CUfunction kernel_addr;
cuModuleGetFunction(&kernel_addr, module, "vectorAdd");               // 查找函式(kernel需宣告extern "C")
cuLaunchKernel(kernel_addr, ...);                                      // Driver API啟動
```
把 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] 中詳述的 NVRTC 三部曲（`nvrtcCreateProgram`→`nvrtcCompileProgram`→`nvrtcGetCUBIN`，封裝在共用輔助函式 `compileFileToCUBIN` 中）套用在最單純的向量加法上，去除了 `assert()`、計時、動態 shared memory 等其他範例特有的額外複雜度，單純驗證「NVRTC 執行期編譯 + Driver API 載入啟動」這條流水線本身能正確運作——如果要動手實作自己的第一個 NVRTC 程式，這份範例的架構是最適合直接參考、依樣畫葫蘆的起點。

## 二、三篇 NVRTC 範例的差異一覽

| 範例 | kernel 複雜度 | 額外示範的概念 |
|---|---|---|
| vectorAdd_nvrtc（本篇） | 最簡單：單一迴圈索引加法 | 無，純粹的 NVRTC 流程本身 |
| [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] | 含裝置端 `assert()` | 驗證裝置端除錯原語在 NVRTC 編譯下仍正常運作 |
| [[CUDA125-SMP-0Intro-33-clock_nvrtc]] | 含 shared memory 歸約 + 逐區塊計時 | 驗證動態 shared memory 參數在 NVRTC+Driver API 組合下的傳遞方式 |

三篇合觀能清楚看出：NVRTC 這套編譯機制本身是**與 kernel 內部邏輯完全正交（orthogonal）**的——不論 kernel 多複雜、用到多少進階裝置端功能，NVRTC 編譯與 Driver API 載入啟動的外層流程永遠一致，這正是 NVRTC 作為一套通用執行期編譯基礎設施的設計價值所在。

## 相關筆記

- [[CUDA125-SMP-0Intro-01-vectorAdd]]（原始 Runtime API 版本的向量加法演算法本體）
- [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]]（NVRTC 三部曲完整技術細節）
- [[CUDA125-SMP-0Intro-33-clock_nvrtc]]（NVRTC 搭配動態 shared memory 的進階範例）
