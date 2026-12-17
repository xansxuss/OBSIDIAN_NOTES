---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/clock_nvrtc
source: cuda-samples-12.5/Samples/0_Introduction/clock_nvrtc/clock.cpp, clock_kernel.cu
author: NVIDIA
published:
created: 2026-12-11
description: clock範例的NVRTC版本，驗證同一份歸約演算法在執行期編譯下仍可搭配Driver API動態shared memory參數正確運作
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - NVRTC
  - DynamicSharedMemory
---

# 0_Introduction/clock_nvrtc 原始碼解析

> 檔案：`clock.cpp`（host端）＋ `clock_kernel.cu`（NVRTC執行期編譯的kernel原始碼）。核心歸約（reduction）演算法與逐區塊計時邏輯，與 [[CUDA125-SMP-0Intro-21-clock]] **完全相同**（`timedReduction` kernel 一字未改，只差在函式簽章多了 `extern "C"`）；改編譯流程為 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] 介紹過的 NVRTC 執行期編譯（`compileFileToCUBIN`/`loadCUBIN`），故不重複演算法細節，只記錄本篇相較於另外兩篇筆記多出來的交集重點。

## 一、動態 Shared Memory 在 Driver API + NVRTC 組合下的傳遞方式

```cuda
// clock_kernel.cu（kernel內部）
extern __shared__ float shared[];     // 大小不寫死，執行期由host端決定
```
```cpp
// clock.cpp（host端，透過Driver API啟動）
cuLaunchKernel(
    kernel_addr,
    cudaGridSize.x, cudaGridSize.y, cudaGridSize.z,
    cudaBlockSize.x, cudaBlockSize.y, cudaBlockSize.z,
    sizeof(float) * 2 * NUM_THREADS,   // ← 動態shared memory大小(bytes)
    0,                                  // stream
    args, 0);
```
這裡印證了 [[CUDA125-SMP-0Intro-28-matrixMulDrv]] 介紹過的 `cuLaunchKernel()` 第 7 個參數（動態 shared memory 位元組數）**同樣適用於 NVRTC 編譯出的 CUBIN**——不論 kernel 二進位碼是由 `nvcc` 離線編譯，還是由 NVRTC 在執行期當場編譯，只要最終都走 Driver API 的 `cuLaunchKernel()` 啟動，動態 shared memory 的指定方式完全一致，不受編譯時機影響。本範例配置 `2 * NUM_THREADS` 個 `float`（兩倍執行緒數，因為 kernel 內部一次處理 `input[tid]` 與 `input[tid + blockDim.x]` 兩筆資料），對照 [[CUDA125-SMP-0Intro-21-clock]] 筆記中逐區塊計時數據的量測對象，就是這個 shared memory reduction 迴圈本身的執行時間。

## 二、本篇的獨立價值——驗證 NVRTC 編譯流程對演算法行為「無副作用」

把這篇與 [[CUDA125-SMP-0Intro-21-clock]]、[[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] 兩篇放在一起讀，能得到一個有用的交叉驗證：**同一份 kernel 演算法邏輯，換成 NVRTC 執行期編譯後，行為與效能特性應該維持一致**（唯一必要的改動只有加上 `extern "C"` 避免名稱修飾，見 [[CUDA125-SMP-0Intro-24-cppIntegration]]）——這代表 NVRTC 單純是「把編譯時機從開發者建置階段延後到程式執行階段」的一種替代工具鏈，而不是一套會改變 CUDA 語意或效能模型的獨立技術。這點對於評估「要不要在自己的專案中引入 NVRTC」很關鍵：換成 NVRTC 不需要重新設計或驗證核心運算邏輯，只需要處理編譯流程與模組載入的介面轉換。

## 相關筆記

- [[CUDA125-SMP-0Intro-21-clock]]（歸約演算法本體、逐區塊計時與G80實測數據）
- [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]]（NVRTC 編譯三部曲：nvrtcCreateProgram/CompileProgram/GetCUBIN）
- [[CUDA125-SMP-0Intro-28-matrixMulDrv]]（cuLaunchKernel 動態 shared memory 大小參數）
