---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/clock
source: cuda-samples-12.5/Samples/0_Introduction/clock/clock.cu
author: NVIDIA
published:
created: 2026-12-11
description: 用裝置內建clock()函式為每個區塊各自量測一次平行reduction的執行時間，示範區塊數與硬體忙碌程度的關係（G80實測數據）
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DeviceClock
  - ParallelReduction
  - OccupancyTuning
---

# 0_Introduction/clock 原始碼解析

> 檔案：`clock.cu`。示範如何用裝置端內建的 `clock()` 函式，**逐區塊**量測一個平行歸約（reduction）演算法的執行時間，並透過官方註解附上的實測數據，直觀說明「區塊數量」與「硬體利用率」之間的關係——是理解 occupancy（可對照 [[CUDA125-SMP-0Intro-17-simpleOccupancy]]）概念背後「為什麼」的實證範例。

## 一、為何要「逐區塊」計時，而非整個 kernel 一次計時？

> 官方註解：「It's hard to get accurate timings of blocks of threads accurately. Blocks are executed in parallel and out of order. Since there's no synchronization mechanism between blocks, we measure the clock once for each block.」

**不同區塊之間沒有同步機制**（這是 CUDA 執行模型的基本限制——區塊之間必須能夠獨立執行，才能讓硬體自由排程、支援可擴展的平行度），因此無法用一個全域的「開始／結束」時間戳記涵蓋所有區塊——因為區塊是平行且**不按順序**執行的，有些區塊可能很早就排到 SM 開始跑，有些則要等前面的區塊讓出資源才能開始。本範例的解法是：**每個區塊各自獨立記錄自己的開始與結束時脈**，寫進一塊裝置記憶體陣列 `timer[]` 中，之後再由 CPU 端分析每個區塊各自花了多久。

## 二、Kernel 實作——區塊內 0 號執行緒記錄時間戳記

```cuda
__global__ static void timedReduction(const float *input, float *output, clock_t *timer) {
  extern __shared__ float shared[];
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;

  if (tid == 0) timer[bid] = clock();              // 這個區塊的「開始」時間戳記

  shared[tid] = input[tid];
  shared[tid + blockDim.x] = input[tid + blockDim.x];

  for (int d = blockDim.x; d > 0; d /= 2) {         // 標準的樹狀歸約找最小值
    __syncthreads();
    if (tid < d) {
      float f0 = shared[tid], f1 = shared[tid + d];
      if (f1 < f0) shared[tid] = f1;
    }
  }

  if (tid == 0) output[bid] = shared[0];
  __syncthreads();
  if (tid == 0) timer[bid + gridDim.x] = clock();   // 這個區塊的「結束」時間戳記
}
```
只有 `tid == 0`（區塊內第一個執行緒）負責記錄時間戳記——因為同一區塊內所有執行緒共享同一個時脈，不需要每個執行緒都記錄一次（徒增開銷）；`timer[bid]` 存開始時間，`timer[bid + gridDim.x]` 存結束時間（用偏移量 `gridDim.x` 把同一個陣列切成前後兩半，分別儲存所有區塊的開始/結束時間），CPU 端事後只要用 `timer[bid + gridDim.x] - timer[bid]` 就能算出每個區塊各自耗費的時脈週期數。歸約邏輯本身是找出區塊內的最小值，採用與 [[CUDA125-SMP-0Intro-05-matrixMul]] 類似的「每輪減半＋`__syncthreads()`」樹狀歸約模式。

## 三、官方附上的實測數據——Occupancy 的具體數字證據

```
blocks - clocks
1  - 3096
8  - 3232
16 - 3364
32 - 4615
64 - 9981

官方解讀：
少於16個區塊時，部分SM閒置；
16個區塊剛好讓所有SM都用上，但每SM只有一個區塊，無法隱藏記憶體延遲；
超過32個區塊後，耗時隨區塊數「線性增長」
```
這份在 G80（CUDA 第一代硬體）上實測的數據，具體演示了 occupancy 概念的實際效果：**區塊數量少於 SM 數量時**（這裡少於16），部分 SM 完全閒置，浪費硬體資源；**區塊數剛好等於 SM 數時**，所有 SM 都忙碌，但由於每個 SM 只分到恰好一個區塊，沒有多餘的區塊可以在目前區塊卡在記憶體存取等待時切換過去執行，因此無法隱藏記憶體延遲（執行時間並沒有顯著比 1 個區塊快多少，因為每個區塊各自獨立跑，受限的是記憶體延遲而非平行度）；**超過 32 個區塊後**，由於每個 SM 已經能排進足夠的區塊來隱藏延遲，總耗時開始與區塊數量呈現線性關係（代表硬體資源已經被充分利用，此時增加更多工作就是單純增加更多運算時間，而非被延遲拖累）。這組數據與 simpleOccupancy 中討論的「佔用率愈高愈能隱藏延遲」的理論概念正好相互印證。

## 相關筆記

- [[CUDA125-SMP-0Intro-17-simpleOccupancy]]（佔用率理論與本篇實測數據互相印證）
- [[CUDA125-SMP-0Intro-05-matrixMul]]（`__syncthreads()` 樹狀歸約同步模式對照）
