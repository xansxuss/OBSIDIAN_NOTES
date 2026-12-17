---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/histogram
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/histogram/histogram64.cu, histogram256.cu
author: NVIDIA
published:
created: 2026-12-11
description: 64-bin與256-bin直方圖統計，用每個warp各自私有的shared memory子直方圖降低atomicAdd競爭，再分區塊/全域兩階段合併
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - Histogram
  - AtomicOperations
  - SharedMemory
---

# 2_Concepts_and_Techniques/histogram 原始碼解析

> 檔案：`histogram64.cu`（64-bin版本）＋ `histogram256.cu`（256-bin版本）。直方圖統計（histogram）是「多對一歸約」問題的經典代表：大量輸入資料，每筆資料都要讓某個分類桶（bin）的計數器加一——這類問題天生有大量執行緒同時搶著更新同一塊記憶體的**寫入競爭（write contention）**，本範例示範如何用分層次的私有化（privatization）策略降低這種競爭。

## 一、問題核心——如果所有執行緒直接對同一塊global memory做atomicAdd會怎樣

```cuda
// 最直覺但效能很差的寫法（範例實際上沒有這樣做，僅作對照說明）：
atomicAdd(&d_Histogram[bin], 1);   // 所有執行緒、所有區塊，全部搶著對同一塊256個計數器的global memory做原子操作
```
如果簡單地讓每個執行緒直接對 global memory 中的直方圖計數器做 `atomicAdd()`，當資料分布不均勻（例如大量像素落在相近的亮度值）時，會有海量執行緒同時搶著對**同一個 bin** 做原子操作，形成嚴重的記憶體存取序列化瓶頸——這正是本範例要解決的核心問題。

## 二、每個 warp 各自私有一份子直方圖——降低原子操作的競爭範圍

```cuda
__global__ void histogram256Kernel(uint *d_PartialHistograms, uint *d_Data, uint dataCount) {
  __shared__ uint s_Hist[HISTOGRAM256_THREADBLOCK_MEMORY];
  uint *s_WarpHist = s_Hist + (threadIdx.x >> LOG2_WARP_SIZE) * HISTOGRAM256_BIN_COUNT;  // 每個warp分配自己專屬的256個bin
  // ...清空shared memory...
  for (/* 每筆資料 */) {
    addWord(s_WarpHist, data, tag);   // 只對「自己warp專屬」的子直方圖做atomicAdd，不與其他warp搶
  }
}

inline __device__ void addByte(uint *s_WarpHist, uint data, uint threadTag) {
  atomicAdd(s_WarpHist + data, 1);
}
```
關鍵最佳化：**不讓所有執行緒共用同一份直方圖，而是讓每個 warp 在 shared memory 中各自擁有一份完整的 256-bin 子直方圖**（`s_WarpHist`，依 `threadIdx.x >> LOG2_WARP_SIZE` 算出的 warp 編號決定存取哪一份）。這樣一來，`atomicAdd()` 的競爭範圍從「整個區塊/整個 grid 的所有執行緒」縮小為「同一個 warp 內的 32 個執行緒」——不但競爭程度大幅降低，而且這些原子操作全部發生在高速的 shared memory 而非 global memory，速度快上許多。這種「先分散到小範圍各自累計，最後再合併」的策略稱為**私有化（privatization）**，是處理高度競爭的歸約類問題時非常通用的最佳化手法。

## 三、兩階段合併——子直方圖 → 區塊直方圖 → 最終直方圖

```cuda
__global__ void mergeHistogram256Kernel(uint *d_Histogram, uint *d_PartialHistograms, uint histogramCount) {
  __shared__ uint data[MERGE_THREADBLOCK_SIZE];
  // 把多個區塊各自算出的部分直方圖(d_PartialHistograms)，加總合併成最終的單一直方圖
}
```
每個執行緒區塊處理完自己負責的那段資料後，會先把自己內部所有 warp 的子直方圖加總成一份「區塊直方圖」，寫進 `d_PartialHistograms`（這一步在 `histogram256Kernel` 結尾完成，圖中未展示的收尾程式碼）；接著獨立啟動第二個 kernel `mergeHistogram256Kernel`，把所有區塊各自算出的部分直方圖加總，合併成最終答案。這是一個典型的**兩階段歸約**模式：先讓大量獨立單位（warp/區塊）各自累計局部結果，再逐層向上合併——與 [[CUDA125-SMP-0Intro-18-simpleCallback]] 等篇介紹的分散式計算思路一致，也呼應 reduction 類範例常見的樹狀歸約結構。

## 四、64-bin vs 256-bin——bin數量對記憶體策略的影響

64-bin 版本（`histogram64.cu`）因為 bin 數量較少，能用更精簡的 shared memory 配置（`HISTOGRAM64_THREADBLOCK_SIZE * HISTOGRAM64_BIN_COUNT` 大小的 `uchar` 陣列，用位元組而非 4 位元組的 `uint` 計數，進一步節省 shared memory 用量）；256-bin 版本則需要更大的 shared memory 空間（每個 warp 256 個 `uint` 計數器），對同時能駐留的 warp/區塊數量（occupancy）影響更大——這組對照展現了「bin 數量」這個問題規模參數，如何直接牽動 shared memory 配置策略與硬體資源利用率的權衡。

## 相關筆記

- [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]]（atomicAdd等原子函式家族的完整介紹）
- [[CUDA125-SMP-0Intro-05-matrixMul]]（shared memory作為高速暫存區的基礎使用模式）
