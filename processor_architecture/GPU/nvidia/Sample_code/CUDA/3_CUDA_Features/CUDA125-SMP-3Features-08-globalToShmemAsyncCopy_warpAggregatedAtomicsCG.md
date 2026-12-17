---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/globalToShmemAsyncCopy + warpAggregatedAtomicsCG
source: cuda-samples-12.5/Samples/3_CUDA_Features/globalToShmemAsyncCopy/, warpAggregatedAtomicsCG/
author: NVIDIA
published:
created: 2026-12-11
description: cuda::pipeline多階段非同步拷貝+cuda::barrier到達等待同步實作矩陣乘法，以及用Cooperative Groups聚合warp內atomic操作減少競爭次數
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - AsyncCopy
  - ArriveWaitBarrier
  - CooperativeGroups
  - WarpAggregation
  - AtomicOperations
---

# 3_CUDA_Features/globalToShmemAsyncCopy + warpAggregatedAtomicsCG 原始碼解析

## 一、globalToShmemAsyncCopy——矩陣乘法的非同步拷貝三種實作比較

```cuda
// 多階段(multi-stage)版本：讓拷貝與計算交錯重疊多個階段，進一步隱藏延遲
cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();
cuda::memcpy_async(&As[j][threadIdx.y][t4x], &A[...], shape, pipe);
cuda::memcpy_async(&Bs[j][threadIdx.y][t4x], &B[...], shape, pipe);

// 用cuda::barrier做到達-等待（arrive-wait）同步，取代傳統__syncthreads()
__shared__ cuda::barrier<cuda::thread_scope_block> bar;
cuda::memcpy_async(A4s, A4, sizeof(float4), bar);
cuda::memcpy_async(B4s, B4, sizeof(float4), bar);
// ...bar.arrive_and_wait() 風格的呼叫，等待這一批非同步拷貝真正完成...
```
本範例在單一矩陣乘法問題上，比較了三種資料搬運/同步策略的實作：**多階段 pipeline**（把一個區塊需要的資料拆成多個階段分批非同步搬運，讓不同階段的搬運與計算深度交錯重疊，是延續 [[CUDA125-SMP-3Features-07-TensorCoreGemmFamily]] 中介紹的 `cuda::memcpy_async` 技巧，但進一步擴充成多階段管線）、**單階段 pipeline**（較簡單的版本，一次性發起整批拷貝）、以及用 **`cuda::barrier`（到達-等待屏障）** 取代傳統 `__syncthreads()` 搭配非同步拷貝的版本。`cuda::barrier` 的「arrive-wait」模式讓執行緒能表達「我已完成我這部分的工作，可以先去做其他事，稍後再回來確認所有人是否都到齊」的語意，比起 `__syncthreads()` 單純的「全體阻塞等待」更有彈性，能進一步與非同步拷貝搭配，讓同步點本身也能被延遲到真正需要資料的那一刻才發生。

## 二、warpAggregatedAtomicsCG——用Cooperative Groups聚合atomic操作，降低競爭

```cuda
__device__ int atomicAggInc(int *counter) {
  cg::coalesced_group active = cg::coalesced_threads();  // 找出目前warp中，實際執行到這一行的所有「活躍」執行緒

  int res = 0;
  if (active.thread_rank() == 0) {                        // 只讓這個活躍群組的「代表」（排名第0）執行一次atomicAdd
    res = atomicAdd(counter, active.size());              // 一次把整個群組的數量加上去，而非每個執行緒各自呼叫一次atomicAdd
  }
  res = active.shfl(res, 0);   // 把代表算出的結果（原本累加前的計數器值）用shuffle廣播給群組內其他執行緒，讓每個執行緒拿到自己專屬的索引
}
```
當程式中有大量執行緒需要對**同一個**全域計數器做 `atomicAdd`（例如多個執行緒各自要把符合條件的結果寫入一個共享輸出陣列，需要先搶佔一個獨一無二的寫入索引）時，若每個執行緒各自呼叫一次 `atomicAdd`，會造成大量執行緒競爭同一塊記憶體位址的 atomic 單元，形成嚴重的效能瓶頸。**Warp 聚合 atomics（warp-aggregated atomics）** 這個技巧利用 `cg::coalesced_threads()`（取得目前warp中真正執行到這一行、未因分支而失能的執行緒集合，這是處理 warp 分歧情境下聚合操作的關鍵工具）讓整個活躍群組**只推派一位代表**呼叫一次 `atomicAdd`，一次性地把整個群組要增加的總數量加上去，再把這一次 `atomicAdd` 回傳的「舊值」透過 `active.shfl()`（warp shuffle 廣播）分享給群組內其他執行緒，讓每個執行緒都能算出自己在這批次增量中專屬的索引（`舊值 + 自己在群組內的排名`）——整個 warp 對同一個計數器的存取次數，從「執行緒數量次」降為「1 次」，大幅降低 atomic 單元的競爭。範例進一步用 `cg::labeled_partition()` 擴充到**多個計數器**的情境：執行緒依照某個分類鍵值（`bucket`）被動態分組，同一個 bucket 內的執行緒各自聚合成一組再做一次 atomicAdd，讓「多個不同目的地的計數器」也能享受同樣的聚合優化。

## 相關筆記

- [[CUDA125-SMP-3Features-07-TensorCoreGemmFamily]]（cuda::pipeline/cuda::memcpy_async的基礎介紹，本篇是同一技巧在矩陣乘法上更完整的多種實作比較）
- [[CUDA125-SMP-2Concepts-09-histogram]]（私有化減少atomic競爭的另一種手法：每個warp各自維護獨立副本再合併，與本篇warp聚合「先在warp內聚合再做一次atomic」是互補的兩種降低atomic競爭策略）
