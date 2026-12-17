---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/scalarProd + shfl_scan + threadFenceReduction
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/scalarProd/, shfl_scan/, threadFenceReduction/
author: NVIDIA
published:
created: 2026-12-11
description: 批次向量內積的區塊內樹狀歸約、warp shuffle完全取代shared memory的掃描、__threadfence()+atomicInc實現單一kernel完成跨區塊歸約的另一種手法
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ScalarProduct
  - WarpShuffle
  - ThreadFence
  - ParallelReduction
---

# 2_Concepts_and_Techniques/scalarProd + shfl_scan + threadFenceReduction 原始碼解析

> 三篇範例都是對已出現過的「歸約／掃描」主題的進一步延伸：批次化應用、用 warp shuffle 完全取代 shared memory、以及不靠 Cooperative Groups 也能做到單一 kernel 跨區塊同步的替代手法。

## 一、scalarProd——批次向量內積：歸約樹狀結構的直接複用

```cuda
#define ACCUM_N 1024
__global__ void scalarProdGPU(float *d_C, float *d_A, float *d_B, int vectorN, int elementN) {
  __shared__ float accumResult[ACCUM_N];
  for (int vec = blockIdx.x; vec < vectorN; vec += gridDim.x) {   // 每個區塊輪流處理多組向量對
    // 每個累加器(accumulator)各自累加一部分元素乘積
    for (int iAccum = threadIdx.x; iAccum < ACCUM_N; iAccum += blockDim.x) {
      float sum = 0;
      for (int pos = vectorBase + iAccum; pos < vectorEnd; pos += ACCUM_N) sum += d_A[pos] * d_B[pos];
      accumResult[iAccum] = sum;
    }
    // 樹狀歸約（與reduction系列完全相同的手法）
    for (int stride = ACCUM_N / 2; stride > 0; stride >>= 1) {
      cg::sync(cta);
      for (int iAccum = threadIdx.x; iAccum < stride; iAccum += blockDim.x) accumResult[iAccum] += accumResult[stride + iAccum];
    }
  }
}
```
向量內積（scalar/dot product）本質上就是「逐元素相乘後加總」，後半段的加總正是標準的樹狀歸約——本範例展示的重點在於**批次處理**：同時對大量向量對（`vectorN` 組）各自算內積，用外層 `for (vec = blockIdx.x; ...; vec += gridDim.x)` 讓有限數量的區塊輪流處理所有向量對（grid-stride 模式），而非要求啟動與向量對數量相等的區塊數——這與 [[CUDA125-SMP-2Concepts-14-reduction]] 的 reduce7 使用 grid-stride loop 的思路完全一致，只是這裡 grid-stride 迴圈外層是「向量對」而非「資料元素」。

## 二、shfl_scan——完全用 warp shuffle 取代 shared memory 做前綴和

```cuda
__global__ void shfl_scan_test(int *data, int width, int *partial_sums = NULL) {
  extern __shared__ int sums[];
  int value = data[id];
  for (int i = 1; i <= width; i *= 2) {   // Hillis-Steele掃描，但每一步都用shuffle而非shared memory
    int n = __shfl_up_sync(mask, value, i, width);   // 從「距離i」的執行緒讀取其value（暫存器層級直接交換）
    if (lane_id >= i) value += n;
  }
  // warp內掃描完成後，各warp的總和再用同一套shuffle手法做第二層掃描，合併成跨warp的最終前綴和
}
```
這篇把 [[CUDA125-SMP-2Concepts-15-SortScan]] 介紹的 Hillis-Steele 掃描演算法，從「透過 shared memory 存取相鄰元素」改成**完全透過 `__shfl_up_sync()` 在暫存器層級直接交換資料**——同一個 warp 內的 32 個執行緒不需要經過 shared memory 這個中介層，直接讀取「距離自己 `i` 個位置外的執行緒」手上的暫存器值。這與 [[CUDA125-SMP-2Concepts-14-reduction]] 的 reduce4/reduce5 用 `shfl_down()` 加速歸約最後幾輪是同一個最佳化思路的延伸：**warp 內部的資料交換，用 shuffle 永遠比繞道 shared memory 更快**，因為少了寫入/讀取 shared memory 與對應同步的開銷。

## 三、threadFenceReduction——不用 Cooperative Groups，也能讓單一 kernel 完成跨區塊歸約

```cuda
__global__ void reduceSinglePass(const float *g_idata, float *g_odata, unsigned int n) {
  reduceBlocks<blockSize, nIsPow2>(g_idata, g_odata, n, cta);   // 第一階段：本區塊做局部歸約，結果寫進g_odata[blockIdx.x]

  if (gridDim.x > 1) {
    __threadfence();    // 確保這個區塊寫進g_odata的結果，對其他區塊確實可見（不只是快取在本SM內）
    if (tid == 0) {
      unsigned int ticket = atomicInc(&retirementCount, gridDim.x);  // 搶票：目前已有幾個區塊完成了第一階段？
      amLast = (ticket == gridDim.x - 1);    // 如果自己是「最後一個完成的區塊」，就由自己負責收尾
    }
    cg::sync(cta);
    if (amLast) {
      // 身為最後完成的區塊，現在可以安全地讀取所有其他區塊的g_odata結果並做最終歸約
      // ...reduceBlock...
      retirementCount = 0;   // 重置計數器，供下一次呼叫使用
    }
  }
}
```
[[CUDA125-SMP-2Concepts-14-reduction]] 介紹的 `reductionMultiBlockCG` 用 Cooperative Groups 的 `cg::grid_group`／`cg::sync(grid)` 達成「單一 kernel 完成跨區塊歸約」；本篇展示**另一種更早期、不需要 Cooperative Groups 支援的替代手法**：`__threadfence()` 確保一個區塊寫入 global memory 的結果，對其他區塊確實可見（而非只停留在該 SM 的快取中尚未同步到其他 SM 看得到的範圍）；接著用 `atomicInc(&retirementCount, ...)` 讓每個完成第一階段的區塊「搶一張票」，票號恰好等於區塊總數減一的那個區塊，代表自己是**最後一個完成局部歸約的區塊**，因此可以安全斷定所有其他區塊的結果都已經就緒，由它獨自完成最終的跨區塊加總。這個「用 threadfence 保證可見性 + atomic 計數器判斷『誰是最後一個』」的手法，是 Cooperative Groups grid-wide 同步出現之前，CUDA 程式設計師在沒有硬體層級 grid 同步支援時，自行用記憶體屏障與原子操作拼湊出類似效果的經典技巧。

## 相關筆記

- [[CUDA125-SMP-2Concepts-14-reduction]]（reduce4/5的shfl_down最佳化、reductionMultiBlockCG的grid.sync()跨區塊歸約，皆與本篇形成直接對照）
- [[CUDA125-SMP-2Concepts-15-SortScan]]（Hillis-Steele掃描的shared memory版本，與本篇shfl_scan的warp shuffle版本對照）
- [[CUDA125-SMP-0Intro-18-simpleCallback]]（__threadfence()與記憶體可見性相關的同步概念，可對照cudaStreamAddCallback等不同層級的同步手段）
