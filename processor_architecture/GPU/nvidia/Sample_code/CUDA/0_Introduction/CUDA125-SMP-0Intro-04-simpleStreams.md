---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleStreams
source: cuda-samples-12.5/Samples/0_Introduction/simpleStreams/simpleStreams.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範多個cudaStream_t平行重疊kernel執行與memcpy，將資料切成nstreams份分散到不同stream達成運算與傳輸的overlap
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CUDAStream
  - KernelOverlap
  - PinnedMemory
---

# 0_Introduction/simpleStreams 原始碼解析

> 檔案：`simpleStreams.cu`。在 [[CUDA125-SMP-0Intro-03-asyncAPI]] 「CPU/GPU 重疊」的基礎上，進一步示範 **GPU 內部多個 stream 之間的重疊**——把資料切成 `nstreams` 份，每份各自丟進獨立的 `cudaStream_t`，讓不同 stream 的 kernel 運算與記憶體複製在硬體排程下彼此重疊，相較單一 stream 循序執行可大幅提升吞吐量。

## 一、非串流版 vs. 串流版——對照組設計

範例刻意寫了兩種執行方式做效能對照：

**非串流版**（`non-streamed`，全部用預設 stream 0，逐次同步複製）：
```cuda
for (int k = 0; k < nreps; k++) {
  init_array<<<blocks, threads>>>(d_a, d_c, niterations);
  cudaMemcpy(hAligned_a, d_a, nbytes, cudaMemcpyDeviceToHost);  // 同步，會阻塞
}
```

**多 stream 版**（把同一份資料依 `nstreams` 切塊，每塊配一個獨立 stream）：
```cuda
dim3 blocks = dim3(n / (nstreams * threads.x), 1);  // 每個 stream 只處理 1/nstreams 的資料
for (int k = 0; k < nreps; k++) {
  for (int i = 0; i < nstreams; i++) {
    init_array<<<blocks, threads, 0, streams[i]>>>(d_a + i * n / nstreams, d_c, niterations);
  }
  for (int i = 0; i < nstreams; i++) {
    cudaMemcpyAsync(hAligned_a + i * n / nstreams, d_a + i * n / nstreams,
                    nbytes / nstreams, cudaMemcpyDeviceToHost, streams[i]);
  }
}
```
關鍵設計：**先把 `nstreams` 個 kernel 全部發派完，再發派 `nstreams` 個記憶體複製**（而不是「kernel→複製→kernel→複製」逐一交錯）。這是因為同一個 stream 內的操作必定循序執行，但不同 stream 之間彼此獨立、可由硬體自由排程重疊——先把所有 kernel 一次送出，讓 GPU 有機會在 stream A 的 kernel 還在跑的時候，同時開始處理 stream B 的 kernel 或 stream A 已完成部分的記憶體複製，才能真正達到重疊效果；若交錯發派反而可能因為 Runtime API 呼叫的順序相依性而減少重疊機會。

## 二、cudaStream_t 的建立與銷毀

```cuda
cudaStream_t *streams = (cudaStream_t *)malloc(nstreams * sizeof(cudaStream_t));
for (int i = 0; i < nstreams; i++) {
  cudaStreamCreate(&(streams[i]));
}
// ... 使用 ...
for (int i = 0; i < nstreams; i++) {
  cudaStreamDestroy(streams[i]);
}
```
`cudaStream_t` 是一個**操作佇列（operation queue）**的 handle，同一個 stream 內的所有 CUDA 呼叫（kernel 啟動、記憶體複製等）保證依照發派順序**依序執行**；不同 stream 之間則沒有順序保證，由硬體排程器自由決定如何交錯/並行執行（實際並行程度取決於 GPU 架構世代與 Compute Capability——舊架構可能只能重疊 kernel 與記憶體複製，新架構可讓多個 kernel 真正併發執行）。kernel 啟動語法 `<<<blocks, threads, 0, streams[i]>>>` 的第四個參數即指定要排入哪個 stream；省略時預設為 stream 0。

## 三、Generic Pinned Memory——用 cudaHostRegister 而非 cudaMallocHost

```cuda
inline void AllocateHostMemory(bool bPinGenericMemory, int **pp_a, int **ppAligned_a, int nbytes) {
  if (bPinGenericMemory) {
    // 用 malloc 配置一般記憶體，再對齊後用 cudaHostRegister() 註冊成 pinned
    *pp_a = (int *)malloc(nbytes + MEMORY_ALIGNMENT);
    *ppAligned_a = (int *)ALIGN_UP(*pp_a, MEMORY_ALIGNMENT);
    checkCudaErrors(cudaHostRegister(*ppAligned_a, nbytes, cudaHostRegisterMapped));
  } else {
    checkCudaErrors(cudaMallocHost((void **)pp_a, nbytes));  // 直接配置 pinned
  }
}
```
本範例提供兩種取得鎖頁記憶體（pinned memory，`cudaMemcpyAsync` 真正非同步的前提，見 [[CUDA125-SMP-0Intro-03-asyncAPI]]）的方式：直接用 `cudaMallocHost` 配置全新的 pinned 記憶體；或是先用一般 `malloc` 配置「泛用（generic）」記憶體，事後再呼叫 `cudaHostRegister()` 將**既有**的記憶體區域註冊為 pinned（適合整合進已經用 `malloc` 管理記憶體的既有程式，不需要改動資料結構本身）。`MEMORY_ALIGNMENT`／`ALIGN_UP` 則是手動對齊位址到特定邊界（部分平台的 DMA 引擎對傳輸起始位址有對齊要求）。

## 四、cudaDeviceMapHost——zero-copy 的裝置端前提

```cuda
cudaSetDeviceFlags(device_sync_method | (bPinGenericMemory ? cudaDeviceMapHost : 0));
```
`cudaDeviceMapHost` 旗標告知裝置：這個情境下主機記憶體可能會被對應（map）進裝置的位址空間供 zero-copy 存取使用，此旗標**必須在任何 context 建立之前**用 `cudaSetDeviceFlags()` 設定。此概念與零複製記憶體架構相關，可對照既有筆記 `edge_AI/zero_copy`。

## 相關筆記

- [[CUDA125-SMP-0Intro-03-asyncAPI]]
- `edge_AI/architecture/pinned_memory`、`edge_AI/zero_copy`（既有筆記）
