---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/template
source: cuda-samples-12.5/Samples/0_Introduction/template/template.cu
author: NVIDIA
published:
created: 2026-12-11
description: 官方提供的最小CUDA專案骨架範本，示範extern __shared__動態shared memory宣告與SDK計時工具的標準起手式
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ProjectSkeleton
  - DynamicSharedMemory
---

# 0_Introduction/template 原始碼解析

> 檔案：`template.cu`。官方註解明確說明：「Template project which demonstrates the basics on how to setup a project example application」——本範例本身不是要教某個特定的 CUDA 技術主題，而是提供一份**最小可行的 CUDA 專案骨架**，供開發者複製後改寫成自己的新範例/專案起點，因此程式邏輯刻意保持極簡。

## 一、動態 Shared Memory 的宣告語法——extern __shared__

```cuda
__global__ void testKernel(float *g_idata, float *g_odata) {
  extern __shared__ float sdata[];   // 大小由host端決定，不在這裡寫死
  const unsigned int tid = threadIdx.x;
  const unsigned int num_threads = blockDim.x;

  sdata[tid] = g_idata[tid];
  __syncthreads();
  sdata[tid] = (float)num_threads * sdata[tid];
  __syncthreads();
  g_odata[tid] = sdata[tid];
}
```
`extern __shared__ float sdata[]`（不指定陣列大小的宣告，前面加 `extern`）是宣告**動態 shared memory**的標準語法——與 [[CUDA125-SMP-0Intro-05-matrixMul]] 中 `__shared__ float As[BLOCK_SIZE][BLOCK_SIZE]`（編譯期固定大小）不同，這種寫法把陣列的實際大小決定權**延後到 kernel 啟動時由 host 端指定**：

```cuda
// host端呼叫kernel時：
testKernel<<<grid, threads, shared_mem_size>>>(d_idata, d_odata);
//                          ^^^^^^^^^^^^^^^^ 第三個執行配置參數，單位是bytes
```
`<<<grid, threads, sharedMemBytes, stream>>>` 這個執行配置語法的**第三個參數**正是用來指定動態 shared memory 的位元組數——這讓同一份 kernel 原始碼能依據執行期才知道的資料大小（例如依輸入影像尺寸、batch size等）彈性調整需要的 shared memory 用量，而不必為每種可能大小各自寫一個模板特化版本（雖然 matrixMul 用的「模板參數 `BLOCK_SIZE`」寫法也能達到類似彈性，但需要編譯期就決定；動態 shared memory 則允許純執行期決定）。

## 二、SDK 計時工具的標準起手式

```cuda
StopWatchInterface *timer = 0;
sdkCreateTimer(&timer);
sdkStartTimer(&timer);
... // 執行要計時的工作
sdkStopTimer(&timer);
printf("Processing time: %f (ms)\n", sdkGetTimerValue(&timer));
sdkDeleteTimer(&timer);
```
`StopWatchInterface`／`sdkCreateTimer`／`sdkStartTimer`／`sdkStopTimer`／`sdkGetTimerValue`／`sdkDeleteTimer` 這組函式來自官方範例共用的 `helper_functions.h`（CPU 端計時工具，與 GPU 端的 `cudaEvent_t` 計時機制互補——見 [[CUDA125-SMP-0Intro-03-asyncAPI]]），在整個 `cuda-samples` 倉庫中反覆出現，是撰寫新範例時最常見的樣板程式碼之一。本範例把這組標準起手式連同 `findCudaDevice()`（自動挑選最佳裝置）、`extern "C" computeGold()`（CPU 參考驗證，見 [[CUDA125-SMP-0Intro-24-cppIntegration]]）打包在一起，構成一份可以直接複製貼上、改寫核心運算邏輯即可產生新範例的完整骨架。

## 三、作為學習素材的定位

與其把這篇當作一個有獨立技術主題的範例，更適合將它當成「CUDA 官方範例共通樣板」的參考範本：日後若需要快速搭建一個新的小型 CUDA 測試程式（驗證某個 kernel 邏輯、量測某段程式碼的 GPU 執行時間），可以直接從這份骨架出發，省去重新設計計時、裝置選擇、CPU 驗證等週邊程式碼的時間。

## 相關筆記

- [[CUDA125-SMP-0Intro-05-matrixMul]]（固定大小 shared memory 寫法對照）
- [[CUDA125-SMP-0Intro-24-cppIntegration]]（gold reference 驗證模式）
