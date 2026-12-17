---
title: CUDA Samples 12.5 範例解析 - 4_CUDA_Libraries/simpleCUFFT + simpleCUFFT_MGPU + simpleCUFFT_2d_MGPU + simpleCUFFT_callback
source: cuda-samples-12.5/Samples/4_CUDA_Libraries/simpleCUFFT/, simpleCUFFT_MGPU/, simpleCUFFT_2d_MGPU/, simpleCUFFT_callback/
author: NVIDIA
published:
created: 2026-12-11
description: cuFFT函式庫做頻域卷積(FFT轉頻域→逐點相乘→反FFT)，多GPU版cufftXt API，以及用cuFFT Callback把逐點相乘直接融合進FFT kernel省去額外kernel呼叫
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/4_CUDA_Libraries
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - cuFFT
  - FFT
  - FrequencyDomainConvolution
  - MultiGPU
  - KernelFusion
---

# 4_CUDA_Libraries/cuFFT 系列範例解析（simpleCUFFT + 三個變體）

> **cuFFT** 是 NVIDIA 官方的 GPU 加速快速傅立葉轉換（FFT）函式庫。這四篇範例都圍繞同一個經典應用——**用FFT做頻域卷積**，差異在於單/多 GPU 以及是否使用 callback 機制融合計算步驟。

## 一、simpleCUFFT——頻域卷積的標準三步驟

```cuda
cufftPlan1d(&plan, new_size, CUFFT_C2C, 1);               // 建立一個FFT「計畫」，描述轉換的大小、型別等參數（計畫可重複使用，避免每次都重新規劃）
cufftExecC2C(plan, d_signal, d_signal, CUFFT_FORWARD);     // 把訊號從時域轉換到頻域（正向FFT）
cufftExecC2C(plan, d_filter_kernel, d_filter_kernel, CUFFT_FORWARD);  // 濾波器同樣轉換到頻域
ComplexPointwiseMulAndScale<<<32, 256>>>(d_signal, d_filter_kernel, new_size, 1.0f / new_size);  // 頻域中逐點相乘（並做正規化縮放）
cufftExecC2C(plan, d_signal, d_signal, CUFFT_INVERSE);      // 轉換回時域，得到卷積結果
```
時域中的卷積運算（`convolutionSeparable` 等範例中直接在空間域滑動視窗計算的做法）等價於頻域中的**逐點相乘**——這是訊號處理中的卷積定理。對於較大的濾波核心，直接在時域計算卷積的複雜度是 `O(n·k)`（n為訊號長度，k為濾波核心大小），而透過 FFT 轉換到頻域再逐點相乘、轉換回來的複雜度是 `O(n log n)`，當濾波核心較大時效率顯著提升。本範例展示這套標準三步驟流程：先用 `cufftPlan1d()` 建立一個「FFT 計畫（plan）」（封裝了轉換大小、資料型別等參數，讓同樣大小的多次轉換能重複使用這個計畫，省去重複規劃的開銷），把訊號與濾波器都用 `cufftExecC2C()` 轉換到頻域，用一個簡單的自訂 kernel（`ComplexPointwiseMulAndScale`）做逐點複數相乘，最後再轉換回時域。

## 二、simpleCUFFT_MGPU + simpleCUFFT_2d_MGPU——cufftXt多GPU擴充API

```cpp
cufftXtSetGPUs(plan_input, nGPUs, whichGPUs);                        // 指定這個FFT計畫要使用哪些GPU
cufftXtMalloc(plan_input, (cudaLibXtDesc **)&d_signal, CUFFT_XT_FORMAT_INPLACE);  // 在多張GPU上配置資料（函式庫自動依plan決定如何切分）
cufftXtMemcpy(plan_input, d_signal, h_padded_signal, CUFFT_COPY_HOST_TO_DEVICE); // 把host資料自動分散搬運到各GPU
// ...cufftXtExecDescriptor() 執行多GPU FFT...
```
**cufftXt** 是 cuFFT 針對多 GPU 的擴充 API 家族——與 [[CUDA125-SMP-4Libraries-02-cuBLASFamily]] 中 `simpleCUBLASXT` 類似的設計哲學：`cufftXtSetGPUs()` 讓程式指定計畫要使用的多張 GPU，之後 `cufftXtMalloc()`／`cufftXtMemcpy()`／`cufftXtExecDescriptor()` 等函式會自動依照資料規模把工作切分到多張卡，不需要程式設計者手動管理每張卡各自負責哪一部分資料、如何協調跨卡的 FFT 蝶形運算（FFT 演算法內部有需要跨資料不同部分交換資訊的步驟，這在多 GPU 情境下需要額外的跨裝置通訊，由 cufftXt 內部自動處理）。`2d_MGPU` 版本把同樣的多 GPU 擴充套用到二維 FFT／二維卷積，用於影像頻域處理等場景。

## 三、simpleCUFFT_callback——用Callback把逐點相乘「融合」進FFT kernel本身

```cuda
__device__ cufftCallbackLoadC myOwnCallbackPtr = ComplexPointwiseMulAndScale;   // 把一個裝置端函式註冊成callback

cufftCallbackLoadC hostCopyOfCallbackPtr;
cudaMemcpyFromSymbol(&hostCopyOfCallbackPtr, myOwnCallbackPtr, sizeof(hostCopyOfCallbackPtr));
cufftXtSetCallback(cb_plan, (void **)&hostCopyOfCallbackPtr, CUFFT_CB_LD_COMPLEX, 0);  // 告訴cuFFT「每次從記憶體載入資料時，先呼叫這個callback函式處理」
```
標準版的 `simpleCUFFT` 中，頻域相乘是一個**獨立的 kernel 呼叫**（`ComplexPointwiseMulAndScale<<<...>>>`），這表示資料需要先完整寫回全域記憶體、再被下一個 kernel（反向 FFT）重新讀入——多了一次不必要的記憶體寫入與讀取往返。`cufftCallback` 機制讓使用者能提供一個**裝置端函式（callback）**，註冊給 cuFFT 的執行階段，讓這個函式在 FFT 演算法內部「載入資料的那一刻」就順便被呼叫執行（本例中就是做逐點相乘），而不需要等 FFT 完全執行完、寫回記憶體後才用另一個獨立 kernel 處理——這是一種 **kernel 融合（kernel fusion）**技巧：把原本需要兩個獨立 kernel 才能完成的工作，融合進同一次 kernel 執行內部完成，省去中間一次完整的全域記憶體寫入/讀取往返，對於記憶體頻寬是瓶頸的應用能帶來實質效能提升。這與 [[CUDA125-SMP-3Features-02-bindlessTexture]] 的紋理物件、[[CUDA125-SMP-2Concepts-03-FunctionPointers]] 的裝置端函式指標有相通之處——都是把「資料」與「處理資料的邏輯（函式）」用 handle／指標的方式解耦合，讓函式庫能在內部彈性地嵌入使用者自訂邏輯。

## 相關筆記

- [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]]（空間域卷積的手寫實作，與本篇頻域卷積方法形成互補對照：濾波核心小用空間域，濾波核心大用頻域FFT法通常更快）
- [[CUDA125-SMP-4Libraries-02-cuBLASFamily]]（simpleCUBLASXT的多GPU自動切分設計，與本篇cufftXt系列是同一設計哲學在不同函式庫的體現）
- [[CUDA125-SMP-2Concepts-03-FunctionPointers]]（裝置端函式指標的基礎概念，cuFFT Callback是其在官方函式庫中讓使用者嵌入自訂邏輯的實際應用）
