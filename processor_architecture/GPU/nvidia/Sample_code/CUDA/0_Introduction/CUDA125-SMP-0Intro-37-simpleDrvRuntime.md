---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleDrvRuntime
source: cuda-samples-12.5/Samples/0_Introduction/simpleDrvRuntime/simpleDrvRuntime.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 示範在同一支程式中混用Driver API(context/module/launch)與Runtime API(cudaMalloc/cudaMemcpyAsync)，兩套API可共用同一個CUcontext與stream
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DriverAPI
  - RuntimeAPI
  - APIInterop
---

# 0_Introduction/simpleDrvRuntime 原始碼解析

> 檔案：`simpleDrvRuntime.cpp`。[[CUDA125-SMP-0Intro-01-vectorAdd]]／[[CUDA125-SMP-0Intro-02-vectorAddDrv]] 兩篇分別示範了 Runtime API 與 Driver API **各自獨立**完成 vectorAdd 的完整流程；本範例則示範這**兩套 API 其實可以在同一支程式中混用**——用 Driver API 負責 context 建立與 kernel 載入/啟動，同時用 Runtime API 負責記憶體配置與資料搬移，兩者共用同一個執行環境，不會互相衝突。

## 一、Driver API 負責 Context 建立與 Kernel 載入

```cpp
CUdevice cuDevice;
CUcontext cuContext;
CUmodule cuModule = 0;
CUfunction vecAdd_kernel;

cuInit(0);
cuDevice = findCudaDevice(argc, (const char **)argv);
cuCtxCreate(&cuContext, 0, cuDevice);                 // Driver API 明確建立context

cuModuleLoadData(&cuModule, fatbin.str().c_str());     // 載入預編譯的fatbin
cuModuleGetFunction(&vecAdd_kernel, cuModule, "VecAdd_kernel");
```
與 [[CUDA125-SMP-0Intro-02-vectorAddDrv]] 的流程完全一致：`cuInit`→`cuCtxCreate`→`cuModuleLoadData`→`cuModuleGetFunction`，這部分由程式設計者手動、明確地掌控 context 的生命週期。

## 二、Runtime API 負責記憶體管理

```cpp
cudaMallocHost(&h_A, size);           // Runtime API：配置pinned host記憶體
cudaMalloc((void **)(&d_A), size);    // Runtime API：配置裝置記憶體
cudaMemcpyAsync(d_A, h_A, size, cudaMemcpyHostToDevice, stream);  // Runtime API：非同步搬移

cuLaunchKernel(vecAdd_kernel, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1,
              0, stream, args, NULL);   // Driver API：啟動kernel，但用的是Runtime API配置的指標與stream！

cudaMemcpyAsync(h_C, d_C, size, cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
```
關鍵之處在於：`cuLaunchKernel()`（Driver API 函式）直接接收 `cudaMalloc()`（Runtime API 函式）配置出來的裝置指標 `d_A`/`d_B`/`d_C`，以及用一般 `cudaStream_t stream`（而非 `CUstream`）建立的 stream——這證明**兩套 API 底層操作的是同一份裝置記憶體位址空間與同一個執行環境**，Runtime API 配置的資源可以直接交給 Driver API 的函式使用，反之亦然，不需要額外的轉換或橋接層。

## 三、為什麼這能行得通——Runtime API 是 Driver API 的包裝層

CUDA Runtime API（`cudaMalloc`/`cudaMemcpy`/`<<<...>>>` 等，一般 CUDA 教學最先接觸的那一套）本質上是建構在 Driver API 之上的一層**簡化包裝**——當程式第一次呼叫任何 Runtime API 函式時，Runtime 會在背後自動建立一個 **primary context**（裝置的預設/主要 context），後續所有 Runtime API 呼叫都隱含地在這個 primary context 下運作。本範例則是先用 Driver API 明確呼叫 `cuCtxCreate()` 建立 context，讓 Runtime API 的呼叫沿用這個已存在的 context（Runtime API 偵測到目前執行緒已有一個作用中 context 時，會直接使用它，而非另外建立 primary context）——這正是「Driver API 更底層、更明確；Runtime API 更簡化、多數細節自動處理」這一層級關係的具體證明：兩者操作的是同一套底層機制，差別只在於要不要讓程式設計者手動介入 context 這類細節的管理。

## 四、實務意義——漸進式採用 Driver API

這種混用模式在實務上很有價值：一個原本完全用 Runtime API 撰寫的既有專案，若因為某個特殊需求（例如需要在執行期動態切換不同的已編譯模組、或需要精細控制 context 的建立時機與參數）而需要用到 Driver API 的某個特定功能，**不需要把整支程式改寫成純 Driver API 風格**——可以只在需要的那個環節（如本範例的 context 建立與 kernel 載入/啟動）引入 Driver API 呼叫，其餘記憶體管理等部分繼續沿用熟悉的 Runtime API 寫法。

## 相關筆記

- [[CUDA125-SMP-0Intro-01-vectorAdd]]（純 Runtime API 版本的 vectorAdd）
- [[CUDA125-SMP-0Intro-02-vectorAddDrv]]（純 Driver API 版本的 vectorAdd，兩種參數傳遞方式）
