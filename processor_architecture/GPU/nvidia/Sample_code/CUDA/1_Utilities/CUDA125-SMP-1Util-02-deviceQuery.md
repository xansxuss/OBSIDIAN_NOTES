---
title: CUDA Samples 12.5 範例解析 - 1_Utilities/deviceQuery
source: cuda-samples-12.5/Samples/1_Utilities/deviceQuery/deviceQuery.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 用cudaGetDeviceProperties列印GPU完整硬體規格的診斷工具，常用於驗證CUDA安裝與確認裝置能力
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/1_Utilities
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DeviceQuery
  - RuntimeAPI
---

# 1_Utilities/deviceQuery 原始碼解析

> 檔案：`deviceQuery.cpp`。是最常被開發者拿來**驗證 CUDA 安裝是否成功**的範例——幾乎每個 CUDA 開發環境設定完後，第一件事就是編譯並執行這個範例，確認驅動程式與 Runtime 版本相符、GPU 能被正確偵測。

## 一、cudaGetDeviceProperties——一次查詢全部硬體規格

```cpp
int deviceCount;
cudaGetDeviceCount(&deviceCount);
for (int dev = 0; dev < deviceCount; ++dev) {
  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, dev);
  printf("Device %d: \"%s\"\n", dev, deviceProp.name);
  // deviceProp.major/.minor → Compute Capability
  // deviceProp.totalGlobalMem → 顯示記憶體總量
  // deviceProp.multiProcessorCount → SM數量
  // deviceProp.clockRate / .memoryClockRate → 核心/記憶體時脈
  // deviceProp.maxTexture1D/2D/3D[...] → 各維度紋理上限
  // deviceProp.totalConstMem / .sharedMemPerBlock → 各記憶體層級容量
}
```
`cudaGetDeviceProperties()` 是 Runtime API 查詢裝置規格的核心函式——把裝置的所有硬體屬性一次填進 `cudaDeviceProp` 結構體（名稱、Compute Capability、記憶體容量、SM數量、時脈、各種資源上限等），程式只需呼叫一次就能取得完整規格，不需逐項個別查詢。

## 二、Driver 版本 vs Runtime 版本——常見的版本混淆澄清

```cpp
int driverVersion = 0, runtimeVersion = 0;
cudaDriverGetVersion(&driverVersion);
cudaRuntimeGetVersion(&runtimeVersion);
printf("  CUDA Driver Version / Runtime Version          %d.%d / %d.%d\n", ...);
```
這兩個版本常被初學者混淆：**Driver Version** 是系統安裝的 NVIDIA 顯示卡驅動程式所支援的最高 CUDA 版本（向下相容，驅動版本必須 ≥ 程式所需的 Runtime 版本）；**Runtime Version** 是編譯這支程式時連結的 CUDA Runtime函式庫版本。這組對照正是 [[CUDA125-SMP-0Intro-37-simpleDrvRuntime]] 筆記提到「Runtime API 是 Driver API 的包裝層」這個關係在版本號碼上的具體體現——Driver 永遠是底層、向下相容的那一層。

## 三、CUDA Cores 數量的推算——_ConvertSMVer2Cores

```cpp
printf("  (%03d) Multiprocessors, (%03d) CUDA Cores/MP:    %d CUDA Cores\n",
       deviceProp.multiProcessorCount,
       _ConvertSMVer2Cores(deviceProp.major, deviceProp.minor),
       _ConvertSMVer2Cores(deviceProp.major, deviceProp.minor) * deviceProp.multiProcessorCount);
```
`cudaDeviceProp` 本身**不直接提供**「每個 SM 有幾個 CUDA Core」這項資訊（因為這是架構相關的衍生知識，不是查詢得到的硬體暫存器數值），因此 helper 函式 `_ConvertSMVer2Cores()`（定義在 `helper_cuda.h`）內部維護一份「Compute Capability → 每SM核心數」的對照表，依 `major.minor` 查表換算——這也是為何每次 NVIDIA 推出新架構，這份 helper 表都需要更新的原因。

## 相關筆記

- [[CUDA125-SMP-1Util-03-deviceQueryDrv]]（同樣功能，改用 Driver API 的 `cuDeviceGetAttribute()` 逐項查詢）
- [[CUDA125-SMP-0Intro-37-simpleDrvRuntime]]（Driver/Runtime API 關係的完整說明）
