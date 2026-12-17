---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleTextureDrv
source: cuda-samples-12.5/Samples/0_Introduction/simpleTextureDrv/simpleTextureDrv.cpp
author: NVIDIA
published:
created: 2026-12-11
description: simpleTexture的Driver API版本，示範cuArrayCreate/CUDA_ARRAY_DESCRIPTOR/cuTexObjectCreate等Driver API對應的紋理配置函式
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DriverAPI
  - Texture
---

# 0_Introduction/simpleTextureDrv 原始碼解析

> 檔案：`simpleTextureDrv.cpp`。是 [[CUDA125-SMP-0Intro-15-simpleTexture]] 的 **Driver API 版本**——與 [[CUDA125-SMP-0Intro-02-vectorAddDrv]]／[[CUDA125-SMP-0Intro-28-matrixMulDrv]] 相同精神，把 Runtime API 的紋理配置函式（`cudaMallocArray`、`cudaCreateTextureObject`）換成對應的 Driver API 版本（`cuArrayCreate`、`cuTexObjectCreate`）。本篇只記錄 Driver API 版本特有的語法差異，紋理取樣的核心概念已在 [[CUDA125-SMP-0Intro-15-simpleTexture]] 詳述，不重複。

## 一、CUDA_ARRAY_DESCRIPTOR——結構體取代函式參數

```cpp
CUarray cu_array;
CUDA_ARRAY_DESCRIPTOR desc;
desc.Format = CU_AD_FORMAT_FLOAT;     // 對應Runtime API的cudaChannelFormatDesc
desc.NumChannels = 1;
desc.Width = width;
desc.Height = height;
cuArrayCreate(&cu_array, &desc);       // 對應cudaMallocArray()
```
Runtime API 的 `cudaMallocArray(&cuArray, &channelDesc, width, height)` 把「格式描述」與「尺寸」分開用獨立參數傳入；Driver API 的 `cuArrayCreate()` 則把所有配置資訊打包進單一個 `CUDA_ARRAY_DESCRIPTOR` 結構體（`Format`/`NumChannels`/`Width`/`Height` 欄位）——這是 Driver API 一貫的風格：傾向用明確的結構體封裝參數，而非一長串函式參數，相較 Runtime API 的呼叫更囉嗦，但也更明確地呈現所有可調整的欄位。

## 二、CUDA_MEMCPY2D——結構體描述二維資料搬移

```cpp
CUDA_MEMCPY2D copyParam;
memset(&copyParam, 0, sizeof(copyParam));
copyParam.dstMemoryType = CU_MEMORYTYPE_ARRAY;
copyParam.dstArray = cu_array;
copyParam.srcMemoryType = CU_MEMORYTYPE_HOST;
copyParam.srcHost = h_data;
copyParam.srcPitch = width * sizeof(float);
copyParam.WidthInBytes = copyParam.srcPitch;
copyParam.Height = height;
cuMemcpy2D(&copyParam);                 // 對應cudaMemcpyToArray()
```
對應 Runtime API 的 `cudaMemcpyToArray()`，Driver API 版本同樣用結構體（`CUDA_MEMCPY2D`）描述來源與目的地的記憶體型態（`srcMemoryType`/`dstMemoryType`，分別標記為 host 或 array）、指標、跨距（pitch）、搬移範圍——這種「用同一個結構體、依 `MemoryType` 欄位決定來源/目的地解讀方式」的設計，讓 `cuMemcpy2D()` 能用單一函式處理 host↔device、device↔array 等各種組合的二維資料搬移。

## 三、cuTexObjectCreate——Driver API 版本的紋理物件建立

```cpp
CUtexObject TexObject;
CUDA_RESOURCE_DESC ResDesc;
memset(&ResDesc, 0, sizeof(CUDA_RESOURCE_DESC));
ResDesc.resType = CU_RESOURCE_TYPE_ARRAY;
ResDesc.res.array.hArray = cu_array;

CUDA_TEXTURE_DESC TexDesc;
memset(&TexDesc, 0, sizeof(CUDA_TEXTURE_DESC));
// 設定 filterMode/addressMode/normalizedCoords 等欄位...

cuTexObjectCreate(&TexObject, &ResDesc, &TexDesc, NULL);  // 對應cudaCreateTextureObject()
```
`CUDA_RESOURCE_DESC`／`CUDA_TEXTURE_DESC` 與 Runtime API 的 `cudaResourceDesc`／`cudaTextureDesc` 結構體欄位幾乎一一對應（只是型別名稱前綴從 `cuda` 換成 `CUDA_`，枚舉值從 `cudaResourceTypeArray` 換成 `CU_RESOURCE_TYPE_ARRAY`），`cuTexObjectCreate()` 回傳的 `CUtexObject` 與 `cudaTextureObject_t` 在底層其實是**同一種型別**（都只是一個不透明的控制代碼數值）——這也解釋了為何 kernel 內部的 `tex2D<float>(tex, ...)` 呼叫語法完全不需要因為改用 Driver API 而改變：紋理物件一旦建立完成，無論是透過 Runtime API 或 Driver API 建立的，傳給 kernel 使用的方式是一致的。

## 四、傳參與啟動——與 vectorAddDrv/matrixMulDrv 一致

```cpp
void *args[5] = {&d_data, &width, &height, &angle, &TexObject};
cuLaunchKernel(transform, (width / block_size), ..., &args[0], NULL);
```
最終啟動 kernel 的方式與 [[CUDA125-SMP-0Intro-02-vectorAddDrv]] 介紹的 `void *args[]` 位址陣列寫法完全相同——`TexObject`（紋理物件控制代碼）像任何其他參數一樣，透過位址放進 `args` 陣列傳給 kernel，不需要任何特殊處理。

## 相關筆記

- [[CUDA125-SMP-0Intro-15-simpleTexture]]（Runtime API 版本：紋理取樣核心概念與 filterMode/addressMode 說明）
- [[CUDA125-SMP-0Intro-02-vectorAddDrv]]（Driver API 基礎：context/module/launch 完整流程）
- [[CUDA125-SMP-0Intro-28-matrixMulDrv]]（另一個 Driver API 版本範例對照）
