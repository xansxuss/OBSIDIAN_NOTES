---
title: CUDA Samples 12.5 範例解析 - 1_Utilities/deviceQueryDrv
source: cuda-samples-12.5/Samples/1_Utilities/deviceQueryDrv/deviceQueryDrv.cpp
author: NVIDIA
published:
created: 2026-12-11
description: deviceQuery的Driver API版本，用cuDeviceGetAttribute搭配CU_DEVICE_ATTRIBUTE_*逐項查詢硬體規格
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/1_Utilities
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DeviceQuery
  - DriverAPI
---

# 1_Utilities/deviceQueryDrv 原始碼解析

> 檔案：`deviceQueryDrv.cpp`。是 [[CUDA125-SMP-1Util-02-deviceQuery]] 的 **Driver API 版本**——查詢結果完全相同，但取得方式從「一次填滿整個結構體」變成「逐項指定屬性查詢」，再次體現 Driver API 一貫的設計風格。

## 一、cuDeviceGetAttribute——逐項查詢取代一次性結構體

```cpp
int major, minor;
cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

char deviceName[256];
cuDeviceGetName(deviceName, 256, dev);

int driverVersion;
cuDriverGetVersion(&driverVersion);
```
與 Runtime API 的 `cudaGetDeviceProperties()` 一次填滿整個 `cudaDeviceProp` 結構體不同，Driver API 用 `cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_XXX, dev)` 這個通用函式，每次呼叫只查詢**一項**屬性，要查詢的屬性用一個巨大的列舉值（`CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR`、`CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`、`CU_DEVICE_ATTRIBUTE_CLOCK_RATE`……）指定。這個設計讓 Driver API 在新增硬體屬性時，只需要新增一個列舉值與對應的驅動程式內部實作，不需要修改公開結構體的二進位版面（ABI），對驅動程式的向前相容性更友善——這點與 Runtime API 的 `cudaDeviceProp` 結構體（每次新增欄位都要擔心跨版本 ABI 相容性）形成鮮明對比。

## 二、泛型 helper 包裝查詢——getCudaAttribute<T>

```cpp
template <class T>
inline void getCudaAttribute(T *attribute, CUdevice_attribute device_attribute, int device) {
  checkCudaErrors(cuDeviceGetAttribute(attribute, device_attribute, device));
}

getCudaAttribute<int>(&multiProcessorCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
getCudaAttribute<int>(&clockRate, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
getCudaAttribute<int>(&memoryClock, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
```
程式用一個簡單的 C++ 模板函式 `getCudaAttribute<T>()` 包裝 `cuDeviceGetAttribute()`，讓後續幾十次查詢呼叫看起來更簡潔一致——這是一個很小但很實用的 C++ 模板應用範例：模板參數 `T` 只是為了讓同一個包裝函式能通用地接受 `int*`、`size_t*` 等不同型別的輸出指標，本身不涉及任何 CUDA 特有限制，純粹是一般 C++ 的程式碼精簡手法。

## 三、與 Runtime 版本的查詢結果對照

兩篇查出的資訊完全一致（Compute Capability、SM 數量、時脈、記憶體匯流排寬度、各維度紋理上限、shared memory/register 上限等），唯一差異在於**取得方式**：Runtime API 版本是一次性的結構體填充（適合「我想要全部資訊」的場景），Driver API 版本是逐項查詢（適合「只想查某幾項特定屬性，不想負擔其餘欄位查詢成本」的場景，或是需要查詢一個尚未被加進 `cudaDeviceProp` 結構體、但已有對應 `CU_DEVICE_ATTRIBUTE_*` 列舉值的較新屬性）。

## 相關筆記

- [[CUDA125-SMP-1Util-02-deviceQuery]]（Runtime API 版本，一次性結構體查詢）
- [[CUDA125-SMP-0Intro-02-vectorAddDrv]]（Driver API 基礎慣例：先 `cuInit()`/`cuDeviceGet()` 才能進行任何查詢）
