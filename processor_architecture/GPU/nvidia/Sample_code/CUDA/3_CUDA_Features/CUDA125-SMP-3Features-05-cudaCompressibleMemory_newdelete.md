---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/cudaCompressibleMemory + newdelete
source: cuda-samples-12.5/Samples/3_CUDA_Features/cudaCompressibleMemory/, newdelete/
author: NVIDIA
published:
created: 2026-12-11
description: cuMemCreate設定CU_MEM_ALLOCATION_COMP_GENERIC配置可壓縮記憶體節省頻寬，以及裝置端C++ new/delete與虛擬函式的動態物件配置
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CompressibleMemory
  - VirtualMemoryManagement
  - DeviceSideNewDelete
  - VirtualFunction
---

# 3_CUDA_Features/cudaCompressibleMemory + newdelete 原始碼解析

## 一、cudaCompressibleMemory——配置可被GPU硬體自動壓縮的記憶體

```cpp
CUmemAllocationProp prop = {};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
prop.location.id = currentDevice;
if (UseCompressibleMemory)
  prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;   // 關鍵：要求這塊記憶體支援硬體壓縮

size_t granularity;
cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
size = ((size - 1) / granularity + 1) * granularity;   // 壓縮記憶體有自己的對齊粒度要求，需先對齊
cuMemAddressReserve(&dptr, size, 0, 0, 0);               // 保留虛擬位址空間
CUmemGenericAllocationHandle allocationHandle;
cuMemCreate(&allocationHandle, size, &prop, 0);           // 實際配置實體記憶體，並嘗試套用壓縮屬性

// 驗證：並非所有裝置/情境都支援，配置完成後需要查詢確認是否真的拿到壓縮記憶體
CUmemAllocationProp allocationProp = {};
cuMemGetAllocationPropertiesFromHandle(&allocationProp, allocationHandle);
if (allocationProp.allocFlags.compressionType != CU_MEM_ALLOCATION_COMP_GENERIC) {
  printf("Could not allocate compressible memory... so waiving execution\n");
}
```
本範例建立在 [[CUDA125-SMP-0Intro-39-vectorAddMMAP]] 介紹的虛擬記憶體管理 API（`cuMemAddressReserve`/`cuMemCreate`/`cuMemMap`）之上，額外示範如何要求配置**可壓縮記憶體（compressible memory）**——這是某些 NVIDIA GPU 支援的硬體特性：GPU 的記憶體控制器能對特定模式的資料（常見於具有大量重複值或規律結構的資料，如 z-buffer 深度緩衝區、某些稀疏資料）自動進行無損壓縮後再寫入 DRAM，讀取時再自動解壓縮，藉此**降低實際消耗的記憶體頻寬**（不是省容量，而是省頻寬：同樣的邏輯資料量，壓縮後搬運的實際位元組數變少）。由於是否真能取得壓縮記憶體取決於裝置與驅動支援度，`cuMemGetAllocationPropertiesFromHandle()` 用來在配置完成後**驗證**實際是否拿到壓縮屬性，而不能只憑配置時有沒有出錯來判斷。範例中的 `saxpy.cu` 進一步示範在某些情境下，可壓縮緩衝區只能透過 `cudaMemcpy` 初始化內容（不能直接在 kernel 內逐元素寫入初始化），這是實際使用壓縮記憶體時需要留意的限制細節。

## 二、newdelete——裝置端C++動態記憶體配置與多型（虛擬函式）

```cuda
__global__ void vectorCreate(Container<int> **g_container, int max_size) {
  *g_container = new Vector<int>(max_size);   // kernel內直接用C++的new運算子，在裝置端堆積(heap)上動態配置物件
}

__global__ void containerFill(Container<int> **g_container) {
  // 透過基底類別指標Container<int>呼叫，實際執行的是Vector<int>的覆寫實作——虛擬函式/多型在裝置端同樣可用
}

__global__ void containerDelete(Container<int> **g_container) {
  delete *g_container;   // kernel內用delete釋放先前配置的物件
}
```
自 CUDA 4.0 起，裝置端程式碼可以使用 C++ 的 `new`／`delete` 運算子在 GPU 的**裝置端堆積**上動態配置／釋放記憶體，也支援虛擬函式（`virtual`）帶來的多型行為——也就是說，可以在 kernel 內像一般 host 端 C++ 程式一樣寫物件導向程式碼：定義抽象基底類別 `Container<T>`、具體子類別 `Vector<T>`，透過基底類別指標呼叫方法，實際執行的是子類別覆寫過的版本。使用前需要先用 `cudaDeviceSetLimit(cudaLimitMallocHeapSize, ...)` 設定裝置端堆積大小上限（範例中設為 128 MB），因為裝置端堆積是一塊獨立管理、大小有限的記憶體區域，與一般透過 `cudaMalloc` 配置的全域記憶體是分開的。

範例也示範了 **placement new**（`new (s_buffer) Vector<int>(...)`）：把物件直接建構在**既有的一塊記憶體**（本例中是共享記憶體 `s_buffer`）上，而非讓 `new` 自己去堆積配置新記憶體——這讓物件能受惠於共享記憶體的低延遲存取特性，同時仍享有 C++ 建構子/解構子帶來的物件初始化便利性，是裝置端 C++ 程式設計中混合「手動記憶體佈局控制」與「物件導向語法」的實用技巧。

## 相關筆記

- [[CUDA125-SMP-0Intro-39-vectorAddMMAP]]（虛擬記憶體管理API基礎，本篇可壓縮記憶體是其延伸應用）
- 本分類的 memMapIPCDrv、ptxjit 另有獨立筆記，同屬 Driver API 進階記憶體管理與執行期編譯主題
