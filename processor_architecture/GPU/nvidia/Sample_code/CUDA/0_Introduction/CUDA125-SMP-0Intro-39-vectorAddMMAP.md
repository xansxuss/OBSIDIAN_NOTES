---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/vectorAddMMAP
source: cuda-samples-12.5/Samples/0_Introduction/vectorAddMMAP/multidevicealloc_memmap.cpp, vectorAddMMAP.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 示範CUDA 10.2+虛擬記憶體管理(VMM)API，手動拆分四步驟(保留VA空間/實體配置/映射/設定存取權限)，將一塊連續虛擬位址條紋化分散配置到多張GPU
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - VirtualMemoryManagement
  - cuMemMap
  - MultiGPU
---

# 0_Introduction/vectorAddMMAP 原始碼解析

> 檔案：`multidevicealloc_memmap.cpp`（核心配置函式 `simpleMallocMultiDeviceMmap`）＋ `vectorAddMMAP.cpp`。示範 CUDA 10.2 起引入的**虛擬記憶體管理（Virtual Memory Management, VMM）API**——把一般 `cudaMalloc()`／`cuMemAlloc()` 這種「配置記憶體」的單一動作，拆解成**保留虛擬位址空間、實體記憶體配置、映射、存取權限設定**四個獨立步驟，讓程式能更精細地控制記憶體配置細節，本範例用它實作一塊**連續虛擬位址、但實體條紋化（striped）分散在多張 GPU 上**的記憶體區域。

## 一、為什麼需要拆解——一般配置 API 做不到的事

一般 `cudaMalloc()` 是把「決定要用哪塊虛擬位址」與「實際配置哪一張裝置上的實體記憶體」這兩件事綁在一起、一次完成，程式設計者無法介入中間過程。VMM API 把這個過程拆開，讓程式能做到一些一般 API 無法表達的配置方式——本範例的目標是：配置一塊**單一、連續的虛擬位址範圍**，但實際的實體記憶體平均分散（條紋化）配置在**多張不同的 GPU** 上，讓程式碼可以用單一指標存取，底層卻橫跨多張裝置的實體記憶體。

## 二、VMM API 四步驟

```cpp
// 步驟0：先查詢每個參與裝置的最小配置粒度(granularity)需求，決定對齊大小
CUmemAllocationProp prop = {};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
prop.location.id = residentDevices[idx];
cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);

// 步驟1：保留一塊連續的「虛擬位址空間」——此時還沒有對應任何實體記憶體
cuMemAddressReserve(dptr, size, align, 0, 0);

// 針對每一張參與的GPU，各自：
for (每個 residentDevices[idx]) {
  // 步驟2：在這張裝置上實際配置一塊實體記憶體，取得一個「配置控制代碼」(handle)
  CUmemGenericAllocationHandle allocationHandle;
  cuMemCreate(&allocationHandle, stripeSize, &prop, 0);

  // 步驟3：把這塊實體記憶體「映射」到前面保留的虛擬位址空間中的對應區段
  cuMemMap(*dptr + (stripeSize * idx), stripeSize, 0, allocationHandle, 0);

  // 映射完成後，handle本身不再需要（底層配置會因映射而保持存活）
  cuMemRelease(allocationHandle);
}

// 步驟4：設定哪些裝置有權限存取這塊虛擬位址範圍
cuMemSetAccess(*dptr, size, &accessDescriptors[0], mappingDevices.size());
```
四個步驟的分工：`cuMemAddressReserve()` 只保留虛擬位址、不涉及任何實體記憶體；`cuMemCreate()` 在**指定的某一張裝置**上實際配置一塊實體記憶體，回傳一個與虛擬位址無關的抽象控制代碼；`cuMemMap()` 把這個實體配置「貼」到虛擬位址空間中的某一段範圍，這一步才真正建立「虛擬位址 → 實體記憶體」的對應關係；`cuMemSetAccess()` 則獨立控制哪些裝置（可能包括沒有實體記憶體在此、純粹透過 P2P 存取的裝置）有權限讀寫這塊虛擬位址——這呼應 [[CUDA125-SMP-0Intro-07-simpleP2P]] 中 `cudaDeviceEnablePeerAccess()` 的精神，但給予更細粒度（可針對特定虛擬位址範圍、而非整個裝置）的存取權限控制。

## 三、條紋化（striping）——單一指標橫跨多張 GPU 的實體記憶體

```cpp
size = round_up(size, residentDevices.size() * min_granularity);
stripeSize = size / residentDevices.size();   // 每張裝置分攤相同大小的一條

for (idx = 0; idx < residentDevices.size(); idx++) {
  prop.location.id = residentDevices[idx];
  cuMemCreate(&allocationHandle, stripeSize, &prop, 0);     // 在第idx張裝置上配置一條
  cuMemMap(*dptr + (stripeSize * idx), stripeSize, 0, allocationHandle, 0);  // 映射到虛擬位址的第idx段
}
```
把要求的總大小平均切成 `residentDevices.size()` 條（stripe），第 `idx` 條實際配置在第 `idx` 張裝置上、映射到虛擬位址 `dptr + stripeSize*idx` 開始的區段——整塊虛擬位址範圍 `[dptr, dptr+size)` 對程式而言是**連續、單一的一塊記憶體**（可以用一般指標運算存取），但其背後實體記憶體其實分散橫跨在多張實體 GPU 上。這種手法常用於需要單一邏輯位址空間、但資料量大到必須分散儲存在多張裝置（例如大型模型參數、超大型資料集）的進階多 GPU 應用場景，相較 [[CUDA125-SMP-0Intro-08-simpleMultiGPU]] 中「每張裝置各自獨立配置、程式明確管理多個獨立指標」的傳統多 GPU 模式，提供了更接近「單一大記憶體」抽象的使用體驗。

## 四、資源釋放的對稱性

```cpp
cuMemUnmap(dptr, size);        // 解除虛擬位址與實體記憶體的映射
cuMemAddressFree(dptr, size);  // 釋放虛擬位址空間本身，供未來cuMemAddressReserve重複使用
```
釋放順序與配置順序對稱：先 `cuMemUnmap()` 解除映射（底層實體記憶體在所有映射都解除後才真正釋放），再 `cuMemAddressFree()` 歸還虛擬位址空間——這種「配置/釋放都拆成多個獨立步驟」的設計，正是 VMM API 相較傳統 `cudaMalloc()`/`cudaFree()` 多付出的複雜度代價，換取的是前述的精細控制彈性。

## 相關筆記

- [[CUDA125-SMP-0Intro-07-simpleP2P]]（傳統裝置層級的 Peer-to-Peer 存取權限設定）
- [[CUDA125-SMP-0Intro-08-simpleMultiGPU]]（傳統多GPU模式：每裝置獨立指標+獨立stream對照）
