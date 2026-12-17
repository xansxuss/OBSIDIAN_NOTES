---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleZeroCopy
source: cuda-samples-12.5/Samples/0_Introduction/simpleZeroCopy/simpleZeroCopy.cu
author: NVIDIA
published:
created: 2026-12-11
description: zero-copy範例，用cudaHostAlloc(cudaHostAllocMapped)+cudaHostGetDevicePointer讓kernel直接存取主機記憶體，完全省略cudaMemcpy
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ZeroCopy
  - MappedMemory
  - cudaHostAlloc
---

# 0_Introduction/simpleZeroCopy 原始碼解析

> 檔案：`simpleZeroCopy.cu`。示範 **zero-copy（零拷貝）記憶體**技術——讓 kernel 直接透過 PCIe 匯流排存取主機（CPU）記憶體，完全跳過 `cudaMemcpy`／`cudaMemcpyAsync` 這個顯式複製步驟。概念與既有筆記 `edge_AI/zero_copy`、`edge_AI/architecture/cpu_gpu_coordination` 相關，本範例補齊 **Runtime API 層級**的具體實作方式。

## 一、Zero-Copy 的兩個必要條件

```cuda
cudaGetDeviceProperties(&deviceProp, idev);
if (!deviceProp.canMapHostMemory) { ... exit ... }   // 條件一：裝置須支援 mapped memory
cudaSetDeviceFlags(cudaDeviceMapHost);                // 條件二：啟用該能力（須在任何 context 建立前設定）
```
並非所有裝置都支援零拷貝，必須先用 `cudaGetDeviceProperties()` 查詢 `canMapHostMemory` 欄位確認硬體支援；確認支援後，`cudaSetDeviceFlags(cudaDeviceMapHost)` 這個旗標告知 Runtime「這次的 context 將會用到記憶體映射」——此設定**必須在任何 CUDA context 實際建立之前**完成（與 [[CUDA125-SMP-0Intro-04-simpleStreams]] 中提到的規則相同）。

## 二、配置可映射的主機記憶體——兩種方式

**方式一：`cudaHostAlloc` 直接配置（本範例預設路徑）**
```cuda
flags = cudaHostAllocMapped;
cudaHostAlloc((void **)&a, bytes, flags);
```
`cudaHostAllocMapped` 旗標讓這塊新配置的鎖頁記憶體同時具備「可被裝置映射」的屬性，是取得零拷貝記憶體最直接的方式。

**方式二：`malloc` + `cudaHostRegister`（`--use_generic_memory` 選項路徑）**
```cuda
a_UA = (float *)malloc(bytes + MEMORY_ALIGNMENT);
a = (float *)ALIGN_UP(a_UA, MEMORY_ALIGNMENT);    // 對齊到 4K 邊界
cudaHostRegister(a, bytes, cudaHostRegisterMapped);
```
與 [[CUDA125-SMP-0Intro-04-simpleStreams]] 的 `AllocateHostMemory` 手法相同：先用一般 `malloc` 配置、手動對齊到 `MEMORY_ALIGNMENT`（4096 bytes，對應分頁大小），再用 `cudaHostRegister` 搭配 `cudaHostRegisterMapped` 旗標將既有記憶體區域註冊為可映射——適合整合進已經用標準 C 記憶體管理的既有程式碼。

## 三、核心步驟——取得裝置可見的指標

```cuda
float *d_a, *d_b, *d_c;  // 裝置端看到的指標（與 a/b/c 指向同一塊實體記憶體）
cudaHostGetDevicePointer((void **)&d_a, (void *)a, 0);
cudaHostGetDevicePointer((void **)&d_b, (void *)b, 0);
cudaHostGetDevicePointer((void **)&d_c, (void *)c, 0);

vectorAddGPU<<<grid, block>>>(d_a, d_b, d_c, nelem);  // 直接把這些指標傳給 kernel
```
這是整個零拷貝機制的**關鍵呼叫**：`cudaHostGetDevicePointer()` 把一塊已經映射好的主機記憶體位址 `a`，轉換成 kernel 能夠使用的「裝置端等效指標」`d_a`（第三個參數 `flags` 保留供未來使用，目前須傳 0）。注意 `a` 與 `d_a` **指向同一塊實體記憶體**，只是分別是 CPU 與 GPU 各自位址空間中看到的位址表示法。之後 kernel 直接用 `d_a`/`d_b`/`d_c` 操作——`vectorAddGPU` 這個 kernel 本身的程式碼與 [[CUDA125-SMP-0Intro-01-vectorAdd]] 完全相同，差異完全在於傳入的指標指向的是映射過的主機記憶體，而非一般 `cudaMalloc` 配置的裝置記憶體；整個流程中完全沒有出現任何 `cudaMemcpy`／`cudaMemcpyAsync` 呼叫。

## 四、適用情境與效能取捨

零拷貝省去了顯式複製的程式碼與延遲，但 kernel 每次存取這塊「主機記憶體」時，實際上是透過 PCIe 匯流排即時搬運資料（而非像一般裝置記憶體般享有 GPU 本地的高頻寬），因此**只適合資料量小、存取次數少、或每個元素只需讀寫一次**的情境（例如本範例的向量加法——每個元素只被讀一次、寫一次）；若 kernel 會對同一塊資料做多次重複存取（例如迭代式演算法），一般做法仍是用 `cudaMemcpy` 先搬進裝置記憶體，讓後續運算享受裝置記憶體的高頻寬，此時零拷貝反而會因為重複的 PCIe 傳輸而更慢。在整合式架構（如 Jetson 系列 SoC，CPU 與 GPU 共享實體記憶體）上，零拷貝的效益又不同——相關討論見既有筆記 `edge_AI/zero_copy`。

## 相關筆記

- [[CUDA125-SMP-0Intro-01-vectorAdd]]
- [[CUDA125-SMP-0Intro-04-simpleStreams]]
- `edge_AI/zero_copy`、`edge_AI/architecture/cpu_gpu_coordination`（既有筆記）
