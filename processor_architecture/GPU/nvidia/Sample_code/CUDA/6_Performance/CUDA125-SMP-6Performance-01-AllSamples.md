---
title: CUDA Samples 12.5 範例解析 - 6_Performance/transpose + alignedTypes + LargeKernelParameter + UnifiedMemoryPerf + cudaGraphsPerfScaling（6_Performance 分類全5篇）
source: cuda-samples-12.5/Samples/6_Performance/transpose/, alignedTypes/, LargeKernelParameter/, UnifiedMemoryPerf/, cudaGraphsPerfScaling/
author: NVIDIA
published:
created: 2026-12-11
description: 矩陣轉置七階段效能漸進最佳化(含shared memory padding消除bank conflict)、記憶體對齊存取速度對比、CUDA 12.1大型kernel參數改進、Unified Memory提示API效能比較、CUDA Graphs規模效能特性
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/6_Performance
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - MatrixTranspose
  - BankConflict
  - MemoryAlignment
  - UnifiedMemory
  - CUDAGraphs
---

# 6_Performance 分類範例解析（transpose + alignedTypes + LargeKernelParameter + UnifiedMemoryPerf + cudaGraphsPerfScaling，全 5 篇）

> 本分類聚焦純粹的**效能測試與最佳化技巧示範**，不像其他分類有特定的應用領域，而是直接拿幾個具代表性的運算模式（矩陣轉置、記憶體存取、kernel 參數傳遞、記憶體管理、圖形啟動）做效能比較實驗。

## 一、transpose——矩陣轉置的七階段漸進最佳化

```cuda
__global__ void copy(float *odata, float *idata, ...);                  // 基準線：純粹搬運(無轉置)，當作效能上限參考
__global__ void copySharedMem(...);                                      // 基準線2：搬運+共享記憶體(但仍無轉置)，隔離出shared memory本身的開銷
__global__ void transposeNaive(float *odata, float *idata, ...);         // 樸素轉置：直接讀A寫B(轉置後位置)，寫入時產生不連續(non-coalesced)的記憶體存取模式
__global__ void transposeCoalesced(...) {
  __shared__ float tile[TILE_DIM][TILE_DIM];   // 用共享記憶體暫存一個區塊，讀取與寫入都能分別做到連續存取(coalesced)
}
__global__ void transposeNoBankConflicts(...) {
  __shared__ float tile[TILE_DIM][TILE_DIM + 1];  // 關鍵技巧：故意把每列多配置1個元素(padding)，讓轉置讀取時原本會撞上同一個bank的位置被錯開
}
__global__ void transposeDiagonal(...);    // 把區塊索引重新映射到對角線座標，緩解大矩陣時特定記憶體分區(partition)過度集中存取的問題
__global__ void transposeFineGrained(...) / transposeCoarseGrained(...);  // 細粒度/粗粒度分工的額外變體比較
```
矩陣轉置（把 `A[i][j]` 搬到 `B[j][i]`）是一個看似簡單、實則蘊含豐富記憶體存取最佳化議題的經典問題——因為讀取與寫入這兩個方向，不可能同時對一個「依列優先儲存」的矩陣都達到完美的連續記憶體存取。本範例展示從樸素實作到完全最佳化版本的**七個漸進階段**：`transposeNaive` 的寫入端存取是跳躍式的（stride 很大，無法合併成單一記憶體交易）；`transposeCoalesced` 引入共享記憶體作為中介，讓讀寫兩端都能各自達到連續存取；但這又帶來新問題——`transposeNoBankConflicts` 用一個極簡卻極有效的技巧解決：把共享記憶體宣告的每一列故意多配置 `+1` 個元素的空間（`TILE_DIM + 1`），這個看似浪費的 padding，巧妙地讓原本會因為轉置存取模式而「撞上同一個記憶體 bank」的多個執行緒，被這個額外的偏移量錯開到不同 bank，消除 **bank conflict**（多個執行緒同時存取共享記憶體同一個 bank，導致存取被序列化的效能殺手）；`transposeDiagonal` 進一步處理當矩陣維度是 2 的大次方冪時，區塊存取模式可能過度集中在少數幾個 DRAM 記憶體分區的問題。這七個階段完整示範了優化一個記憶體密集型 kernel 時會遇到的各層次議題：合併存取（coalescing）、bank conflict、DRAM 分區平衡。

## 二、alignedTypes——記憶體對齊對存取速度的巨大影響

```cuda
typedef struct { /* 未對齊的結構 */ } RGBA8_misaligned;
typedef struct __align__(4)  { /* 強制4位元組對齊 */ } RGBA8;
typedef struct __align__(16) { /* 強制16位元組對齊 */ } ...;
```
本範例用一系列大小相同但對齊方式不同（`__align__()` 標記強制編譯器把結構的起始位址對齊到指定的位元組邊界）的結構，測量逐元素複製這些結構陣列時的吞吐量差異——GPU 的記憶體控制器對「對齊」的資料存取能合併成更大、更有效率的記憶體交易，而對「未對齊」的資料存取，可能需要拆成多次較小的交易才能正確處理，造成顯著的頻寬浪費。本範例用具體數字直觀呈現這個常被忽略但影響巨大的底層效能因素，提醒開發者在設計自訂資料結構（特別是會被大量平行存取的陣列）時，應該注意對齊這個細節。

## 三、LargeKernelParameter——CUDA 12.1大型kernel參數傳遞的改進

```cuda
__global__ void kernelDefault(__grid_constant__ const param_t p, int *result);
__global__ void kernelLargeParam(__grid_constant__ const param_large_t p, int *result);
```
CUDA kernel 的參數傳遞傳統上有大小限制（kernel 參數通常存放在一塊有限大小的特殊記憶體區域），當需要傳遞的參數結構很大（例如包含許多巢狀結構、大型陣列的複雜設定物件）時，過去的做法往往得改成額外配置裝置記憶體、用指標傳遞。本範例展示 CUDA 12.1 引入的改進——`__grid_constant__` 搭配提升後的參數大小上限，讓即使是較大的參數結構，也能繼續用最直覺的「直接當作 kernel 參數傳遞」方式使用，而不需要額外繞一圈走裝置記憶體指標，同時比較了這種大型參數傳遞方式的效能表現。

## 四、UnifiedMemoryPerf——Unified Memory各種使用模式的矩陣乘法效能大對決

```cpp
cudaMemPrefetchAsync(dptrA, size, cudaCpuDeviceId);        // 主動把Unified Memory資料提前搬回CPU
cudaMemPrefetchAsync(dptrA, size, device_id, streamToRunOn); // 主動把Unified Memory資料提前搬到GPU
```
本範例用同一個矩陣乘法 kernel 作為測試負載，系統化比較多種不同的記憶體管理策略：一般 Unified Memory（不加任何提示，完全依賴驅動程式的自動頁面遷移）、搭配 `cudaMemPrefetchAsync()` 主動預先搬運提示的 Unified Memory（可對照 [[CUDA125-SMP-4Libraries-01-ConjugateGradientFamily]] 中 `conjugateGradientMultiDeviceCG` 的用法）、零拷貝記憶體（Zero-copy，GPU 直接透過 PCIe 存取 host 記憶體，不做實體複製）、一般的可分頁記憶體（pageable）、頁面鎖定記憶體（page-locked／pinned），以及同步/非同步傳輸的組合——用具體的效能數字呈現這些記憶體策略在不同使用情境下的優劣，是選擇記憶體管理策略前很有參考價值的基準測試資料。

## 五、cudaGraphsPerfScaling——CUDA Graphs效能隨圖規模的擴展特性

```cpp
cudaStreamBeginCapture(stream[0], cudaStreamCaptureModeGlobal);
// ...錄製不同數量的節點，比較圖的大小(節點數)對建立/實例化/啟動各階段耗時的影響...
```
延續 [[CUDA125-SMP-3Features-09-CudaGraphsFamily]] 介紹的 CUDA Graphs 機制，本範例專注於**效能特性量化**——測量圖的規模（節點數量）增加時，建立圖、實例化圖、啟動圖這幾個階段各自的耗時如何變化，幫助開發者判斷在什麼規模的工作流程下，使用 CUDA Graphs 相較於傳統逐一啟動 kernel 的方式，能帶來足夠的效能回報（畢竟建立與實例化圖本身也有其固定成本，對於節點數極少的簡單流程，這個固定成本可能不划算）。

## 本分類核心主題

這五篇範例共同示範了一種重要的工程方法論：**用具體的基準測試量化效能權衡**，而非單純依賴理論或直覺判斷哪種做法比較快。從記憶體存取模式（transpose/alignedTypes）、API 使用方式（LargeKernelParameter）、到記憶體管理策略與執行基礎設施（UnifiedMemoryPerf/cudaGraphsPerfScaling），每一篇都提供可直接執行、產生具體數字的測試程式碼，這是效能導向的 CUDA 開發不可或缺的實務工具箱。

## 相關筆記

- [[CUDA125-SMP-2Concepts-09-histogram]]（shared memory bank conflict的基礎概念，transpose的padding技巧是其具體解決方案）
- [[CUDA125-SMP-4Libraries-01-ConjugateGradientFamily]]（conjugateGradientMultiDeviceCG的cudaMemPrefetchAsync/cudaMemAdvise實務應用，UnifiedMemoryPerf是其系統化效能基準測試版本）
- [[CUDA125-SMP-3Features-09-CudaGraphsFamily]]（CUDA Graphs基礎機制，cudaGraphsPerfScaling是其效能特性的量化補充）
