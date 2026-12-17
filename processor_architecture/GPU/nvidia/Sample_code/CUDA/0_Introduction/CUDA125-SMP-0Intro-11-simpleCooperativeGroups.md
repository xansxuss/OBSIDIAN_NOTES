---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleCooperativeGroups
source: cuda-samples-12.5/Samples/0_Introduction/simpleCooperativeGroups/simpleCooperativeGroups.cu
author: NVIDIA
published:
created: 2026-12-11
description: Cooperative Groups API入門，用thread_block/tiled_partition取代隱性warp假設，寫出可彈性切分執行緒群組的通用reduction函式
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CooperativeGroups
  - ThreadBlockTile
  - Reduction
---

# 0_Introduction/simpleCooperativeGroups 原始碼解析

> 檔案：`simpleCooperativeGroups.cu`。示範 CUDA 9.0 引入的 **Cooperative Groups（合作群組）API**——把「一群會互相同步、互相合作的執行緒」明確表示成一個**群組物件（group object）**，取代傳統 CUDA 程式中隱性假設「warp＝32個執行緒」「block＝固定大小」的寫法，讓同一段同步/合作邏輯能彈性套用到不同大小、不同層級（區塊、warp、自訂切分）的執行緒集合上。

## 一、群組物件——用物件取代隱性假設

```cuda
#include <cooperative_groups.h>
using namespace cooperative_groups;

thread_block threadBlockGroup = this_thread_block();  // 代表「目前整個區塊」的群組物件
int threadBlockGroupSize = threadBlockGroup.size();     // 群組大小（executionConfig決定，非寫死常數）
int lane = threadBlockGroup.thread_rank();              // 此執行緒在群組內的「排名」（取代 threadIdx.x）
threadBlockGroup.sync();                                // 群組內同步（取代 __syncthreads()）
```
傳統寫法中，`threadIdx.x`／`blockDim.x`／`__syncthreads()` 這些內建變數與函式都**隱性綁定在「整個區塊」**這個固定範疇上；Cooperative Groups 把這些概念包裝進一個**群組物件**：`this_thread_block()` 回傳的 `thread_block` 物件代表「目前整個區塊」，`.size()`／`.thread_rank()`／`.sync()` 是這個物件通用的介面方法——關鍵優勢在於：同一段使用這些方法呼叫的程式碼（例如下面的 `sumReduction`），完全不需要修改就能套用到**任何種類**的群組物件上（整個區塊、一個 warp、甚至自訂切分出來的任意大小子群組）。

## 二、通用 Reduction 函式——對「群組」程式設計而非對「區塊」程式設計

```cuda
__device__ int sumReduction(thread_group g, int *x, int val) {
  int lane = g.thread_rank();
  for (int i = g.size() / 2; i > 0; i /= 2) {
    x[lane] = val;
    g.sync();
    if (lane < i) val += x[lane + i];
    g.sync();
  }
  return (g.thread_rank() == 0) ? val : -1;
}
```
這是標準的**二元樹狀歸約（binary tree reduction）**演算法：每一輪迴圈把活躍執行緒數量減半（`i /= 2`），排名在前半段（`lane < i`）的執行緒把自己的值與「夥伴」（`lane + i`）的值相加，經過 $\log_2(g.size())$ 輪後，排名 0 的執行緒就持有整個群組的加總結果。這個函式簽章接受的是抽象的 `thread_group g`（Cooperative Groups 的基底類別），**同一份程式碼**在範例中先後被套用到「整個區塊」與「16 執行緒一組的 tile」兩種完全不同大小的群組上，不需要撰寫兩個版本的 reduction 函式——這正是 Cooperative Groups 相較傳統寫法的核心價值：把同步邏輯寫成對「群組」這個抽象概念通用的程式碼，而非綁死在某個固定粒度上。

## 三、Tiled Partition——把區塊切成固定大小的子群組

```cuda
thread_block_tile<16> tiledPartition16 = tiled_partition<16>(threadBlockGroup);
int workspaceOffset = threadBlockGroup.thread_rank() - tiledPartition16.thread_rank();
input = tiledPartition16.thread_rank();
output = sumReduction(tiledPartition16, workspace + workspaceOffset, input);
```
`tiled_partition<16>(parentGroup)` 把一個較大的群組（這裡是整個區塊）**切分**成多個互不重疊、各自大小為 16 的子群組（tile）；呼叫這行程式碼的所有執行緒，依照自己在 `parentGroup` 中的排名，被自動分派進對應的 16-執行緒小組，回傳的 `tiledPartition16` 物件即代表**呼叫執行緒自己所屬的那一小組**。`workspaceOffset` 計算的目的是讓每個小組在共用的 `workspace`（shared memory 陣列）中擁有自己專屬、不會互相覆寫的一段區域（`threadBlockGroup.thread_rank() - tiledPartition16.thread_rank()` 算出的正是「這個小組在整個區塊中的起始位移」）。`thread_block_tile<16>` 的模板參數 `16` 必須是編譯期常數，且是 2 的冪次（常見合法值：2/4/8/16/32），這類固定大小的 tile（尤其是 `<32>`，恰好等於一個 warp）能額外利用**warp 層級的同步原語**（如 `__shfl_sync`）做更高效的實作，比透過 shared memory 中轉的通用版本更快。

## 四、與傳統 `__syncthreads()` 寫法的對照

| 傳統寫法 | Cooperative Groups 寫法 | 差異 |
|---|---|---|
| `__syncthreads()` | `threadBlockGroup.sync()` | 後者可作用在任意大小的子群組上，不限於整個區塊 |
| `threadIdx.x` | `g.thread_rank()` | 後者是「在這個群組內」的相對排名，而非絕對執行緒索引 |
| 手動用 `if (threadIdx.x < 16)` 切分子集合並自行處理同步 | `tiled_partition<16>(parentGroup)` | 後者由 API 自動處理切分與群組內部同步範圍，降低手刻錯誤風險 |

Cooperative Groups 也是撰寫**跨區塊（grid-level）甚至跨裝置（multi-device）同步**的基礎（`grid_group`／`multi_grid_group`，需搭配 Cooperative Launch API），本範例只涵蓋區塊層級內的基礎用法，是後續更進階 cooperative groups 範例（屬於 `3_CUDA_Features` 分類）的入門骨架。

## 相關筆記

- [[CUDA125-SMP-0Intro-05-matrixMul]]（傳統 `__syncthreads()` 寫法對照）
