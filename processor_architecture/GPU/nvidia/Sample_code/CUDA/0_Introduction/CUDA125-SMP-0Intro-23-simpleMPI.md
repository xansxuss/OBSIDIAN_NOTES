---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleMPI
source: cuda-samples-12.5/Samples/0_Introduction/simpleMPI/simpleMPI.cpp, simpleMPI.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範MPI多節點配合CUDA的混合式平行架構，用MPI_Scatter分發資料給各節點GPU運算，MPI_Reduce彙總結果，是multi-node多GPU叢集的基礎骨架
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - MPI
  - MultiNode
  - HybridParallelism
---

# 0_Introduction/simpleMPI 原始碼解析

> 檔案：`simpleMPI.cpp`（MPI 主程式，用 `mpicxx` 編譯）＋ `simpleMPI.cu`（GPU 運算部分，用 `nvcc` 編譯）。示範 **MPI（Message Passing Interface）與 CUDA 混合式平行架構**——MPI 負責跨**多台機器（節點）**分發資料與彙總結果，每個節點各自用 CUDA 在本機 GPU 上做運算，兩種平行技術分工互補：CUDA 處理**節點內**的大量平行度，MPI 處理**節點間**的分散式協同，這是 HPC（高效能運算）叢集上多機多卡程式的基礎架構骨架，將單一 GPU、單機多 GPU（如 [[CUDA125-SMP-0Intro-08-simpleMultiGPU]]）延伸到跨機多 GPU 的尺度。

## 一、兩個檔案、兩個編譯器——MPI 與 CUDA 程式碼的分離

```
simpleMPI.cpp  — 用 mpicxx 編譯，只含 MPI 邏輯，完全不碰CUDA
simpleMPI.cu   — 用 nvcc 編譯，只含 CUDA kernel 與裝置端邏輯
simpleMPI.h    — 共用標頭檔，宣告 computeGPU()/sum()/my_abort() 等跨檔案函式介面
```
這種檔案切分反映了 MPI 與 CUDA 工具鏈的實務限制：MPI 程式通常需要用 `mpicxx`／`mpirun` 這類 MPI 專屬的編譯/執行工具鏈建置與啟動，而 CUDA kernel 原始碼（`.cu`）必須用 `nvcc` 編譯——兩者分離成不同檔案、各自編譯成目標檔（object file）後再連結（link）在一起，是處理這種「多工具鏈協作」專案的標準做法，與既有筆記 `foundation/build_system/cmake` 中混合建置系統的概念相通。

## 二、整體流程——分發、運算、彙總三階段

```cpp
// (1) Root 節點（commRank == 0）產生完整資料集
if (commRank == 0) { dataRoot = new float[dataSizeTotal]; initData(dataRoot, dataSizeTotal); }

// (2) MPI_Scatter：把資料平均切分，分發給所有節點（含root自己）
MPI_Scatter(dataRoot, dataSizePerNode, MPI_FLOAT, dataNode, dataSizePerNode, MPI_FLOAT, 0, MPI_COMM_WORLD);

// (3) 每個節點各自在自己的GPU上運算
computeGPU(dataNode, blockSize, gridSize);
float sumNode = sum(dataNode, dataSizePerNode);

// (4) MPI_Reduce：把各節點的部分和彙總回root節點
MPI_Reduce(&sumNode, &sumRoot, 1, MPI_FLOAT, MPI_SUM, 0, MPI_COMM_WORLD);

if (commRank == 0) { float average = sumRoot / dataSizeTotal; }  // 只有root算出最終平均值
```
`MPI_Scatter` 是**一對多**的資料分發原語：root 節點的完整陣列被平均切成 `commSize` 份（`commSize` 是參與運算的節點總數），每個節點（包含 root 自己）各收到屬於自己的那一份；`MPI_Reduce` 則是**多對一**的彙總原語：每個節點各自算出的 `sumNode`（部分和），用指定的運算子（這裡是 `MPI_SUM`）彙總成單一結果 `sumRoot`，只回傳給 root 節點。這組「Scatter→各自運算→Reduce」的模式是 MPI 分散式運算中最經典的資料平行骨架。

## 三、GPU 運算部分——與單機CUDA程式完全相同

```cuda
__global__ void simpleMPIKernel(float *input, float *output) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  output[tid] = sqrt(input[tid]);
}
```
值得注意的是：**`simpleMPI.cu` 中的 CUDA 程式碼完全不知道、也不需要知道 MPI 的存在**——`computeGPU()` 函式單純對傳入的 `dataNode`（這個節點分到的那一份資料）做標準的 `cudaMalloc`→`cudaMemcpy`→kernel 啟動→`cudaMemcpy`回傳流程（求平方根），與 [[CUDA125-SMP-0Intro-01-vectorAdd]] 的模式完全一致。這正是 MPI + CUDA 混合架構的設計精神：**MPI 負責節點間的資料流動與協調，CUDA 負責節點內的平行運算，兩層架構互不干涉**，使得既有的單 GPU CUDA 程式碼幾乎不需修改就能嵌入到分散式 MPI 架構中。

## 四、與既有筆記 MPI Tutorial 的關係

既有筆記 `foundation/OS/MPI Tutorial.md` 已涵蓋 MPI 本身的基礎概念（`MPI_Init`/`MPI_Comm_rank`/`MPI_Comm_size` 等），本範例補上的是「MPI **搭配** CUDA」這個組合在實務上如何切分程式碼與建置流程的具體範例，是理解多機多 GPU 叢集訓練/推論框架（如早期分散式深度學習框架的底層通訊機制）的入門參考。

## 相關筆記

- [[CUDA125-SMP-0Intro-08-simpleMultiGPU]]（單機多GPU vs. 本篇跨機多GPU的架構層級對照）
- `foundation/OS/MPI Tutorial.md`（既有筆記，MPI基礎概念）
