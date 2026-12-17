---
title: PTX ISA Ch02 - Programming Model
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#programming-model
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 程式模型：協處理器、CTA／cluster／grid 執行緒階層與記憶體階層。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - programming-model
  - CTA
  - cluster
---

# 第 2 章 Programming Model

> 官方章節：2. Programming Model（2.1 A Highly Multithreaded Coprocessor、2.2 Thread Hierarchy〔2.2.1 CTA、2.2.2 Cluster of CTAs、2.2.3 Grid of Clusters〕、2.3 Memory Hierarchy）
> 相關：[[CUDA-PTX-Ch03-PTXMachineModel]]、[[CUDA-PTX-Ch10-SpecialRegisters]]

## 2.1 高度多執行緒的協處理器
- GPU 是 CPU（host）的**協處理器**：應用中資料平行、運算密集的部分被卸載到 device。
- 被大量重複且彼此獨立執行的程式片段寫成 **kernel**，編譯成 PTX，載入時再轉成目標 GPU 指令集。

## 2.2 Thread Hierarchy
執行一個 kernel 的所有執行緒組成一個 **grid**；grid 由 **CTA**（對應 CUDA thread block）或 **cluster**（對應 thread block cluster）組成。

### 2.2.1 Cooperative Thread Arrays（CTA）
- PTX 是**顯式平行**模型：程式描述的是「平行執行緒陣列中單一執行緒」的行為。
- CTA 內執行緒可通訊，並可在同步點等待全部到達。
- 每個執行緒有 CTA 內唯一的 `tid`（`tid.x/.y/.z`）；CTA 形狀由 `ntid` 表示（1D／2D／3D）。
- 執行緒以 **warp**（SIMT 群組，通常 32 條）為單位執行同一指令；PTX 提供編譯期常數 **`WARP_SZ`**，可用於允許立即值的指令。

### 2.2.2 Cluster of CTAs
- **Cluster** = 可同時執行、能經由 shared memory 彼此同步／通訊的一組 CTA；可用 cluster 範圍 barrier。
- 存取 peer CTA 的 shared memory 前，必須確保對方 shared memory 存在，且對方在操作完成前沒有結束。
- 識別：`%cluster_ctaid`、`%cluster_nctaid`、`%cluster_ctarank`、`%cluster_nctarank`。
- **僅 sm_90 以上**適用。啟動時指定 cluster 維度 = **顯式 cluster 啟動**，否則視為**隱式**（預設 1×1×1）；`%is_explicit_cluster` 可分辨。

### 2.2.3 Grid of Clusters
- 每個 CTA 的執行緒數、每個 cluster 的 CTA 數都有上限；把執行同一 kernel 的 cluster 批次成 grid，可啟動極大量執行緒，代價是**不同 cluster 之間無法通訊／同步**。
- 識別暫存器：`%tid`、`%ntid`、`%clusterid`、`%nclusterid`、`%gridid`、`%ctaid`、`%nctaid`。
- grid 之間可有相依性（參考 CUDA Graphs）。

## 2.3 Memory Hierarchy
- 每個執行緒有私有的 **local memory**；每個 CTA 有 **shared memory**（CTA 內、以及 cluster 內作用中的 CTA 可見，生命週期同 CTA）；所有執行緒共用 **global memory**。
- 另有所有執行緒可存取的 **constant、param、texture、surface** 狀態空間：constant 與 texture 唯讀，surface 可讀寫。
- **注意**：texture／surface 有快取，且與 global／surface 寫入**不保持一致**。同一次 kernel 呼叫中，對「已被 global/surface 寫入過」的位址做 texture fetch／surface read，結果**未定義**；只能讀「前一次 kernel 或記憶體複製」更新過的位置。
- global、constant、texture 在同一應用的多次 kernel 啟動間**持續存在**。
- host 與 device 各有自己的記憶體；device 記憶體可被 host 映射存取，或用 DMA 引擎的最佳化 API 複製。

---
上一章：[[CUDA-PTX-Ch01-Introduction]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch03-PTXMachineModel]]
