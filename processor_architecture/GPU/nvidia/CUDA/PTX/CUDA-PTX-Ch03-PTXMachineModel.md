---
title: PTX ISA Ch03 - PTX Machine Model
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#ptx-machine-model
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 機器模型：SIMT 多處理器、warp 分歧、Volta 起的獨立執行緒排程與 on-chip 記憶體。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - SIMT
  - warp
  - independent-thread-scheduling
---

# 第 3 章 PTX Machine Model

> 官方章節：3. PTX Machine Model（3.1 A Set of SIMT Multiprocessors、3.2 Independent Thread Scheduling、3.3 On-chip Shared Memory）
> 相關：[[CUDA-PTX-Ch02-ProgrammingModel]]、[[CUDA-BestPractices-14-UnderstandingProgrammingEnvironment]]

## 3.1 SIMT 多處理器陣列
- GPU 由可擴充的 **Streaming Multiprocessor（SM）**陣列組成。host 啟動 kernel grid 後，各 block 被分派到有空閒資源的 SM；一個 block 的所有執行緒在同一 SM 上並行；block 結束後再補新的 block。
- SM = 多個純量處理器核心 + 多執行緒指令單元 + on-chip shared memory；硬體建立／管理／排程執行緒，**零排程開銷**，並有單指令 barrier 同步，可做非常細粒度的平行。
- **SIMT**：每個執行緒映射到一個純量核心，有自己的指令位址與暫存器狀態；SIMT 單元以 **warp** 為單位建立、排程、執行。block 切成 warp 的方式固定：連續遞增的 thread ID，第一個 warp 含 thread 0。
- 每次發射指令時，SIMT 單元選一個就緒的 warp，把下一條指令送給其**活躍執行緒**。若 warp 內因資料相依的條件分支而**分歧**，warp 會依序執行各路徑（關閉不在該路徑的執行緒），全部結束後再**收斂**。分歧只發生在 warp 內；不同 warp 互相獨立。
- SIMT 與 SIMD 類似，但 SIMD 把向量寬度暴露給軟體；SIMT 指令描述的是**單一執行緒**的執行與分支行為。正確性上可忽略 SIMT，但效能上要盡量避免 warp 內分歧（類比 cache line：正確性可忽略、效能要考量）。
- 一個 SM 能同時處理幾個 block，取決於每執行緒暫存器數與每 block shared memory 用量；若連一個 block 都放不下，**kernel 啟動失敗**。

## 3.2 Independent Thread Scheduling（獨立執行緒排程）
- **Volta 之前**：warp 內 32 條共用單一 PC 與 active mask → 分歧區域內的執行緒無法互相發訊號或交換資料，用 lock／mutex 的細粒度共享演算法容易**死結**。
- **Volta 起**：硬體為**每個執行緒**維護執行狀態（PC 與 call stack），可以逐執行緒讓出；排程最佳化器再把同 warp 的活躍執行緒分組成 SIMT 單元，執行緒可在**次 warp 粒度**分歧與收斂。
- **風險**：若程式假設了舊硬體的「warp 同步（warp-synchronous）」行為（例如無同步的 warp 內 reduction），在 Volta 以後可能出錯，需重新檢查（見 Programming Guide 的 Compute Capability 7.x）。

## 3.3 On-chip Shared Memory
每個 SM 的 on-chip 記憶體有四類：
1. 每個處理器一組 32-bit **暫存器**。
2. **平行資料快取／shared memory**：所有純量核心共用，shared 狀態空間所在。
3. 唯讀 **constant cache**：加速 constant 空間（device memory 的唯讀區）。
4. 唯讀 **texture cache**：由 texture unit 提供各種定址模式與資料過濾，加速 texture 空間讀取。
- local 與 global 空間是 device memory 中的可讀寫區域。

---
上一章：[[CUDA-PTX-Ch02-ProgrammingModel]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch04-Syntax]]
