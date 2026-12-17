---
title: NPP Ch22 - Signal Memory Management Functions
source: https://docs.nvidia.com/cuda/npp/signal_memory_management_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPS訊號記憶體管理：Malloc/Free系列配置器，與影像版nppiMalloc的差異(1D無line step)
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPS
  - memory-allocation
  - nvidia
---

# 第 22 章 Signal Memory Management Functions

| 函式 | 說明 |
|------|------|
| `Malloc` | 依資料型別配置 1D 訊號裝置記憶體，命名規則 `nppsMalloc_<型別>(nLength)`，與 [[NPP-Ch16-ImageMemoryManagementFunctions]] 的 `nppiMalloc` 概念相同，但訊號是連續記憶體，**不需要 line step**（1D 資料無跨行對齊問題） |
| `Free` | 釋放用 `nppsMalloc_*` 配置的記憶體 |

與影像配置器相同，這些函式**非強制使用**：任何合法的 CUDA device 指標皆可直接交給 NPPS 函式處理。

---
上一章：[[NPP-Ch21-SignalStatisticalFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜NPP 章節至此全部完成
