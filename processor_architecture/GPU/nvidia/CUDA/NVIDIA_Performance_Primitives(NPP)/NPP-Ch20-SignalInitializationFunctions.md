---
title: NPP Ch20 - Signal Initialization Functions
source: https://docs.nvidia.com/cuda/npp/signal_initialization_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPS訊號初始化函式：Set常數填值、Zero歸零、Copy複製
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPS
  - signal-initialization
  - nvidia
---

# 第 20 章 Signal Initialization Functions

| 函式 | 說明 |
|------|------|
| `Set` | 以常數值填滿訊號緩衝區 |
| `Zero` | 將訊號緩衝區歸零（等同 `Set` 搭配 0，但有獨立最佳化實作） |
| `Copy` | 複製訊號緩衝區內容 |

對應影像版本的 [[NPP-Ch09-ImageDataExchangeInitializationFunctions]]，但作用於 1D 訊號，命名與參數規則見 [[NPP-Ch04-SignalProcessingConventions]]。

---
上一章：[[NPP-Ch19-SignalFilteringFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch21-SignalStatisticalFunctions]]
