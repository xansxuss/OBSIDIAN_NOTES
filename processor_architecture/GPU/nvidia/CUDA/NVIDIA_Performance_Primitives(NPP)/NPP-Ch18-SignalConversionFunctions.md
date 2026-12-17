---
title: NPP Ch18 - Signal Conversion Functions
source: https://docs.nvidia.com/cuda/npp/signal_conversion_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPS訊號轉換函式：Convert型別轉換、Threshold訊號閾值化
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPS
  - signal-conversion
  - nvidia
---

# 第 18 章 Signal Conversion Functions

## 1. Signal Convert
`Convert`：不同資料型別之間的訊號轉換（例如整數↔浮點），用法對應 [[NPP-Ch09-ImageDataExchangeInitializationFunctions]] 的 `Convert Bit Depth`，但作用在 1D 訊號上。

## 2. Signal Threshold
`Threshold`：將訊號依閾值做處理（如限幅/裁切），概念對應 [[NPP-Ch15-ImageThresholdCompareOperations]] 在訊號領域的版本。

## 3. 典型應用
- ADC 原始訊號轉浮點做後續運算：`Convert`
- 雜訊限幅、動態範圍壓縮：`Threshold`

---
上一章：[[NPP-Ch17-SignalArithmeticLogicalOperations]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch19-SignalFilteringFunctions]]
