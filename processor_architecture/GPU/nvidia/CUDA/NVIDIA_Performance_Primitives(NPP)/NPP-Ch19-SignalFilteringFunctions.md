---
title: NPP Ch19 - Signal Filtering Functions
source: https://docs.nvidia.com/cuda/npp/signal_filtering_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPS訊號濾波函式：Integral積分訊號(前綴和)運算
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPS
  - signal-filtering
  - integral
  - nvidia
---

# 第 19 章 Signal Filtering Functions

本章內容精簡，核心函式為 **`Integral`**：計算訊號的積分（前綴和，prefix sum），即輸出第 `i` 個元素為輸入前 `i+1` 個元素的累加和。

概念對應 [[NPP-Ch14-ImageStatisticsFunctions]] 中影像版本的 `Integral`(積分影像)，差異在於這裡作用於 1D 訊號。積分訊號可用來 O(1) 查詢任意區間的總和，常見於滑動視窗統計、音訊能量計算等場景。

---
上一章：[[NPP-Ch18-SignalConversionFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch20-SignalInitializationFunctions]]
