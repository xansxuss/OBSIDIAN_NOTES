---
title: NPP Ch21 - Signal Statistical Functions
source: https://docs.nvidia.com/cuda/archive/13.2.2/npp/signal_statistical_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPS訊號統計函式族：Sum/Mean/StdDev/MinMax/Norms(InfL1L2)/DotProduct/CountInRange/CountZeroCrossings、各種Error指標
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPS
  - signal-statistics
  - zero-crossing
  - nvidia
---

# 第 21 章 Signal Statistical Functions

## 1. 極值比較
`MinEvery` / `MaxEvery`：逐元素比較兩訊號，保留較小/較大值

## 2. 基礎統計量
`Sum`、`Maximum`、`Minimum`、`Mean`、`StdDev`(標準差)、`Mean And StdDev`(一次取得兩者)、`MinMax`

## 3. 範數(Norms)
- `Norm Inf`(無限範數)、`Norm L1`、`Norm L2`
- `Norm Inf/L1/L2 NormDiff`：計算兩訊號**差值**的對應範數，常用於誤差量化

## 4. 相似度與計數
- `Dot Product`：內積
- `Count In Range`：統計落在指定數值範圍內的元素個數
- `Count Zero Crossings`：統計訊號過零點次數（常用於音訊基頻估計、振盪偵測）

## 5. 誤差指標
`Maximum Error`、`Average Error`、`Maximum Relative Error`、`Average Relative Error`：量化兩訊號間的誤差程度，與 [[NPP-Ch14-ImageStatisticsFunctions]] 的影像品質指標概念相同，用於訊號處理前後的失真評估（如壓縮演算法驗證）。

---
上一章：[[NPP-Ch20-SignalInitializationFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch22-SignalMemoryManagementFunctions]]
