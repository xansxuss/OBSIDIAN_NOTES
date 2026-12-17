---
title: NPP Ch15 - Image Threshold And Compare Operations
source: https://docs.nvidia.com/cuda/npp/image_threshold_and_compare_operations.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPITC子庫閾值與比較運算：Greater/Less Than閾值化、Fused AbsDiff複合閾值、影像比較(CompareImages/CompareWithConstant)
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPITC
  - threshold
  - binarization
  - nvidia
---

# 第 15 章 Image Threshold And Compare Operations

對應子函式庫 **NPPITC**，常接在 [[NPP-Ch10-ImageFilteringFunctions]] 之後、[[NPP-Ch13-ImageMorphologicalOperations]] 之前，是二值化管線的核心步驟。

## 1. 影像閾值運算(Image Threshold Operations)
- **Greater/Less Than**：大於/小於某閾值的像素設為指定值，其餘維持原值（或反過來）
- **Value**：依閾值將像素設為單一常數值（典型二值化）
- **Fused AbsDiff**：將「先算絕對差值、再做閾值」兩步驟融合為一次 kernel，省去中間影像寫回記憶體的開銷，適合背景相減+二值化的即時管線（對應 [[NPP-Ch07-ImageArithmeticLogicalOperations]] 的 `AbsDiff`）

## 2. 影像比較運算(Image Comparison Operations)
- **Compare Images**：逐像素比較兩張影像（依 `NppCmpOp` 比較運算子，見 [[NPP-Ch05-DataTypesStructsEnums]]），輸出遮罩
- **Compare With Constant**：影像與常數值比較
- **Differences With Epsilon**：容許誤差範圍內的「近似相等」比較，避免浮點數精確比較的誤判問題（常用於測試驗證、影像去重）

## 3. 典型應用
- 傳統二值化管線：Gauss(去噪)→ Threshold(二值化)→ Morphology(清理)→ Label Markers(連通元件)
- 即時動態偵測：Fused AbsDiff 直接產生前景遮罩，省去中間暫存
- 單元測試/回歸測試影像比對：Differences With Epsilon

---
上一章：[[NPP-Ch14-ImageStatisticsFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch16-ImageMemoryManagementFunctions]]
