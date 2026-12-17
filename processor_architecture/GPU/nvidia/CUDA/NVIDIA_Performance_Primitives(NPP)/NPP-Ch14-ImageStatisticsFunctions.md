---
title: NPP Ch14 - Image Statistics Functions
source: https://docs.nvidia.com/cuda/npp/image_statistics_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPIST子庫統計函式族：Sum/Min/Max/Mean/Norms/DotProd/Histogram、Proximity模板比對、品質評估(QualityIndex/IQA)
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPIST
  - histogram
  - template-matching
  - image-quality
  - nvidia
---

# 第 14 章 Image Statistics Functions

對應子函式庫 **NPPIST**，多數函式需先用對應的 `xxxGetBufferSize` 查詢 scratch buffer 大小（見 [[NPP-Ch02-GeneralConventions]]）。

## 1. 基礎統計量
`Sum`、`Min`／`Min Index`、`Max`／`Max Index`、`MinMax`、`Mean`、`Mean StdDev`(平均與標準差)

## 2. 範數與相似度
- `Norms`：`NppiNorm`(見 [[NPP-Ch05-DataTypesStructsEnums]]) 定義的無限範數/L1/L2
- `DotProd`：內積（常用於計算影像相似度或投影）
- `Quality Index`、`Maximum/Average Error`、`Image Quality Assessment(IQA)`：影像品質量化指標，常用於壓縮前後失真評估

## 3. 批次/進階比對
- `Image Batch Quality Assessment`、`Image Advanced Batch Quality Assessment`：批次版本的品質評估，適合多路視訊同時監控畫質

## 4. 極值與積分
- `MaxEvery` / `MinEvery`：逐像素比較兩影像，保留較大/較小值（常用於長曝光疊圖、HDR 合成）
- `Integral`、`Square Integral`：積分影像(integral image)，可 O(1) 查詢任意矩形區域總和，是 Viola-Jones 類物件偵測的核心加速技巧
- `RectStdDev`：配合積分影像快速計算矩形區域標準差

## 5. 直方圖
- `Histogram Even`：等寬 bin 直方圖
- `Histogram Range`：自訂 bin 邊界的直方圖

## 6. 模板比對(Template Matching)
- `Proximity`、`Square Distance Full/Same Norm`：影像與模板的相似度/距離計算，用於尋找模板在影像中的最佳匹配位置（傳統物件定位/對位常用）

## 7. 典型應用
- 直方圖均衡化前置：`Histogram Even`
- 物件偵測加速：`Integral` 搭配滑動視窗求和
- 編碼器碼率控制/品質監控：`Quality Index`/`IQA`
- 影像對位(registration)：`Proximity` 模板匹配

---
上一章：[[NPP-Ch13-ImageMorphologicalOperations]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch15-ImageThresholdCompareOperations]]
