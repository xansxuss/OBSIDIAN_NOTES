---
title: NPP Ch05 - Data Types, Structs, Enums, and Constants
source: https://docs.nvidia.com/cuda/archive/13.3.0/npp/nppdefs.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: Npp8u/32f等基本型別、NppiSize/NppiRect/NppStreamContext等結構、NppStatus/NppRoundMode/NppiInterpolationMode等列舉分類總覽
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - nppdefs
  - NppStatus
  - data-type
  - nvidia
---

# 第 5 章 Data Types, Structs, Enums, and Constants

本章對應標頭檔 `nppdefs.h`，是整個 NPP API 的型別基礎。

## 1. 基本資料型別(typedef)

| 類別 | 型別 |
|------|------|
| 無號整數 | `Npp8u`(8-bit)、`Npp16u`、`Npp32u`、`Npp64u` |
| 有號整數 | `Npp8s`、`Npp16s`、`Npp32s`、`Npp64s` |
| 浮點數 | `Npp32f`(單精度)、`Npp64f`(雙精度) |
| 半精度 | `Npp16f`（為了解決 `cuda_fp16.h` 與 C 不相容而包裝的結構） |
| 複數 | `Npp32fc`、`Npp16sc` 等，以 `re`／`im` 欄位表示實部虛部 |

## 2. 重要結構(struct)

**座標與尺寸**
- `NppiSize`：寬高，表示矩形區域大小
- `NppiRect`：左上角 `(x,y)` + 寬高，表示矩形 ROI
- `NppiPoint` / `NppiPoint32f` / `NppiPoint64f`：二維座標
- `NppPointPolar`：極座標點（`rho`、`theta`）

**影像描述**
- `NppiImageDescriptor`：資料指標、line step（`nStep`）、影像尺寸（`oSize`）
- `NppiBufferDescriptor`：函式所需暫存緩衝區的指標與大小

**執行環境**
- `NppStreamContext`：應用程式填入的 CUDA stream 與 GPU 裝置資訊，12.5+ 版本函式必填（見 [[NPP-Ch01-WhatIsNPP]]）
- `NppLibraryVersion`：函式庫版本（major/minor/build）

**演算法專用**
- `NppiHOGConfig`：HOG 描述子設定參數
- `NppiHaarClassifier_32f`、`NppiHaarBuffer`：Haar 分類器資料與緩衝區
- `NppiConnectedRegion`：連通區域外框、像素數、種子像素值
- 輪廓相關結構（如 `NppiContourPixelGeometryInfo`）：描述邊界幾何

**批次處理**
- 各種 `*BatchCXR`、`*ROI_Advanced` 結構：一次傳入多張影像的指標、step 與參數

## 3. 重要列舉(enum)

| 列舉 | 用途 |
|------|------|
| `NppStatus` | 所有函式回傳狀態碼：負值=錯誤、0=成功、正值=警告（警告多為 ROI 無交集、尺寸非偶數等） |
| `NppRoundMode` | 浮點轉整數捨入方式：最近偶數、金融捨入(遠離零)、截斷(趨向零) |
| `NppiInterpolationMode` | 縮放/幾何轉換插值法：最近鄰、線性、多種三次插值、Lanczos、超取樣 |
| `NppiMaskSize` | 固定濾波器核尺寸，從 1×3 到 15×15 |
| `NppiNorm` | 範數類型：無限範數、L1、L2 |
| `NppiBayerGridPosition` | Bayer 陣列像素排列（BGGR、RGGB 等） |
| `NppiDifferentialKernel` | 微分濾波器類型：Sobel、Scharr |
| `NppiAxis` | 鏡像翻轉方向：水平／垂直／兩者 |
| `NppCmpOp` | 比較運算子 |
| `NppiBorderType` | 邊界處理：常數、複製、環繞、鏡射（見 [[NPP-Ch03-ImageProcessingConventions]]） |
| `NppiAlphaOp` | Alpha 合成模式：over/in/out/atop/xor/plus，含預乘版本 |
| `NppDataType`／`NppiChannels` | 資料型別與通道數標示，供 nppiPlus 系列使用 |
| `NppHintAlgorithm` | 速度/精度提示（目前版本被忽略） |

較專門的列舉：`NppiHuffmanTableType`(DC/AC表)、`NppsZCType`(過零率計算方式)、`NppiWatershedSegmentBoundaryType`(分水嶺分割邊界樣式)。

## 4. 常數
`NPP_MIN_xx` / `NPP_MAX_xx`：各資料型別的最小/最大值（例：`NPP_MAX_8U`=255），以及 `NPP_MINABS_32F` 等最小正浮點數。

---
上一章：[[NPP-Ch04-SignalProcessingConventions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch06-CoreNPPFunctions]]
