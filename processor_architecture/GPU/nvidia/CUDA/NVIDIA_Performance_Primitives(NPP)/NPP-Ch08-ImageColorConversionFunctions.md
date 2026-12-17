---
title: NPP Ch08 - Image Color Conversion Functions
source: https://docs.nvidia.com/cuda/npp/image_color_conversion_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPICC子庫色彩轉換函式族：YCbCr/RGB/YUV/HLS/HSV等色彩模型互轉、Debayer、Gamma校正、ColorTwist/ColorLUT、JPEG色彩轉換
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPICC
  - color-conversion
  - debayer
  - nvidia
---

# 第 8 章 Image Color Conversion Functions

對應子函式庫 **NPPICC**，涵蓋色彩模型互轉、取樣格式轉換與色彩處理。

## 1. 色彩處理函式(Color Processing Functions)
- **Color To Gray**：RGB/YUV 轉灰階
- **Color Debayer**：Bayer 感光元件原始資料(RAW)解馬賽克成彩色影像，依 `NppiBayerGridPosition`(見 [[NPP-Ch05-DataTypesStructsEnums]]) 指定排列順序(BGGR/RGGB等)
- **Gamma Correction**：Gamma 校正（含 forward/inverse）
- **ColorTwist / ColorTwistBatch**：以 3×4 或 4×4 矩陣對色彩通道做線性變換（常用於色彩校正、白平衡）
- **ColorLUT / ColorLUTLinear / ColorLUTCubic / ColorLUTTrilinear / ColorLUTPalette**：查表式色彩映射，支援線性/三次/三線性插值與調色盤模式

## 2. 色彩取樣格式轉換(Color Sampling Format Conversion Functions)
YCbCr 各種 chroma subsampling 格式互轉，例如：
- `YCbCr420ToYCbCr411`、`YCbCr422ToYCbCr422`(不同排列)、`YCbCr422ToYCrCb422`
- `YCbCr411ToYCbCr420`、`YCbCr411ToYCrCb420`
- `NV12ToYUV420`（常見於視訊解碼輸出格式與通用 YUV420 之間轉換）

## 3. 色彩模型轉換(Color Model Conversion Functions)
涵蓋 RGB、YUV、YCbCr、XYZ、Lab、HLS、HSV 等色彩空間互轉：
- `RGBToYUV` / `BGRToYUV` / `YUVToRGB` / `YUVToBGR`（含 `Batch`、`BatchAdvanced` 批次版本）
- `RGBToYUV422` / `YUV422ToRGB`
- `XYZToRGB`、`RGBToLUV` / `LUVToRGB`、`BGRToLab` / `LabToBGR`
- `RGBToYCC` / `YCCToRGB`（JPEG 用色彩空間）
- `RGBToHLS` / `HLSToRGB`、`BGRToHLS` / `HLSToBGR`
- `RGBToHSV` / `HSVToRGB`

## 4. JPEG 色彩轉換(JPEG Color Conversion)
- `YCCKToCMYK_JPEG`、`CMYKOrYCCKJPEGToRGB`、`YCCKJPEGOrCMYKToBGR`：JPEG 編碼常用的 YCCK/CMYK 與 RGB/BGR 互轉，通常與 NVJPEG 搭配使用

## 5. 典型應用
- 相機 RAW 處理管線：Debayer → ColorTwist(白平衡/色彩校正) → Gamma
- 視訊解碼後處理：NV12(YUV420)→RGB(供顯示或推論) 用 `YUVToRGB` 或 `YUVToBGR`
- HSV/HLS 用於色彩分割、物件追蹤前處理

---
上一章：[[NPP-Ch07-ImageArithmeticLogicalOperations]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch09-ImageDataExchangeInitializationFunctions]]
