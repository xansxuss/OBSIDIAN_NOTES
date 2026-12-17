---
title: NPP Ch07 - Image Arithmetic And Logical Operations
source: https://docs.nvidia.com/cuda/npp/image_arithmetic_and_logical_operations.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPIAL子庫函式族總覽：AddC/MulC/Sub/Div/Sqrt/Ln/Exp等算術運算、AndC/Or/Xor等邏輯運算、AlphaComp影像合成
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPIAL
  - image-arithmetic
  - alpha-compositing
  - nvidia
---

# 第 7 章 Image Arithmetic And Logical Operations

對應子函式庫 **NPPIAL**。依 [[NPP-Ch03-ImageProcessingConventions]] 的命名規則，常見帶 `C` 後綴者為「與常數運算」，無 `C` 者為「兩張影像逐像素運算」。

## 1. 影像算術運算(Image Arithmetic Functions)
| 函式族 | 說明 |
|--------|------|
| `AddC` / `Add` | 像素值 +常數 ／ 兩影像相加 |
| `MulC` / `MulCScale` / `Mul` / `MulScale` | 乘法，`Scale` 版本自動做結果縮放 |
| `SubC` / `Sub` | 減法 |
| `DivC` / `Div` / `DivRound` | 除法，`DivRound` 提供可選捨入模式 |
| `AbsDiffC` / `AbsDiff` | 絕對差值（常用於變化偵測、背景相減） |
| `AddSquare` / `AddProduct` / `AddWeighted` | 累加平方／乘積／加權累加（常用於統計與影像疊合，如移動平均背景模型） |
| `Abs` / `Sqr` / `Sqrt` / `Ln` / `Exp` | 絕對值、平方、開根號、自然對數、自然指數 |

這些整數版本多半支援 `Sfs`(縮放)後綴（見 [[NPP-Ch02-GeneralConventions]]）；浮點版本(`32f`)則不需要縮放。

## 2. 影像邏輯運算(Image Logical Operations Functions)
`AndC` / `OrC` / `XorC` / `RShiftC` / `LShiftC`（與常數做位元運算／位移）
`And` / `Or` / `Xor` / `Not`（兩影像或單影像的位元運算）

常用於遮罩合成(mask compositing)、浮水印去除、位元平面分解等場景。

## 3. 影像 Alpha 合成(Image Alpha Composition Operations)
| 函式 | 說明 |
|------|------|
| `AlphaCompC` | 以常數 alpha 值做合成 |
| `AlphaComp` | 兩張影像依各自 alpha 通道合成，支援 over/in/out/atop/xor/plus 等模式（`NppiAlphaOp`，見 [[NPP-Ch05-DataTypesStructsEnums]]） |
| `AlphaPremulC` / `AlphaPremul` | 預乘 alpha（premultiplied alpha）版本，避免合成邊緣出現黑邊 |

## 4. 典型應用
- 背景相減 / 動態偵測：`AbsDiff` + `Threshold`(見 [[NPP-Ch15-ImageThresholdCompareOperations]])
- 影像疊加（如 OSD 浮動視窗）：`AlphaComp` 系列
- HDR 合成、曝光融合：`AddWeighted`

---
上一章：[[NPP-Ch06-CoreNPPFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch08-ImageColorConversionFunctions]]
