---
title: NPP Ch11 - Image Geometry Transforms Functions
source: https://docs.nvidia.com/cuda/npp/image_geometry_transforms_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPIG子庫幾何轉換函式族：Resize/Remap/Rotate/Mirror、Affine與Perspective仿射透視轉換(含Batch/Backwards/Quad-Based)
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPIG
  - geometry-transform
  - affine
  - perspective
  - nvidia
---

# 第 11 章 Image Geometry Transforms Functions

對應子函式庫 **NPPIG**，處理影像的空間變換，核心概念是「像素取樣(Pixel Interpolation)」。

## 1. Geometric Transform API 共通概念
- 所有幾何轉換都需指定 `NppiInterpolationMode`(見 [[NPP-Ch05-DataTypesStructsEnums]])：最近鄰/線性/三次/Lanczos/超取樣
- 轉換採「反向映射」：對每個目標像素座標，反推回來源影像座標取樣，避免目標影像出現空洞

## 2. Resize
- `ResizeSqrPixel`：舊版 API，以縮放係數表示
- `Resize`：新版 API，直接指定目標尺寸
- `ResizeBatch`：批次縮放多張影像（適合多路視訊管線統一前處理尺寸）

## 3. Remap
依使用者提供的座標映射表(`pXMap`/`pYMap`)，對每個目標像素查表取得來源座標並取樣——可實現任意扭曲效果，是鏡頭畸變校正(lens distortion correction)的常見實作基礎。

## 4. Rotate / Mirror
- `Rotate`：任意角度旋轉（非 90 度整數倍也支援，因採插值取樣）
- `Mirror`：依 `NppiAxis`(水平/垂直/兩者) 翻轉

## 5. Affine Transforms(仿射轉換)
- `Affine Transform`：套用 2×3 仿射矩陣（平移、旋轉、縮放、斜切的組合）
- `Affine Transform Batch`：批次版本
- `Backwards Affine Transform`：反向仿射（已知目標→來源映射矩陣時使用，省去矩陣反轉步驟）
- `Quad-Based Affine Transform`：以來源/目標四邊形的對應頂點座標直接推算仿射矩陣再轉換

## 6. Perspective Transforms(透視轉換)
- `Perspective Transform`：套用 3×3 透視矩陣（可處理非平行投影，如鳥瞰圖轉換）
- `Perspective Transform Utility Functions`：矩陣運算輔助函式
- 同樣提供 `Batch`、`Backwards`、`Quad-Based` 變體，概念與仿射轉換對應

## 7. 典型應用
- 影像縮放至模型輸入尺寸：`Resize`
- 魚眼/廣角鏡頭校正：`Remap`
- 車牌/文件掃描的透視校正：`Quad-Based Perspective Transform`（四個角點對應到矩形）
- 多路視訊統一座標系拼接：`Affine`/`Perspective` 搭配事先標定矩陣

---
上一章：[[NPP-Ch10-ImageFilteringFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch12-ImageLinearTransformsFunctions]]
