---
title: NPP Ch10 - Image Filtering Functions
source: https://docs.nvidia.com/cuda/npp/image_filtering_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPIF子庫濾波函式族：1D/2D線性濾波、卷積、Rank/Fixed濾波器(Sobel/Gauss等)、電腦視覺濾波(Canny/Harris/Hough/HOG)、FloodFill、Watershed
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPIF
  - image-filtering
  - computer-vision
  - watershed
  - nvidia
---

# 第 10 章 Image Filtering Functions

對應子函式庫 **NPPIF**，是 NPP 中功能最廣的一類，從基礎線性濾波到完整電腦視覺演算法都包含在內。

## 1. 線性濾波基礎
- **Image 1D Linear Filters**：`FilterColumn`／`FilterRow`（含 `Border`、`32f` 浮點版本），行/列方向各自套用 1D kernel
- **Image Convolution**：通用 2D 卷積（自訂任意 kernel）
- **2D Fixed Linear Filters**：固定係數的常見濾波器（如均值濾波 Box Filter）

## 2. Rank Filters（排序濾波）
`Max` / `Min` / `Median`：以鄰域中的最大值/最小值/中位數取代中心像素，常用於去噪（中值濾波對椒鹽雜訊特別有效）

## 3. Fixed Filters（固定邊緣/平滑濾波器）
`Prewitt`、`Scharr`、`Sobel`（見 [[NPP-Ch05-DataTypesStructsEnums]] 的 `NppiDifferentialKernel`）、`Roberts`、`Laplace`：各種微分邊緣偵測算子
`Gauss`（含 `Advanced`、`Border`、`Pyramid Layer Down Border`）：高斯模糊，`Pyramid` 版本用於建立影像金字塔（多尺度特徵偵測常用）

## 4. 電腦視覺濾波函式(Computer Vision Filtering Functions)
| 函式 | 說明 |
|------|------|
| `Distance Transform` | 計算每個像素到最近前景/背景邊界的距離 |
| `Canny` | Canny 邊緣偵測（含非極大值抑制與雙閾值） |
| `Harris` | Harris 角點偵測 |
| `Hough Line` | Hough 直線偵測 |
| `HOG` | 方向梯度直方圖(Histogram of Oriented Gradients)特徵描述子，常用於行人偵測等傳統物件偵測 |

## 5. 影像填色與分割
- **Image Filter Flood Fill**：區域填色（類似小畫家的油漆桶工具）
- **Label Markers**：連通元件標記(connected component labeling)
- **Bound Segments**：分割區域邊界提取
- **Watershed Segmentation**：分水嶺演算法分割，常搭配 `Distance Transform` 或梯度影像做種子區域分割

## 6. 典型應用
- 前處理去噪：Median/Gauss → 後續偵測或推論
- 傳統電腦視覺管線：Sobel/Canny(邊緣) → Hough(直線擬合) 或 Harris(角點)
- 醫學影像/工業檢測分割：Watershed + Label Markers

---
上一章：[[NPP-Ch09-ImageDataExchangeInitializationFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch11-ImageGeometryTransformsFunctions]]
