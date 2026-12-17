---
title: NPP Ch13 - Image Morphological Operations
source: https://docs.nvidia.com/cuda/npp/image_morphological_operations.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPIM子庫形態學運算：Dilation膨脹/Erosion侵蝕基礎運算，與Morph/Close/Open/TopHat/BlackHat/Gradient複合運算
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPIM
  - morphology
  - dilation
  - erosion
  - nvidia
---

# 第 13 章 Image Morphological Operations

對應子函式庫 **NPPIM**，以結構元素(structuring element)對二值化或灰階影像做形態學處理，常接在 [[NPP-Ch15-ImageThresholdCompareOperations]] 之後使用。

## 1. 基礎運算
- **Dilation(膨脹)**：以結構元素擴張前景區域，可填補小孔洞、連接相鄰物件
- **Erosion(侵蝕)**：以結構元素縮小前景區域，可去除小雜訊點、分離黏連物件

## 2. 複合運算(Image Complex Morphological Operations)
| 運算 | 組合方式 | 用途 |
|------|---------|------|
| Morph | 自訂組合 | 泛用形態學框架 |
| Open(開運算) | 先 Erosion 再 Dilation | 去除小雜訊點，保留物件大致形狀 |
| Close(閉運算) | 先 Dilation 再 Erosion | 填補小孔洞、連接相鄰物件 |
| Top Hat | 原圖 − Open(原圖) | 凸顯比結構元素小的亮區特徵 |
| Black Hat | Close(原圖) − 原圖 | 凸顯比結構元素小的暗區特徵 |
| Gradient | Dilation(原圖) − Erosion(原圖) | 取得物件邊緣輪廓 |

## 3. 典型應用
- 二值影像雜訊清理：先 Open 去雜訊點，再 Close 補洞
- 工業瑕疵檢測：Top Hat / Black Hat 凸顯局部亮暗異常區域
- 邊緣/輪廓粗略提取：Gradient（比 Canny 計算量更低，適合即時應用的粗略輪廓）

---
上一章：[[NPP-Ch12-ImageLinearTransformsFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch14-ImageStatisticsFunctions]]
