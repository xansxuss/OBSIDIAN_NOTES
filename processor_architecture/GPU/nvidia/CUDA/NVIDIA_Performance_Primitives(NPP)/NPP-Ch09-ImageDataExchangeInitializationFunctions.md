---
title: NPP Ch09 - Image Data Exchange And Initialization Functions
source: https://docs.nvidia.com/cuda/npp/image_data_exchange_and_initialization_functions.html
author: NVIDIA Corporation
published:
created: 2026-12-15
description: NPPIDEI子庫資料交換函式族：Set/Copy各變體、Border擴張、Convert/Scale位元深度轉換、Transpose、Swap Channels
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - NPP
  - NPPIDEI
  - bit-depth-conversion
  - border-padding
  - nvidia
---

# 第 9 章 Image Data Exchange And Initialization Functions

對應子函式庫 **NPPIDEI**，負責影像的搬移、初始化與格式轉換，不涉及數值運算。

## 1. Set 系列（初始化）
- `Set`：以常數值填滿整張影像
- `Masked Set`：只填滿 mask 非零區域
- `Channel Set`：只填滿指定通道

## 2. Copy 系列
| 函式 | 說明 |
|------|------|
| `Copy` / `Masked Copy` | 一般複製／依 mask 複製 |
| `Channel Copy` / `Extract Channel Copy` / `Insert Channel Copy` | 複製單一通道／從多通道抽出單通道／把單通道插回多通道 |
| `Packed To Planar` / `Planar To Packed Channel Copy` | packed(交錯)與 planar(分離平面) 佈局互轉 |
| `Copy Constant / Replicate / Wrap Border` | 以常數值／邊緣複製／環繞方式擴張影像邊界（見 [[NPP-Ch03-ImageProcessingConventions]] 的邊界取樣處理） |
| `Copy Sub-Pixel` | 次像素精度複製（內含插值） |

## 3. 位元深度轉換
- **Convert Bit Depth**：不同整數/浮點型別間轉換，含 Increased／Decreased 子類（例如 8u→16u、32f→8u）
- **Scale Bit Depth**：轉換時同時依數值範圍做縮放，含 Higher／Lower 子類（例如 8u 的 0~255 線性映射到 16u 的 0~65535）

兩者差異：Convert 只轉型別、不改變數值大小；Scale 會依照目標型別的動態範圍重新縮放數值。

## 4. 其他資料搬移
- `Duplicate Channel`：將單通道複製成多通道（如灰階轉 3 通道顯示）
- `Transpose`：影像轉置（行列互換）
- `Swap Channels`：通道順序互換（如 RGB↔BGR，顯示卡/編碼器常見差異）

## 5. 典型應用
- 視訊管線格式轉換：解碼器輸出通常是 planar YUV，顯示/推論常需 packed RGB，用 Packed/Planar Copy 搭配色彩轉換（[[NPP-Ch08-ImageColorConversionFunctions]]）
- 推論前處理：`Convert`/`Scale Bit Depth` 把 8-bit 影像轉為模型需要的 float
- 濾波前置：用 `CopyConstBorder` 等先擴張影像，避免邊界未定義行為

---
上一章：[[NPP-Ch08-ImageColorConversionFunctions]]｜索引：[[NPP-_index|NPP 索引]]｜下一章：[[NPP-Ch10-ImageFilteringFunctions]]
