---
title: DeepStream 6.4 插件指南 - Gst-nvofvisual
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvofvisual.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvofvisual將Gst-nvof輸出的光流向量視覺化為HSV色彩編碼RGBA影像。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvofvisual
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvofvisual

## 功能概述

`Gst-nvofvisual` 將 [[DS640-PG-Gst-nvof]] 輸出的運動向量資料**視覺化**，做法類似 OpenCV 的光流視覺化範例：計算二維流向量的**角度（方向）與幅值（大小）**，分別對應 HSV（Hue Saturation Value）色彩空間的：

- **色相（Hue）**：表示流動方向
- **明度（Value）**：表示流動幅值大小
- **飽和度**：固定設為最大值 255，以求最佳可視效果

最終將 HSV 結果轉換輸出為 RGBA 彩色編碼影像。

## 輸入與輸出

- **輸入**：GStreamer buffer（NV12/RGBA 格式畫面）+ `Gst-nvof` 插件產生的 `NvDsOpticalFlowMeta`（內含運動向量資料）
- **輸出**：GStreamer buffer，RGBA 格式，由運動向量資料轉換成的色彩編碼影像

## 控制參數

| 屬性 | 說明 |
|---|---|
| `gpu-id` | 用於光流視覺化運算的 GPU 裝置 ID（dGPU 限定） |

## 相關筆記

- [[DS640-PG-Gst-nvof]] — 上游光流偵測插件，本插件消費其輸出的 metadata
