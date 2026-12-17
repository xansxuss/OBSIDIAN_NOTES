---
title: DeepStream 7.1 Gst-nvofvisual 插件（光流視覺化）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvofvisual.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvofvisual 將 nvof 光流運動向量轉為 HSV 色彩編碼 RGBA 影像（方向→色相、大小→明度）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvofvisual
  - OpticalFlow
---

# DeepStream 7.1 Gst-nvofvisual 插件（光流視覺化）

## 一、功能概述

將光流運動向量（MV）轉為**色彩編碼影像**：

| HSV 分量 | 對應 |
|----------|------|
| 色相（Hue） | 流動**方向** |
| 明度（Value） | 流動**大小** |
| 飽和度（Saturation） | 固定 255（最大，利於辨識） |

| 方向 | 內容 |
|------|------|
| 輸入 | NV12 / RGBA 幀 + 來自 [[DS710-PG-Gst-nvof]] 的 `NvDsOpticalFlowMeta` |
| 輸出 | RGBA 色彩編碼影像 |

## 二、GObject 屬性

| 屬性 | 說明 |
|------|------|
| `gpu-id` | GPU 編號（僅 dGPU） |

## 三、範例

```bash
... ! nvof ! nvofvisual ! nvvideoconvert ! nveglglessink
```

## 相關筆記

- [[DS710-PG-Gst-nvof]] — 光流計算
