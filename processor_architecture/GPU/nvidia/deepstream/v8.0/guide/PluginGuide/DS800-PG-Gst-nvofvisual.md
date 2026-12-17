---
title: DeepStream 8.0 Gst-nvofvisual 插件（光流視覺化）
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvofvisual.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvofvisual將nvof光流運動向量轉為HSV色彩編碼RGBA影像(方向→色相、大小→明度)。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvofvisual
  - OpticalFlow
---

# DeepStream 8.0 Gst-nvofvisual 插件（光流視覺化）

## 一、功能概述

將光流運動向量（MV）轉為**色彩編碼影像**：

| HSV 分量 | 對應 |
|----------|------|
| 色相（Hue） | 流動**方向** |
| 明度（Value） | 流動**大小** |
| 飽和度（Saturation） | 固定 255（最大，利於辨識） |

| 方向 | 內容 |
|------|------|
| 輸入 | NV12 / RGBA 幀 + 來自 [[DS800-PG-Gst-nvof]] 的 `NvDsOpticalFlowMeta` |
| 輸出 | RGBA 色彩編碼影像 |

## 二、GObject 屬性

| 屬性 | 說明 |
|------|------|
| `gpu-id` | GPU 編號（僅 dGPU） |

## 三、範例

```bash
... ! nvof ! nvofvisual ! nvvideoconvert ! autovideosink
```

## 相關筆記

- [[DS800-PG-Gst-nvof]] — 光流計算
