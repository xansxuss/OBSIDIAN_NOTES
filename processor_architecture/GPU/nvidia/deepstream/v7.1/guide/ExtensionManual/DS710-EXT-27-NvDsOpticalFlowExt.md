---
title: DeepStream 7.1 Extensions Manual - NvDsOpticalFlowExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsOpticalFlowExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 光流元件：NvDsOpticalFlow（nvof 硬體光流）與 NvDsOpticalFlowVisual（nvofvisual 視覺化）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - OpticalFlow
---

# DeepStream 7.1 NvDsOpticalFlowExt

> ⚠️ 7.1 本頁拒絕自動擷取，參數依插件屬性補充，請以 Composer 元件屬性為準。

## 中繼資料

- UUID：`814ef803-7b37-4a3d-8b95-5fc483824712`

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsOpticalFlow` | INvDsElement | 包裝 Gst-nvof：硬體光流加速器（dGPU Turing、Jetson Xavier 以後）計算 motion vector |
| `NvDsOpticalFlowVisual` | INvDsElement | 包裝 Gst-nvofvisual：以大小與方向視覺化光流（Component ID `ab8b128c-98fe-3621-84f7-c8b26fa4736d`） |

## 參數（依 nvof / nvofvisual 插件屬性）

| 元件 | 參數 |
|------|------|
| NvDsOpticalFlow | `gpu-id`、`preset-level`、`grid-size`、`pool-size`、`dump-of-meta`、`video-in`、`video-out`（NV12） |
| NvDsOpticalFlowVisual | `gpu-id`、`video-in`、`video-out`（RGBA） |

光流結果以 `NvDsOpticalFlowMeta` 附在 frame meta，GXF 端可用 `NvDsGxfOpticalFlowDataTranslator` 轉換。

## 相關筆記

- [[DS710-PG-Gst-nvof]] / [[DS710-PG-Gst-nvofvisual]]
