---
title: DeepStream 6.4 Extensions Manual - NvDsOpticalFlowExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsOpticalFlowExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 光流元件：NvDsOpticalFlow(nvof硬體光流)與NvDsOpticalFlowVisual(nvofvisual視覺化)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - OpticalFlow
---

# DeepStream 6.4 NvDsOpticalFlowExt

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsOpticalFlow` | INvDsElement | 包裝 Gst-nvof：硬體光流加速器（dGPU Turing、Jetson Xavier 以後）計算 motion vector |
| `NvDsOpticalFlowVisual` | INvDsElement | 包裝 Gst-nvofvisual：以大小與方向視覺化光流 |

> 光流硬體加速器不支援 Tesla P4 / Jetson Nano / TX2 / TX1（見 [[DS640-Troubleshooting-FAQ]] FAQ）。

## 參數（依 nvof / nvofvisual 插件屬性）

| 元件 | 參數 |
|------|------|
| NvDsOpticalFlow | `gpu-id`、`preset-level`、`grid-size`、`pool-size`、`dump-of-meta`、`video-in`、`video-out`（NV12） |
| NvDsOpticalFlowVisual | `gpu-id`、`video-in`、`video-out`（RGBA） |

光流結果以 `NvDsOpticalFlowMeta` 附在 frame meta，GXF 端可用 `NvDsGxfOpticalFlowDataTranslator` 轉換。

## 相關筆記

- [[DS640-PG-Gst-nvof]] / [[DS640-PG-Gst-nvofvisual]]
