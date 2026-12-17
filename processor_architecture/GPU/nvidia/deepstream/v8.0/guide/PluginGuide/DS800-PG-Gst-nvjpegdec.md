---
title: DeepStream 8.0 Gst-nvjpegdec 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvjpegdec.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvjpegdec JPEG/MJPEG硬體解碼插件：dGPU用libnvjpeg輸出RGB、Jetson用硬體加速器輸出I420，ARM SBSA需改用nvimagedec。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvjpegdec
  - JPEG
---

# DeepStream 8.0 Gst-nvjpegdec 插件

## 一、功能概述

- dGPU 與 Jetson 上**首選的 JPEG 解碼器**
- dGPU：基於 CUDA toolkit 的 **libnvjpeg**；Jetson：平台專用硬體加速器
- **內建 parser**，不需另加 `jpegparse`
- ⚠️ **不適用 ARM + dGPU（arm-sbsa）**，請改用 [[DS800-PG-Gst-nvimagedec]]

| 平台 | 輸入 | 輸出 |
|------|------|------|
| dGPU | JPEG 基本串流 | RGB |
| Jetson | JPEG 基本串流 | I420 |

## 二、GObject 屬性

| 屬性 | 說明 | 平台 |
|------|------|------|
| `gpu-id` | 解碼用 GPU | dGPU |

> 完整屬性請以 `gst-inspect-1.0 nvjpegdec` 為準。

## 三、範例

```bash
gst-launch-1.0 filesrc location=image.jpg ! nvjpegdec ! nvvideoconvert \
  ! "video/x-raw(memory:NVMM), format=NV12" ! m.sink_0 \
  nvstreammux name=m batch-size=1 width=1920 height=1080 \
  ! nvinfer config-file-path=config_infer_primary.txt ! ...
```

## 相關筆記

- [[DS800-PG-Gst-nvimagedec]] — ARM SBSA 用
- [[DS800-PG-Gst-nvjpegenc]] — JPEG 編碼
