---
title: DeepStream 7.1 Gst-nvjpegdec 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvjpegdec.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvjpegdec JPEG/MJPEG 硬體解碼插件：dGPU 用 libnvjpeg 輸出 RGB、Jetson 用硬體加速器輸出 I420，ARM SBSA 需改用 nvimagedec。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvjpegdec
  - JPEG
---

# DeepStream 7.1 Gst-nvjpegdec 插件

## 一、功能概述

- dGPU 與 Jetson 上**首選的 JPEG 解碼器**
- dGPU：基於 CUDA toolkit 的 **libnvjpeg**；Jetson：平台專用硬體加速器
- **內建 parser**，不需另加 `jpegparse`
- ⚠️ **不適用 ARM + dGPU（arm-sbsa）**，請改用 [[DS710-PG-Gst-nvimagedec]]；這些平台上可能列出 OSS 版 nvjpegdec，不要使用

| 平台 | 輸入 | 輸出 |
|------|------|------|
| dGPU | JPEG 基本串流 | RGB |
| Jetson | JPEG 基本串流 | I420 |

| 功能 | 版本 |
|------|------|
| JPEG 解碼、MJPEG 解碼 | DS 4.0 |

## 二、GObject 屬性

| 屬性 | 說明 | 平台 |
|------|------|------|
| `gpu-id` | 解碼用 GPU | dGPU |
| `DeepStream` | 控制參數（輸出 NvBufSurface 用） | Jetson |

> 7.1 官方頁面屬性表很精簡，完整屬性請以 `gst-inspect-1.0 nvjpegdec` 為準。

## 三、範例

```bash
# 單張 JPEG → 推論
gst-launch-1.0 filesrc location=image.jpg ! nvjpegdec ! nvvideoconvert \
  ! "video/x-raw(memory:NVMM), format=NV12" ! m.sink_0 \
  nvstreammux name=m batch-size=1 width=1920 height=1080 \
  ! nvinfer config-file-path=config_infer_primary.txt ! ...

# MJPEG 檔案 / USB 攝影機
gst-launch-1.0 v4l2src device=/dev/video0 ! "image/jpeg" ! nvjpegdec ! nvvideoconvert ! ...
```

## 相關筆記

- [[DS710-PG-Gst-nvimagedec]] — ARM SBSA 用
- [[DS710-PG-Gst-nvjpegenc]] — JPEG 編碼
