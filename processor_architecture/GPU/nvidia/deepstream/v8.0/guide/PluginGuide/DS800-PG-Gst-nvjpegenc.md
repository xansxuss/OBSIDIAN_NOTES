---
title: DeepStream 8.0 Gst-nvjpegenc 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvjpegenc.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvjpegenc JPEG編碼插件：dGPU用libnvjpeg、Jetson用硬體加速器，支援格式與quality/OutputGray等屬性。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvjpegenc
  - JPEG
---

# DeepStream 8.0 Gst-nvjpegenc 插件

## 一、功能概述

- dGPU 與 Jetson 上**首選的 JPEG 編碼器**
- dGPU：基於 libnvjpeg；Jetson：平台專用硬體加速器
- ⚠️ **ARM + dGPU（arm-sbsa）不提供**，請改用 [[DS800-PG-Gst-nvimageenc]]

| 平台 | 輸入 |
|------|------|
| dGPU | I420、RGB（NVMM） |
| Jetson | I420、NV12（NVMM）；另接受 SW RAW 的 I420、YV12、GRAY8 |

輸出：JPEG 位元流。

## 二、GObject 屬性

| 屬性 | 說明 | 值 | 平台 |
|------|------|-----|------|
| `quality` | 編碼品質 | 0~100（例 90） | dGPU、Jetson |
| `Enableperf` | 量測編碼時間 | Bool | Jetson |
| `Idct-method` | IDCT 演算法：0 iSlow、1 iFast、2 Float | Enum | Jetson |
| `OutputGray` | 輸出灰階（需 I420 輸入） | Bool | dGPU |

## 三、範例

```bash
gst-launch-1.0 filesrc location=sample_1080p_h264.mp4 ! qtdemux ! h264parse ! nvv4l2decoder \
  ! nvvideoconvert ! "video/x-raw(memory:NVMM), format=I420" \
  ! nvjpegenc quality=90 ! multifilesink location=frame_%05d.jpg max-files=10
```

> 若需在管線中**只對偵測到的物件裁圖存檔**，可用 DeepStream object encoder API（`nvds_obj_enc_*`）。

## 相關筆記

- [[DS800-PG-Gst-nvjpegdec]] — JPEG 解碼
- [[DS800-PG-Gst-nvimageenc]] — SBSA 用編碼器
