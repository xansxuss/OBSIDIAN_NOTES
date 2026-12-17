---
title: DeepStream 7.1 Gst-nvjpegenc 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvjpegenc.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvjpegenc JPEG 編碼插件：dGPU 用 libnvjpeg、Jetson 用硬體加速器，支援格式與 quality / OutputGray 等屬性。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvjpegenc
  - JPEG
---

# DeepStream 7.1 Gst-nvjpegenc 插件

## 一、功能概述

- dGPU 與 Jetson 上**首選的 JPEG 編碼器**
- dGPU：基於 libnvjpeg；Jetson：平台專用硬體加速器
- ⚠️ **ARM + dGPU（arm-sbsa）不提供**，請改用 [[DS710-PG-Gst-nvimageenc]]

| 平台 | 輸入 |
|------|------|
| dGPU | I420、RGB（NVMM） |
| Jetson | I420、NV12（NVMM）；另接受 SW RAW 的 I420、YV12、GRAY8 |

輸出：JPEG 位元流。

| 功能 | 版本 |
|------|------|
| JPEG 編碼 | DS 6.3 |

## 二、GObject 屬性

| 屬性 | 說明 | 值 | 平台 |
|------|------|-----|------|
| `quality` | 編碼品質 | 0~100（例 90） | dGPU、Jetson |
| `Enableperf` | 量測編碼時間 | Bool | Jetson |
| `Idct-method` | IDCT 演算法：0 iSlow、1 iFast、2 Float | Enum | Jetson |
| `OutputGray` | 輸出灰階（需 I420 輸入） | Bool | dGPU |

## 三、範例

```bash
# 擷取第一幀存成 JPEG
gst-launch-1.0 filesrc location=sample_1080p_h264.mp4 ! qtdemux ! h264parse ! nvv4l2decoder \
  ! nvvideoconvert ! "video/x-raw(memory:NVMM), format=I420" \
  ! nvjpegenc quality=90 ! multifilesink location=frame_%05d.jpg max-files=10
```

> 若需在管線中**只對偵測到的物件裁圖存檔**，可用 DeepStream object encoder API（`nvds_obj_enc_*`）；DS 7.1 Python binding 新增 `NvDsObjEncOutParams`、`NvDsObjEncUsrArgs`（見 [[DS710-RN]]）。

## 相關筆記

- [[DS710-PG-Gst-nvjpegdec]] — JPEG 解碼
- [[DS710-PG-Gst-nvimageenc]] — SBSA 用編碼器
