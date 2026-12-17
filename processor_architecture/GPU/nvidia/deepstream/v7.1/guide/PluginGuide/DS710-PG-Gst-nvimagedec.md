---
title: DeepStream 7.1 Gst-nvimagedec 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvimagedec.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvimagedec 以 libnvjpeg 在 dGPU 與 ARM+dGPU（SBSA）上解碼 JPEG 輸出 RGB，需搭配 jpegparse。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvimagedec
  - JPEG
  - SBSA
---

# DeepStream 7.1 Gst-nvimagedec 插件

## 一、功能概述

- 在 **dGPU 與 ARM + dGPU（arm-sbsa 等）** 上解碼影像，基於 CUDA toolkit 的 libnvjpeg
- 接收 JPEG 位元流，輸出 **RGB**
- **沒有內建 parser**，前面必須加 `jpegparse`
- arm-sbsa 平台上取代 [[DS710-PG-Gst-nvjpegdec]]

| 方向 | 內容 |
|------|------|
| 輸入 | JPEG 基本串流 |
| 輸出 | RGB Gst Buffer |

| 功能 | 版本 |
|------|------|
| 可切換輸出 buffer pool | DS 6.4 |

## 二、GObject 屬性

| 屬性 | 說明 | 平台 |
|------|------|------|
| `gpu-id` | 解碼用 GPU | dGPU、ARM+dGPU |
| `needs-pool` | 啟用 / 停用輸出 buffer pool | dGPU、ARM+dGPU |

## 三、範例

```bash
gst-launch-1.0 filesrc location=image.jpg ! jpegparse ! nvimagedec needs-pool=1 \
  ! nvvideoconvert ! "video/x-raw(memory:NVMM), format=NV12" ! ...
```

## 相關筆記

- [[DS710-PG-Gst-nvjpegdec]] — x86 dGPU / Jetson 首選
- [[DS710-PG-Gst-nvimageenc]] — SBSA 編碼
