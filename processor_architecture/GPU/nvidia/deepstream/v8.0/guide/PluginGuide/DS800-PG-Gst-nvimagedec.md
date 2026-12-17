---
title: DeepStream 8.0 Gst-nvimagedec 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvimagedec.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvimagedec以libnvjpeg在dGPU與ARM+dGPU(SBSA)上解碼JPEG輸出RGB，需搭配jpegparse；DS8.0起已開源。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvimagedec
  - JPEG
  - SBSA
---

# DeepStream 8.0 Gst-nvimagedec 插件

## 一、功能概述

- 在 **dGPU 與 ARM + dGPU（arm-sbsa 等）** 上解碼影像，基於 CUDA toolkit 的 libnvjpeg
- 接收 JPEG 位元流，輸出 **RGB**
- **沒有內建 parser**，前面必須加 `jpegparse`
- arm-sbsa 平台上取代 [[DS800-PG-Gst-nvjpegdec]]
- ⚠️ **DS 8.0 起本插件（x86）已開源**，原始碼隨 SDK釋出，可自行修改編譯

| 方向 | 內容 |
|------|------|
| 輸入 | JPEG 基本串流 |
| 輸出 | RGB Gst Buffer |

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

- [[DS800-PG-Gst-nvjpegdec]] — x86 dGPU / Jetson 首選
- [[DS800-PG-Gst-nvimageenc]] — SBSA 編碼
