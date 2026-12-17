---
title: DeepStream 7.1 Gst-nvimageenc 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvimageenc.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvimageenc 在 dGPU 與 ARM+dGPU（SBSA）上將 RGB 編碼為 JPEG，SBSA 平台取代 nvjpegenc。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvimageenc
  - JPEG
  - SBSA
---

# DeepStream 7.1 Gst-nvimageenc 插件

## 一、功能概述

- 在 dGPU 與 **ARM + dGPU（arm-sbsa）** 上做 JPEG 編碼
- arm-sbsa 平台取代 [[DS710-PG-Gst-nvjpegenc]]

| 方向 | 內容 |
|------|------|
| 輸入 | RGB Gst Buffer |
| 輸出 | JPEG 編碼 Gst Buffer |

| 功能 | 版本 |
|------|------|
| JPEG 編碼 | DS 6.4 |

## 二、GObject 屬性

| 屬性 | 說明 | 平台 |
|------|------|------|
| `gpu-id` | 編碼用 GPU（例 `gpu-id=0`） | dGPU、ARM+dGPU |

## 三、範例

```bash
... ! nvvideoconvert ! "video/x-raw(memory:NVMM), format=RGB" \
    ! nvimageenc ! multifilesink location=frame_%05d.jpg
```

## 相關筆記

- [[DS710-PG-Gst-nvimagedec]] — SBSA 解碼
- [[DS710-PG-Gst-nvjpegenc]] — x86 dGPU / Jetson 首選
