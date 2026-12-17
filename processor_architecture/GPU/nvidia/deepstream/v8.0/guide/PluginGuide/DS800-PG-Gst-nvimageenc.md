---
title: DeepStream 8.0 Gst-nvimageenc 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvimageenc.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvimageenc在dGPU與ARM+dGPU(SBSA)上將RGB編碼為JPEG，SBSA平台取代nvjpegenc；DS8.0起已開源。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvimageenc
  - JPEG
  - SBSA
---

# DeepStream 8.0 Gst-nvimageenc 插件

## 一、功能概述

- 在 dGPU 與 **ARM + dGPU（arm-sbsa）** 上做 JPEG 編碼
- arm-sbsa 平台取代 [[DS800-PG-Gst-nvjpegenc]]
- ⚠️ **DS 8.0 起本插件已開源**

| 方向 | 內容 |
|------|------|
| 輸入 | RGB Gst Buffer |
| 輸出 | JPEG 編碼 Gst Buffer |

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

- [[DS800-PG-Gst-nvimagedec]] — SBSA 解碼
- [[DS800-PG-Gst-nvjpegenc]] — x86 dGPU / Jetson 首選
