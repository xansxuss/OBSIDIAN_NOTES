---
title: DeepStream 6.4 插件指南 - Gst-nvvideotestsrc
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvvideotestsrc.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvvideotestsrc以CUDA直接生成GPU測試畫面(NVMM)，支援SMPTE/Mandelbrot等圖樣，僅限X86平台。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvvideotestsrc
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvvideotestsrc

## 功能概述

`Gst-nvvideotestsrc` 使用 **CUDA** 直接在 **GPU 輸出緩衝區**（`video/x-raw(memory:NVMM)`）上生成各種格式與圖樣的測試視訊資料，用於在沒有真實攝影機/串流來源時測試管線。插件也可用於輸入原始視訊並在輸出端產生對應 GPU buffer，並提供**人為製造緩衝延遲抖動（jitter）**的屬性，用來在本機模擬網路不穩定的狀況。

> **平台限制**：目前**僅支援 X86 平台**；尚未支援「Jetson + dGPU」組合。

## 輸出格式

NV12、I420、RGBA、UYVP、BGRA64_LE、RGB10A2_LE（均為 NVMM）

## 主要控制參數

| 屬性 | 說明 |
|---|---|
| `pattern` | 測試圖樣：`0`=SMPTE（預設）、`2`=Gradient（漸層）、`mandelbrot`=曼德博碎形圖樣等 |
| `animation-mode` | 動畫圖樣的計數器，控制動畫播放方式（如依wall-time或依frame數） |
| `gpu-id` | 生成測試畫面所用 GPU 裝置 |
| `memtype` | 輸出記憶體類型 |
| `blocksize` | 區塊大小 |

## 典型管線片段

```bash
# 預設 SMPTE 彩條圖樣，720p 60Hz
gst-launch-1.0 nvvideotestsrc ! queue ! nveglglessink -e

# 曼德博碎形圖樣，1080p 60Hz
gst-launch-1.0 nvvideotestsrc pattern=mandelbrot ! \
  'video/x-raw(memory:NVMM), width=1920, height=1080, framerate=60/1' ! \
  queue ! nveglglessink -e

# 漸層圖樣，720p 60Hz
gst-launch-1.0 nvvideotestsrc pattern=2 ! queue ! nveglglessink -e
```

## 相關筆記

- [[DS640-PG-Gst-nvstreammux]] — 常見的下游batch輸入元件，可用於快速驗證多路管線（不需真實串流）
