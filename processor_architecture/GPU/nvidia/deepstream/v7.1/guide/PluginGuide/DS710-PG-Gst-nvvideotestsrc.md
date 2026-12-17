---
title: DeepStream 7.1 Gst-nvvideotestsrc 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvvideotestsrc.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvvideotestsrc 以 CUDA 直接在 GPU buffer 產生測試影像或讀取 raw 檔，含 jitter 模擬網路狀況，僅 x86。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvvideotestsrc
  - 測試
---

# DeepStream 7.1 Gst-nvvideotestsrc 插件

## 一、功能概述

- 用 **CUDA 直接在 GPU 輸出 buffer** 產生測試影像（省去 CPU 產生再上傳）
- 也可讀取 raw 影像檔輸出為 GPU buffer
- **jitter 屬性**可在本機模擬網路抖動
- 目前**僅 x86**（Jetson + dGPU 尚未支援）

輸出：`video/x-raw(memory:NVMM)`，格式 NV12 / I420 / RGBA。

## 二、GObject 屬性

| 屬性 | 說明 | 預設 |
|------|------|------|
| `pattern` | 0 SMPTE 色條、1 Mandelbrot、2 Gradient | 0 |
| `animation-mode` | 0 幀數、1 wall-clock、2 running time | 0 |
| `gpu-id` | 配置 buffer 的 GPU | 0 |
| `memtype` | 1 host/pinned、2 device、3 unified | 2 |
| `blocksize` | 每 buffer 讀取 bytes（-1 預設） | 4096 |
| `num-buffers` | EOS 前輸出幀數（-1 無限） | -1 |
| `do-timestamp` | 套用 stream time | false |
| `is-live` | 即時來源（依 caps FPS 加延遲） | false |
| `location` | raw 影像檔路徑（設定後覆蓋 pattern） | NULL |
| `file-loop` | 循環讀檔 | false |
| `max-jitter` | 每 buffer 隨機抖動（ms），需 `is-live=true` | 0 |
| `fixed-jitter` | 循環抖動清單（ms，分號分隔），覆蓋 max-jitter，需 `is-live=true` | "" |

## 三、範例

```bash
# Mandelbrot 1080p60
gst-launch-1.0 nvvideotestsrc pattern=mandelbrot \
  ! 'video/x-raw(memory:NVMM), width=1920, height=1080, framerate=60/1' \
  ! queue ! nveglglessink -e

# 模擬網路抖動測 streammux 行為
gst-launch-1.0 nvvideotestsrc is-live=true fixed-jitter="0;5;40;0;10" \
  ! 'video/x-raw(memory:NVMM), format=NV12, width=1280, height=720, framerate=30/1' \
  ! m.sink_0 nvstreammux name=m batch-size=1 width=1280 height=720 live-source=1 ! fakesink sync=1
```

## 相關筆記

- [[DS800-PG-Gst-nvvideotestsrc]] — DS 8.0 版本（可對照）
