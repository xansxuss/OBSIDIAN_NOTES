---
title: "DeepStream 8.0 Plugin Guide — Gst-nvvideotestsrc"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvvideotestsrc.html
author:
published:
created: 2026-11-20
description: Gst-nvvideotestsrc 測試影像來源插件，以 CUDA 產生 NVMM GPU 緩衝區，僅支援 x86
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvvideotestsrc
  - 測試影像
  - CUDA
---

## 功能概述

Gst-nvvideotestsrc 使用 CUDA 產生測試影像，直接寫入 GPU 輸出緩衝區（`video/x-raw(memory:NVMM)`）。也可以讀取原始影像檔作為輸入。

> **注意：僅支援 x86（dGPU）平台，Jetson 不支援**

- **輸出格式**：NV12、I420、RGBA、UYVP、BGRA64_LE、RGB10A2_LE（NVMM）
- 提供 `jitter` 屬性，可模擬網路延遲條件

---

## 測試圖案（`pattern`）

| 值 | 名稱 | 說明 |
|----|------|------|
| 0 | SMPTE | SMPTE 色彩條（預設） |
| 1 | Mandelbrot | Mandelbrot 碎形圖 |
| 2 | Gradient | 漸層圖案 |

---

## 主要 Gst Properties

| 屬性 | 說明 | 預設值 |
|------|------|--------|
| `pattern` | 測試圖案類型（0 SMPTE、1 Mandelbrot、2 Gradient） | 0 |
| `gpu-id` | GPU 裝置 ID | 0 |
| `animation-mode` | 動畫模式（0 frame-based、1 wall-time、2 running-time） | 0 |
| `memtype` | 輸出緩衝區記憶體類型 | — |
| `blocksize` | buffer 大小 | — |
| `is-live` | 是否作為 live source（依 FPS 設定引入延遲） | false |
| `do-timestamp` | 自動加上時間戳記 | false |
| `location` | 原始影像檔路徑（指定後以檔案代替 pattern） | — |
| `max-jitter` | 最大 jitter 值（≥0） | 0 |
| `fixed-jitter` | 固定 jitter 值 | — |

---

## 範例 Pipeline

```bash
# 預設 SMPTE 圖案 720p 60Hz
gst-launch-1.0 nvvideotestsrc ! queue ! nveglglessink -e

# Mandelbrot 圖案 1080p 60Hz
gst-launch-1.0 nvvideotestsrc pattern=mandelbrot ! \
  'video/x-raw(memory:NVMM), width=1920, height=1080, framerate=60/1' ! \
  queue ! nveglglessink -e

# 漸層圖案
gst-launch-1.0 nvvideotestsrc pattern=2 ! queue ! nveglglessink -e
```

---

## 相關筆記

- [[DS800-PG-Gst-nvurisrcbin]] — 一般 URI 來源插件
- [[DS800-PG-Gst-nvstreammux]] — 串流多工插件（下游）
