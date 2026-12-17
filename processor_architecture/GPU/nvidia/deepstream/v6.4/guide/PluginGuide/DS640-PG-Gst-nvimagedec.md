---
title: DeepStream 6.4 插件指南 - Gst-nvimagedec（6.4新增）
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvimagedec.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvimagedec(DS6.4新插件)基於CUDA libnvjpeg的JPEG解碼插件，支援dGPU與ARM+dGPU平台。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvimagedec
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvimagedec（6.4新增）

> 本插件是 **DeepStream 6.4 版本新增**的插件之一（另一個是 [[DS640-PG-Gst-nvimageenc]]），基於 CUDA 工具包隨附的 **`libnvjpeg`** 函式庫，見 [[DS640-RN]]。

## 功能概述

`Gst-nvimagedec` 在 **dGPU** 以及 **（ARM + dGPU）平台**（如 arm-sbsa）上解碼影像。與 [[DS640-PG-Gst-nvvideo4linux2]] 系列或 `Gst-nvjpegdec` 不同，本插件專門填補 ARM+dGPU 這類特殊平台組合的 JPEG 解碼需求（`Gst-nvjpegdec` 不支援 ARM+dGPU 平台，須改用本插件）。

## 輸入與輸出

- **輸入**：Elementary JPEG（原始 JPEG 位元串流，**本插件無內建位元流解析器**，需搭配開源 `jpegparse` 插件先解析編碼畫面）
- **控制參數**：`gpu-id`（運算所用 GPU）、`needs-pool`（是否啟用輸出緩衝池，可依使用情境切換）
- **輸出**：解碼後的 Gst Buffer，RGB 格式

## 特性

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 支援切換緩衝池開關 | 插件可依使用情境切換是否使用輸出緩衝池 | DS 6.4 |

## 典型管線片段

```
filesrc location=image.jpg ! jpegparse ! nvimagedec gpu-id=0 ! ...
```

## 相關筆記

- [[DS640-PG-Gst-nvimageenc]] — 對應的 JPEG 編碼插件（同為 6.4 新增）
- [[DS640-PG-Gst-nvvideo4linux2]] — 一般 dGPU/Jetson 平台常用的硬體解碼插件（非 ARM+dGPU 情境優先選用）
