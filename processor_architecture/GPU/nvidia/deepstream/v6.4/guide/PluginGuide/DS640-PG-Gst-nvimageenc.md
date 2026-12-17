---
title: DeepStream 6.4 插件指南 - Gst-nvimageenc（6.4新增）
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvimageenc.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvimageenc(DS6.4新插件)基於CUDA libnvjpeg的JPEG編碼插件，dGPU平台，RGB轉JPEG。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvimageenc
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvimageenc（6.4新增）

> 本插件是 **DeepStream 6.4 版本新增**的插件之一（與 [[DS640-PG-Gst-nvimagedec]] 同時推出），基於 CUDA 工具包隨附的 **`libnvjpeg`** 函式庫，見 [[DS640-RN]]。

## 功能概述

`Gst-nvimageenc` 在 **dGPU 平台**上**編碼影像**：接受 RGB 格式輸入，產生 JPEG 編碼位元串流輸出。與 [[DS640-PG-Gst-nvimagedec]] 互為一組，共同補齊 6.4 版本基於 `libnvjpeg` 的靜態影像編解碼能力。

## 輸入與輸出

- **輸入**：Gst Buffer，RGB 格式
- **控制參數**：`gpu-id`（運算所用 GPU 裝置 ID）
- **輸出**：Gst Buffer，JPEG 編碼格式

## 特性

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 支援 JPEG 編碼 | | DS 6.4 |

## 相關筆記

- [[DS640-PG-Gst-nvimagedec]] — 對應的 JPEG 解碼插件（同為 6.4 新增）
- [[DS640-PG-Gst-nvvideo4linux2]] — 一般影片編碼（H.264/H.265）插件，本插件專注於靜態 JPEG 影像編碼
