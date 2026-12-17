---
title: DeepStream 6.4 插件指南 - Gst-nvvideo4linux2
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvvideo4linux2.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvvideo4linux2硬體解碼器(nvv4l2decoder)與編碼器(nvv4l2h264enc/nvv4l2h265enc)插件，NVDEC/NVENC硬體介面。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvvideo4linux2
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvvideo4linux2

## 功能概述

`Gst-nvvideo4linux2` 是 DeepStream 擴充開源 V4L2 codec 插件（`Gst-v4l2`）而來，透過 Jetson/dGPU 平台上的 `libv4l2` 介面，**存取硬體加速的編解碼引擎**（Jetson 與 dGPU 皆可用）。此插件同時涵蓋**解碼器**與**編碼器**兩種角色，對應管線中常見的 `nvv4l2decoder`、`nvv4l2h264enc`、`nvv4l2h265enc` 等元件。

## 解碼器（Decoder）

- **原理**：接受已編碼的位元串流（H.264/H.265/AV1/JPEG/MJPEG 等），透過 **NVDEC 硬體引擎**解碼
- **輸出格式**：依編碼串流內容而定，H.264 解碼輸出 8bit 半平面（semi-planar, NV12）4:2:0；H.265 解碼可輸出 8/10/12bit NV12 4:2:0 或 8/10/12bit 平面（planar）YUV444 4:4:4
- **JPEG/MJPEG 解碼**：須先搭配開源 `jpegparse` 插件解析編碼的 JPEG 影像，再交給解碼器
- **主要屬性**：`gpu-id`（dGPU限定）、`num-extra-surfaces`（在驅動要求的最小解碼 surface 數之外額外配置的 surface 數）、`cudadec-memtype`（CUDA 解碼緩衝記憶體類型：Device/Pinned/Unified）、`skip-frames`（跳幀策略：不跳/只解key frame/跳非參考幀）、`drop-frame-interval`、`low-latency-mode`（適用於只有I/P幀、無B幀的低延遲串流）、`capture-io-mode`

## 編碼器（Encoder）

- **原理**：接受 RAW 輸入資料（I420/NV12 或 YUV444 格式），透過硬體加速編碼引擎編碼為 H.264 或 H.265 位元串流
- **主要屬性**：`gpu-id`（dGPU限定）、`bitrate`（編碼位元率，bits/秒）、`control-rate`、`iframeinterval`、`profile`（H.264：Baseline/Main/High；H.265：Main/Main10）、`preset-id`（CUVID 編碼 Preset）、`force-idr`（強制插入IDR幀）、`maxbitrate`

> 註：8/10bit YUV444 格式僅在 x86/dGPU 平台支援；12bit NV12 格式因 GStreamer v1.16 無對應 caps，實際以 `I420_12LE` caps 表示但資料仍按半平面12位元處理，下游元件需知悉此權宜作法。

## 與使用者既有知識的對照

此插件在 x86/dGPU 平台上的角色，對應使用者在 Jetson 平台上使用的 [[jetson-video-decode]]（`NvVideoDecoder`/`NvVideoEncoder`，V4L2 M2M 介面）——概念相同（硬體編解碼引擎透過 V4L2 介面存取），但 DeepStream 版本是以 GStreamer 插件形式封裝，Jetson Multimedia API 版本則是直接呼叫 V4L2 ioctl。

## 相關筆記

- [[DS640-PG-Gst-nvdspreprocess]]、[[DS640-PG-Gst-nvvideoconvert]] — 解碼後常見的後續處理插件
- [[hw-decode-pipeline]] — 使用者跨平台硬體解碼 pipeline 專案，本插件是 x86/dGPU 路徑的核心元件
