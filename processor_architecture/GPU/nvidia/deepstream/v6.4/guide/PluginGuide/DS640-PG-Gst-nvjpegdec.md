---
title: DeepStream 6.4 插件指南 - Gst-nvjpegdec
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvjpegdec.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvjpegdec跨dGPU/Jetson平台JPEG解碼插件(首選)，內建位元流解析器，idct-method等屬性。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvjpegdec
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvjpegdec

## 功能概述

`Gst-nvjpegdec` 在 **dGPU 與 Jetson 平台**都能運作，是**官方建議的 JPEG 解碼首選插件**。dGPU 平台基於 CUDA 工具包的 `libnvjpeg` 函式庫；Jetson 平台則使用平台專屬硬體加速器。插件**內建軟體位元流解析器**，因此**不需要**像 [[DS640-PG-Gst-nvimagedec]] 那樣另外搭配開源 `jpegparse` 插件解析編碼畫面。

> 平台選用原則：ARM+dGPU（如 arm-sbsa）平台**不適用**本插件，須改用 `Gst-nvimagedec`；一般 dGPU 或 Jetson 平台則優先使用本插件。

## 輸入與輸出

- **輸入**：JPEG 編碼位元串流
- **輸出**：
  - dGPU：RGB（NVMM）
  - Jetson：I420（RAW 與 NVMM）、或 GRAY8/NV12/YUY2/Y42B/Y444/RGBA（NVMM）

## 主要 Gst 屬性

| 屬性 | 平台 | 說明 |
|---|---|---|
| `gpu-id` | dGPU+Jetson | GPU裝置ID |
| `Enableperf` | dGPU+Jetson | 啟用解碼耗時量測 |
| `idct-method` | dGPU+Jetson | IDCT演算法：`0`=islow（慢但精確）、`1`=ifast（預設，較快較不精確）、`2`=float（浮點，精確且在快速硬體上也快） |
| `mjpegdecode` | Jetson | 啟用 MJPEG 解碼路徑，預設啟用 |
| `needs-buffer-pool` | Jetson | 是否需要緩衝池 |
| `nv12output` | Jetson | 針對 I420 輸入啟用 NV12 輸出 |
| `out-mem-type` | Jetson | 輸出記憶體類型 |

## 特性

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 支援 JPEG 解碼 | | DS 4.0 |
| 支援 MJPEG 解碼 | | DS 4.0 |

## 相關筆記

- [[DS640-PG-Gst-nvimagedec]] — ARM+dGPU 平台專用的替代方案
- [[DS640-PG-Gst-nvjpegenc]] — 對應的 JPEG 編碼插件
