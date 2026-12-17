---
title: DeepStream 6.4 插件指南 - Gst-nvjpegenc
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvjpegenc.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvjpegenc跨dGPU/Jetson平台JPEG編碼插件(首選,DS6.3起支援)，quality屬性，不適用ARM+dGPU。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvjpegenc
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvjpegenc

## 功能概述

`Gst-nvjpegenc` 在 **dGPU 與 Jetson 平台**都能運作，是**官方建議的 JPEG 編碼首選插件**（自 DS 6.3 起支援）。dGPU 上基於 `libnvjpeg`，Jetson 上使用平台專屬硬體加速器。

> 平台選用原則：ARM+dGPU（如 arm-sbsa）平台**不適用**本插件，須改用 [[DS640-PG-Gst-nvimageenc]]。

## 輸入與輸出

- **輸入**：
  - dGPU：I420、RGB
  - Jetson：I420、NV12（硬體路徑）；另可接受 SW RAW buffer（I420/YV12/GRAY8）
- **輸出**：JPEG 編碼位元串流

## 主要 Gst 屬性

| 屬性 | 平台 | 說明 |
|---|---|---|
| `quality` | dGPU+Jetson | 編碼品質值，`0`~`100` |
| `Enableperf` | Jetson限定 | 啟用編碼耗時量測 |
| `idct-method` | Jetson限定 | IDCT演算法選擇 |
| `OutputGray` | dGPU限定 | 輸出灰階 JPEG |

## 特性

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 支援 JPEG 編碼 | | DS 6.3 |

## 相關筆記

- [[DS640-PG-Gst-nvimageenc]] — ARM+dGPU 平台專用的替代方案
- [[DS640-PG-Gst-nvjpegdec]] — 對應的 JPEG 解碼插件
