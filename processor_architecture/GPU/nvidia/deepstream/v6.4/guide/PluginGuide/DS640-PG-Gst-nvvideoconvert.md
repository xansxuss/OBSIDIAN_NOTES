---
title: DeepStream 6.4 插件指南 - Gst-nvvideoconvert
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvvideoconvert.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvvideoconvert色彩格式轉換/縮放/裁切插件，NVMM與RAW互轉，compute-hw(GPU/VIC)、插值方法、crop屬性。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvvideoconvert
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvvideoconvert

## 功能概述

`Gst-nvvideoconvert` 負責**色彩格式轉換與縮放**。它接受 NVMM（NVIDIA 專屬 GPU/VIC 記憶體）或一般 RAW 記憶體（以 `calloc()`/`malloc()` 配置）作為輸入，輸出端同樣可為 NVMM 或 RAW，因此支援 NVMM↔NVMM、RAW↔NVMM、NVMM↔RAW、RAW↔RAW 四種轉換組合。同時支援輸入/輸出畫面的裁切（crop）。

## 輸入與輸出

- **輸入**：批次化 Gst Buffer + `NvDsBatchMeta`；支援格式含 NV12、I420、P010_10LE、BGRx、RGBA 等（NVMM/RAW）
- **輸出**：轉換後的 Gst Buffer + `NvDsBatchMeta`；輸出格式集合與輸入相同

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `nvbuf-memory-type` | 配置的記憶體類型：`nvbuf-mem-default`（預設）、`nvbuf-mem-cuda-pinned`（Pinned/Host）、`nvbuf-mem-cuda-device`（Device）、`nvbuf-mem-cuda-unified`（Unified，dGPU）、`nvbuf-mem-surface-array`（Jetson） |
| `src-crop` | 輸入畫面裁切區域，格式 `left:top:width:height`，超出邊界會被裁到影像邊界內，套用於批次中所有輸入畫面 |
| `dest-crop` | 輸出畫面中裁切結果放置的位置，格式同上 |
| `interpolation-method` | 插值演算法：`0`=Nearest、`1`=Bilinear、`2`=Algo-1（GPU用Cubic，VIC用5-Tap）、`3`=Algo-2（GPU用Super，VIC用10-Tap）、`4`=Algo-3（GPU用Lanczos，VIC用Smart） |
| `compute-hw` | 運算硬體：`0`=預設（dGPU用GPU、Jetson用VIC）、`1`=GPU、`2`=VIC |
| `flip-method` | 畫面翻轉方式（水平/垂直/旋轉等，依版本支援的列舉值） |
| `gpu-id` | 執行運算所用 GPU（dGPU限定） |

> 註：部分特殊格式（如 GRAY16_LE、BGR10A2_LE、RGB10A2_LE、BGRA64_LE、UYVP、YUV444系列等）在 Jetson 平台**必須**搭配 `compute-hw=GPU`、`copy-hw=GPU`、`nvbuf-memory-type=nvbuf-mem-cuda-device` 才能運作，因為 Jetson 預設的 VIC 轉換引擎不支援這些格式。

## 常見用途

在管線中常用於：解碼後色彩格式轉換成推論引擎需要的格式（如 NV12→RGBA）、ROI 裁切、以及在推論/疊圖插件之間做必要的格式橋接。

## 相關筆記

- [[DS640-PG-Gst-nvdewarper]] — 另一個常與本插件搭配使用的影像轉換插件（魚眼/360°鏡頭校正）
- [[DS640-PG-Gst-nvinfer]] — 常接在本插件之後取得其所需的輸入格式
- [[rk3588-rga-warpaffine]] — 使用者在 RK3588 上實作的類似 warpAffine/letterbox 功能，可與本插件的裁切/縮放概念對照
