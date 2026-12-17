---
title: DeepStream 6.4 插件指南 - Gst-nvsegvisual
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvsegvisual.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvsegvisual語意/實例分割結果視覺化插件，依類別分配顏色，不疊加於原始畫面。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvsegvisual
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvsegvisual

## 功能概述

`Gst-nvsegvisual` 負責**視覺化分割（segmentation）結果**。分割與一般影像辨識的差異在於：分類是發生在**像素層級**而非整張影像層級——每個像素都被分到某個類別。插件消費 `Gst-nvinfer` 分割網路輸出的 `NvDsInferSegmentationMeta`（內含類別數量、像素類別對照圖 pixel class map、輸出寬高等），**為不同類別分配不同顏色**來呈現分割遮罩。例如某工業瑕疵偵測模型的輸出可能只有單一類別代表瑕疵區域；語意分割模型（如道路場景）則可能輸出車輛、行人、腳踏車、背景等多個類別各自配色。

> 注意：此插件**只顯示分割輸出本身**（純色塊影像），**不會**將分割結果疊加在原始 NV12 畫面上——如需疊加顯示，需自行在應用程式層或透過其他方式合成。

## 輸入與輸出

- **輸入**：GStreamer buffer（NV12/RGBA）+ `NvDsInferSegmentationMeta`（由 [[DS640-PG-Gst-nvinfer]] 的分割網路輸出產生）
- **輸出**：依類別配色後的彩色分割結果影像

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `gpu-id` | 運算所用 GPU 裝置 ID |
| `width` / `height` | 分割輸出的寬高（通常與輸入解析度相同，實際依模型輸出大小而定） |

## 特性演進

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 可設定 GPU 選擇 | 設定用於分割視覺化運算的 GPU ID（dGPU限定） | DS 4.0 |

## 相關筆記

- [[DS640-PG-Gst-nvinfer]] — 上游產生 `NvDsInferSegmentationMeta` 的推論插件
