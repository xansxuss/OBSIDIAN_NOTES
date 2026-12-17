---
title: DeepStream 6.4 插件指南 - Gst-nvof
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvof.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvof硬體光流插件，NvDsOpticalFlowMeta/NvOFFlowVector結構、preset-level/grid-size屬性。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvof
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvof

## 功能概述

NVIDIA GPU 自 dGPU Turing 世代與 Jetson Xavier 世代起內建**硬體光流加速器**。`Gst-nvof` 插件收集**一對 NV12 影像**（前後兩幀），交給低階光流函式庫運算，回傳兩幀之間的**流向量（flow vector）地圖**。光流資訊可用於物件偵測與追蹤、影片幀率提升轉換、深度估測、影像拼接等應用。

## 輸出結構

流向量地圖封裝在 **`NvDsOpticalFlowMeta`** 結構中，以 `meta_type = NVDS_OPTICAL_FLOW_META` 的 user meta 形式，掛載在 `NvDsFrameMeta` 的 `frame_user_meta_list` 成員（即透過通用的 user/custom metadata 機制附加，而非獨立的頂層欄位）。

**流向量格式**：`NvOFFlowVector` 結構，`flowx`/`flowy` 各以 **S10.5 定點數**（16位元：1位元符號、10位元整數、5位元小數）表示。硬體僅支援 1/4 像素解析度（實際只用5位元小數中的前2位元）。轉換為浮點數的公式：

```
float32_t flow_vector.x = output.flowx / 32.0f;
float32_t flow_vector.y = output.flowy / 32.0f;
```

## 輸入與控制參數

- **輸入**：GStreamer buffer（NV12 格式畫面）
- **屬性**：
  - `gpu-id`：運算所用 GPU（dGPU限定）
  - `dump-of-meta`：啟用將光流輸出傾印成 `.bin` 檔（除錯用）
  - `preset-level`：預設等級，`0`（NV_OF_PERF_LEVEL_FAST）=高效能低品質；較高等級（如 NV_OF_PERF_LEVEL_SLOW）犧牲效能換取品質（僅 dGPU 平台有效）
  - `grid-size`：流向量區塊大小；硬體每 4×4 像素區塊產生一個向量，目前僅支援 4×4 網格

## 相關筆記

- [[DS640-PG-Gst-nvofvisual]] — 消費本插件輸出的 `NvDsOpticalFlowMeta`，將光流資料視覺化
