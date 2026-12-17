---
title: DeepStream 6.4 插件指南 - Gst-nvstreammux（舊版/預設）
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvstreammux.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvstreammux(舊版/6.4預設版本)將多路輸入批次化成單一resolution的batch buffer，核心屬性batch-size/live-source等。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvstreammux
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvstreammux（舊版/預設）

> 6.4 版**預設仍使用舊版 nvstreammux**；新版需透過環境變數 `USE_NEW_NVSTREAMMUX=yes` 啟用，見 [[DS640-PG-Gst-nvstreammux-New]]，詳情見 [[DS640-RN]]。

## 功能概述

`Gst-nvstreammux`（muxer）負責將來自**多個輸入來源**的畫面組成一個批次（batch），供下游推論等插件統一處理。要將某個來源連接到 muxer，需先透過 `gst_element_get_request_pad()` 向 muxer 請求一個新的 pad（對應 pad template `sink_%u`）。muxer 支援**執行期動態新增/移除來源**：收到新來源的第一個 buffer 時會送出 `GST_NVEVENT_PAD_ADDED` 事件；移除時送出 `GST_NVEVENT_PAD_DELETED`，下游元件可依此重新設定自身。

**舊版 nvstreammux 會將整批次統一縮放成單一解析度**（所有畫面必須有相同的輸出解析度，由 `width`/`height` 屬性指定），這點與新版（支援批次內不同解析度混合）是最大差異。

## 輸入與輸出

- **輸入**：任意數量來源的 NV12/RGBA buffer
- **輸出**：批次化後的 buffer（單一解析度）+ `GstNvBatchMeta`（含批次中每張畫面的資訊）

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `batch-size` | 一個批次中的最大畫面數 |
| `batched-push-timeout` | 批次形成逾時時間（微秒）；從批次收到第一個 buffer 開始計時，逾時即使批次未滿也會推送下游 |
| `width` / `height` | 批次輸出的統一解析度 |
| `enable-padding` | 縮放時是否保留長寬比並補邊（letterbox） |
| `gpu-id` | 執行縮放/轉換所用 GPU（dGPU限定） |
| `live-source` | 告知 muxer 來源是即時串流（如 RTSP/USB camera），影響批次逾時等時間相關邏輯 |
| `nvbuf-memory-type` | 配置的記憶體型態 |
| `attach-sys-ts` | 是否附加系統時間戳（可切換配合 NTP Timestamp 功能） |

## 特性演進

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 可設定批次大小 | | DS 2.0 |
| 可設定批次逾時 | | DS 2.0 |
| 支援執行期動態新增/刪除來源 | 並發送自訂事件通知下游 | DS 3.0 |
| 輸出支援 RGBA 資料 | | DS 3.0 |

## 相關筆記

- [[DS640-PG-Gst-nvstreammux-New]] — 新版 nvstreammux（支援批次內不同解析度、以設定檔管理眾多調校參數）
- [[DS640-PG-01-MetaData]] — `NvDsBatchMeta` 正是在本插件中建立
- [[DS640-PG-Gst-nvinfer]] — 下游接續的推論插件，直接消費本插件產出的批次
