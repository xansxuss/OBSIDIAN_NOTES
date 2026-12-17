---
title: DeepStream 7.1 Extensions Manual - NvDsAnalyticsExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsAnalyticsExt.html
author: NVIDIA
published:
created: 2026-11-28
description: NvDsAnalytics 元件：包裝 nvdsanalytics 插件（ROI、越線、擁擠、方向）的 config-file / enable / unique-id 參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvdsanalytics
---

# DeepStream 7.1 NvDsAnalyticsExt

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版與 7.1 搜尋摘要（unique-id 預設 17）整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `0aee1c83-fad2-4bba-a25a-b253a8289f13` |
| 版本 | 1.4.0（通用版頁面） |

## `nvidia::deepstream::NvDsAnalytics`（INvDsElement）

對偵測物件執行分析演算法。

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `config-file` | FILE（必填） | — | DsAnalytics 設定檔 |
| `enable` | BOOL | True | false = passthrough |
| `unique-id` | UINT64 | 17 | 識別輸出 |
| `video-in` / `video-out` | Handle | — | NV12、RGBA |

設定檔格式見 [[DS710-PG-Gst-nvdsanalytics]]。
