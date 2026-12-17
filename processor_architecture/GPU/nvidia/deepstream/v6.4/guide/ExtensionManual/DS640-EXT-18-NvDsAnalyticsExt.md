---
title: DeepStream 6.4 Extensions Manual - NvDsAnalyticsExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsAnalyticsExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: NvDsAnalytics元件：包裝nvdsanalytics插件(ROI、越線、擁擠、方向)的config-file/enable/unique-id參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - nvdsanalytics
---

# DeepStream 6.4 NvDsAnalyticsExt

## `nvidia::deepstream::NvDsAnalytics`（INvDsElement）

對偵測物件執行分析演算法。

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `config-file` | FILE（必填） | — | DsAnalytics 設定檔 |
| `enable` | BOOL | True | false = passthrough |
| `unique-id` | UINT64 | 17 | 識別輸出 |
| `video-in` / `video-out` | Handle | — | NV12、RGBA |

設定檔格式見 [[DS640-PG-Gst-nvdsanalytics]]。
