---
title: "DeepStream 8.0 NvDsAnalyticsExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsAnalyticsExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 中繼資料分析 extension：NvDsAnalytics 元件（對應 nvdsanalytics 外掛）
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Analytics
  - NVIDIA
---

用於中繼資料分析的 DeepStream extension。

## NvDsAnalytics（基底 `INvDsElement`）

對物件執行分析演算法，對應 nvdsanalytics 外掛。

| 參數 | 說明 | 預設 |
|---|---|---|
| `config-file` | DsAnalytics 設定檔（必填） | — |
| `enable` | 啟用外掛；否則為 passthrough 模式 | True |
| `unique-id` | 元素的唯一 ID，可用來識別其輸出 | 17 |
| `video-in` | `NvDsStaticInput`，格式 video（NV12、RGBA） | — |
| `video-out` | `NvDsStaticOutput`，格式 video（NV12、RGBA） | — |

相關：[[DS800-EXT-20-NvDsBase]]。
