---
title: DeepStream 6.4 Extensions Manual - NvDsTrackerExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsTrackerExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: NvDsTracker元件：包裝nvtracker(queue→nvtracker)的低階函式庫、解析度、批次與ID重置參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - nvtracker
---

# DeepStream 6.4 NvDsTrackerExt

## `nvidia::deepstream::NvDsTracker`（INvDsElement）

內部管線 `queue → nvtracker`。

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `ll-lib-file` | FILE（必填） | — | 低階 tracker 函式庫（例 `libnvds_nvmultiobjecttracker.so`） |
| `ll-config-file` | FILE | — | 低階設定檔（NvDCF / IOU / NvSORT / NvDeepSORT YAML） |
| `tracker-width` / `tracker-height` | UINT64 | — | 追蹤解析度 |
| `compute-hw` | INT64 | 0 | 0 Default、1 GPU、2 VIC |
| `gpu-id` | UINT64 | 0 | |
| `display-tracking-id` | BOOL | True | 物件文字顯示 ID |
| `tracking-id-reset-mode` | UINT64 | 1 | 串流重置 / EOS 時 ID 重置模式 |
| `video-in` / `video-out` | Handle | — | I420、NV12、RGBA |

> 注意：`enable-batch-process`、`enable-past-frame` 兩參數自 DS 6.3 起已移除（見 [[DS640-Migration-Guide]]），6.4 不再提供。

## 相關筆記

- [[DS640-PG-Gst-nvtracker]]
