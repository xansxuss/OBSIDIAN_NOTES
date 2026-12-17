---
title: DeepStream 7.1 Extensions Manual - NvDsTrackerExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsTrackerExt.html
author: NVIDIA
published:
created: 2026-11-28
description: NvDsTracker 元件：包裝 nvtracker（queue → nvtracker）的低階函式庫、解析度、批次與 ID 重置參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvtracker
---

# DeepStream 7.1 NvDsTrackerExt

> ⚠️ 7.1 本頁拒絕自動擷取，依 7.1 搜尋摘要與舊版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `f5aaeb53-e9b8-4317-87d1-9549d67c1638` |
| 版本 | 1.6.0 |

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
| `enable-batch-process` | BOOL | True | 跨串流批次處理 |
| `enable-past-frame` | BOOL | False | past frame 資料加入 user meta |
| `tracking-id-reset-mode` | UINT64 | 1 | 串流重置 / EOS 時 ID 重置模式 |
| `video-in` / `video-out` | Handle | — | I420、NV12、RGBA |

> 7.1 插件另有 `input-tensor-meta`、`tensor-meta-gie-id`、`sub-batches` 等屬性，元件是否全部提供請以 Composer 為準。

## 相關筆記

- [[DS710-PG-Gst-nvtracker]]
- [[DS710-Accuracy]]
