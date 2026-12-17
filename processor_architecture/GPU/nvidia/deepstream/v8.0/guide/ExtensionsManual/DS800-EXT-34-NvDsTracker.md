---
title: "DeepStream 8.0 NvDsTrackerExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsTrackerExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream NvDsTracker 物件追蹤元件與參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Tracker
  - NVIDIA
---

物件追蹤 extension。

## NvDsTracker

DeepStream `NvTracker` bin，內部管線 `queue→nvtracker`。

| 參數 | 說明 | 預設 |
|---|---|---|
| `ll-lib-file` | 低階追蹤函式庫路徑 | — |
| `ll-config-file` | 低階函式庫設定檔路徑 | — |
| `tracker-width` / `tracker-height` | 追蹤器運作的 frame 寬／高（像素） | —／384 |
| `compute-hw` | 縮放硬體：0 預設、1 GPU、2 VIC | 0 |
| `gpu-id` | GPU ID | 0 |
| `enable-batch-process` | 跨多串流批次處理 | True |
| `enable-past-frame` | 把過去 frame 的軌跡加入 user meta | False |
| `display-tracking-id` | 在物件文字中顯示追蹤 ID | True |
| `tracking-id-reset-mode` | 串流重設或 EOS 時的追蹤 ID 重設模式 | 1 |
| `tracking-surface-type` | 0 ALL（預設）、1 SPOT 表面、2 AISLE 表面 | 0 |
| `video-in` / `video-out` | video（I420、NV12、RGBA） | — |
