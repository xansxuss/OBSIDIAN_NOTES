---
title: "DeepStream 8.0 NvDsDewarperExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsDewarperExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 360 度應用元件：NvDsDewarper、NvDsAisleFilter、NvDsBBoxFilter 與車位偵測 NvDsSpot
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Dewarper
  - NVIDIA
---

用於 360 度應用的元件。

## 元件

| 元件 | 說明 | 主要參數 |
|---|---|---|
| `NvDsAisleFilter` | GStreamer `nvaisle` 過濾元素 | `aisle-calibration-file`（走道相機校正檔）、`comp-id`（此元素產生的 `NvDsEventMsgMeta` 之 componentId）、`in`、`out`（皆 ANY） |
| `NvDsBBoxFilter` | 針對 360 度情境，依給定表面過濾類別物件 | `aisle-calibration-file`（垂直圓柱投影表面的校正檔）、`in`、`out` |
| `NvDsDewarper` | DeepStream `NvDewarper` bin，內部管線 `queue→nvvidconv→queue→nvdewarper` | 見下表 |
| `NvDsSpotChangeSignal` | 連接元件（`INvDsSignal`），通知停車位佔用狀態變化；須連到發出訊號的 `NvDsSpot` 與接收端元件 | — |
| `NvDsSpot` | 判斷 360 度情境下停車位為佔用或空位 | `calibration-file`（push broom 投影表面相機校正檔）、`comp-id`（預設 0）、`max-spot-views-per-frame`（預設 4）、`spot-change-signal`、`wait-threshold`（送出車位狀態改變事件前等待的秒數，預設 10）、`in`、`out` |

### NvDsDewarper 參數

| 參數 | 說明 | 預設 |
|---|---|---|
| `config-file` | Dewarper 設定檔（必填） | — |
| `gpu-id` | GPU ID | 0 |
| `interpolation-method` | 0 Nearest、1 Bilinear、2–5 Algo-1~4、6 Default | 6 |
| `num-batch-buffers` | 每個輸出緩衝的表面數 | 4 |
| `num-output-buffers` | 輸出緩衝數 | 4 |
| `nvbuf-memory-type` | 0 default、1 cuda-pinned、2 cuda-device、3 cuda-unified | 0 |
| `source-id` | 來源／相機 ID（必填） | — |
| `video-in` | 支援 I420、NV12、P010_10LE、BGRx、RGBA、GRAY8、GBR、RGB、BGR、UYVP | — |
| `video-out` | 僅 RGBA | — |

相關：[[DS800-EXT-22-NvDsConverter]]。
