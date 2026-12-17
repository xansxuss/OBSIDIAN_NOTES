---
title: DeepStream 6.4 Extensions Manual - NvDsDewarperExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsDewarperExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 360度應用元件：NvDsDewarper、Aisle/BBox Filter、停車格NvDsSpot與NvDsSpotChangeSignal。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - nvdewarper
  - 360d
---

# DeepStream 6.4 NvDsDewarperExt

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsDewarper` | INvDsElement | queue → nvvidconv → queue → nvdewarper |
| `NvDsAisleFilter` | INvDsElement | nvaisle 走道過濾 |
| `NvDsBBoxFilter` | INvDsElement | 360d：依投影面過濾類別物件 |
| `NvDsSpot` | INvDsElement | 判斷停車格占用 / 空位 |
| `NvDsSpotChangeSignal` | INvDsSignal | 停車格狀態改變通知（連接 NvDsSpot） |

## 參數

### NvDsDewarper

| 參數 | 預設 | 說明 |
|------|------|------|
| `config-file` | — | dewarper 設定檔 |
| `gpu-id` | 0 | GPU |
| `interpolation-method` | 6 | 0~6 |
| `num-batch-buffers` | 4 | 每個輸出 buffer 的 surface 數 |
| `num-output-buffers` | 4 | 輸出 buffer 數 |
| `nvbuf-memory-type` | 0 | 記憶體類型 |
| `source-id` | — | 攝影機 ID |
| `video-in` / `video-out` | — | 輸出**只支援 RGBA** |

### 其他

| 元件 | 參數 |
|------|------|
| NvDsAisleFilter | `aisle-calibration-file`、`comp-id`、`in`、`out` |
| NvDsBBoxFilter | `aisle-calibration-file`（垂直圓柱投影）、`in`、`out` |
| NvDsSpot | `calibration-file`（push broom 投影）、`comp-id`（0）、`max-spot-views-per-frame`（4）、`wait-threshold`（10 秒）、`spot-change-signal`、`in`、`out` |

## 相關筆記

- [[DS640-PG-Gst-nvdewarper]]
