---
title: DeepStream 7.1 Extensions Manual - NvDsDewarperExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsDewarperExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 360 度應用元件：NvDsDewarper、Aisle / BBox Filter、停車格 NvDsSpot 與 NvDsSpotChangeSignal。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvdewarper
  - 360d
---

# DeepStream 7.1 NvDsDewarperExt

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `1c7c145e-a631-4748-953a-bf3e7f92305d` |
| 版本 | 1.4.0（通用版頁面） |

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

- [[DS710-PG-Gst-nvdewarper]]
