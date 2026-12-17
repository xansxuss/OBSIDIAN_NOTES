---
title: DeepStream 7.1 Extensions Manual - NvDsMuxDemuxExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsMuxDemuxExt.html
author: NVIDIA
published:
created: 2026-11-28
description: StreamMux / StreamDemux 元件（舊版與支援音訊的新版）及其 batch、解析度、同步參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvstreammux
---

# DeepStream 7.1 NvDsMuxDemuxExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `89b8398c-5820-4051-835c-a91f2d49766b` |
| 版本 | 1.6.0 |

## 元件

| 元件 | 說明 |
|------|------|
| `NvDsStreamMux` | 舊版 N→1（影像） |
| `NvDsStreamDemux` | 舊版 1→N（影像） |
| `NvDsStreamMuxNew` | 新版 N→1，支援音訊 |
| `NvDsStreamDemuxNew` | 新版 1→N，支援音訊 |

**一張圖只能用舊版或新版其中一種。**

## NvDsStreamMux（舊版）

| 參數 | 預設 | 說明 |
|------|------|------|
| `batch-size` | — | 每批最大 buffer |
| `width` / `height` | 必填 | 輸出尺寸 |
| `batched-push-timeout` | 40000 | µs，-1 無限等待 |
| `live-source` | False | 即時來源 |
| `enable-padding` | False | 保持比例加黑邊 |
| `attach-sys-ts` | True | 用系統時間當 NTP |
| `sync-inputs` | False | 同步輸入 |
| `max-latency` | 0 | live 模式額外延遲（ns） |
| `buffer-pool-size` | 4 | 內部 pool |
| `compute-hw` | 0 | 0 預設、1 GPU、2 VIC |
| `interpolation-method` | 1 | 縮放插值 |
| `nvbuf-memory-type` | 0 | 記憶體 |
| `gpu-id` | 0 | GPU |
| `num-surfaces-per-frame` | 1 | |
| `frame-num-reset-on-eos` | — | 除錯用 |
| `video-in-%u` / `video-out` | — | NV12、RGBA、I420 |

## NvDsStreamMuxNew

`batch-size`（1）、`config-file-path`（mux 設定檔）、`attach-sys-ts`（True）、`sync-inputs`（False）、`max-latency`（0）、`num-surfaces-per-frame`（1）、`frame-num-reset-on-eos`、`in-%u` / `out`（影像 NV12/RGBA、音訊 S16LE/F32LE）

> 新版沒有 width / height：由設定檔控制，輸入解析度不同時不縮放。

## Demux

| 元件 | 參數 |
|------|------|
| NvDsStreamDemux | `video-in`、`video-out-%u` |
| NvDsStreamDemuxNew | `in`、`out-%u` |

## 相關筆記

- [[DS710-PG-Gst-nvstreammux]] / [[DS710-PG-Gst-nvstreammux-New]]
