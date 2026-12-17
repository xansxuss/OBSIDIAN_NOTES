---
title: "DeepStream 8.0 NvDsMuxDemuxExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsMuxDemuxExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 多串流 mux／demux 元件：舊版 NvDsStreamMux/Demux 與支援音訊的新版 NvDsStreamMux/DemuxNew
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - StreamMux
  - NVIDIA
---

多串流 mux／demux 元件。圖中只能同時包含舊版（legacy）或新版（New）其中一種實作。

## 元件總覽

| 元件 | 說明 |
|---|---|
| `NvDsStreamMux` | N 對 1 多工（舊版） |
| `NvDsStreamDemux` | 1 對 N 解多工（舊版） |
| `NvDsStreamMuxNew` | N 對 1 多工（新版，支援音訊） |
| `NvDsStreamDemuxNew` | 1 對 N 解多工（新版，支援音訊） |

## NvDsStreamMux（舊版）

| 參數 | 說明 | 預設 |
|---|---|---|
| `width` / `height` | 輸出批次 buffer 中每個 frame 的寬／高，**必須設定** | — |
| `batch-size` | 一個 batch 的最大 buffer 數 | — |
| `batched-push-timeout` | 第一個 buffer 可用後，最多等待多少 µs 就推出 batch（-1 無限等待） | 40000 |
| `buffer-pool-size` | muxer 內部池的最大 buffer 數 | 4 |
| `compute-hw` | 縮放硬體：0 預設、1 GPU、2 VIC | 0 |
| `enable-padding` | 縮放時以黑邊補齊以維持長寬比 | False |
| `gpu-id` | GPU ID | 0 |
| `interpolation-method` | 0 Nearest、1 Bilinear、2–5 Algo-1~4、6 Default | 1 |
| `live-source` | 告知 muxer 來源為即時串流 | False |
| `max-latency` | 即時模式額外延遲（ns） | 0 |
| `num-surfaces-per-frame` | 每個 frame 最多的表面數 | 1 |
| `nvbuf-memory-type` | 輸出緩衝記憶體：0 default、1 cuda-pinned、2 cuda-device、3 cuda-unified | 0 |
| `sync-inputs` | 強制同步輸入 frame | False |
| `attach-sys-ts` | True：附加系統時間戳為 `ntp` 時間戳；False：若有則使用 `rtspsrc` 的 `ntp` 時間戳 | True |
| `frame-num-reset-on-eos` | 收到 EOS 的來源 frame 編號歸零（僅供除錯） | — |
| `video-in-%u` / `video-out` | on-request 輸入／靜態輸出，video（NV12、RGBA、I420） | — |

## NvDsStreamDemux（舊版）

| 參數 | 說明 |
|---|---|
| `video-in` | 靜態輸入，video（NV12、RGBA、I420） |
| `video-out-%u` | on-request 輸出，同格式 |

## NvDsStreamMuxNew

| 參數 | 說明 | 預設 |
|---|---|---|
| `batch-size` | 一個 batch 的最大 buffer 數 | 1 |
| `config-file-path` | 設定檔 | — |
| `attach-sys-ts`、`frame-num-reset-on-eos`、`max-latency`、`sync-inputs` | 同舊版 | True、—、0、False |
| `num-surfaces-per-frame` | frame 中的表面數 | 1 |
| `in-%u` / `out` | on-request 輸入／靜態輸出，video（NV12、RGBA）；audio（S16LE、F32LE） | — |

## NvDsStreamDemuxNew

參數：`in`（靜態輸入）、`out-%u`（on-request 輸出），格式同 `NvDsStreamMuxNew`。
