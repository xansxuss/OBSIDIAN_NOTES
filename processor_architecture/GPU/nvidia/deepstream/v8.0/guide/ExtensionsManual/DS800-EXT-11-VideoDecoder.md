---
title: "DeepStream 8.0 VideoDecoderExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/VideoDecoderExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF H.264 視訊解碼 extension：VideoDecoderRequest/Response/Context 元件與參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - H264
  - NVIDIA
---

H.264 視訊解碼的 GXF 元件，以 V4L2 API 使用平台的硬體解碼引擎。x86+dGPU 相依 DeepStream，執行前須安裝 DeepStream SDK 8.0。

由三個元件組成：`VideoDecoderRequest`、`VideoDecoderResponse`、`VideoDecoderContext`。

## VideoDecoderRequest（Codelet）

把輸入壓縮資料排入佇列以開始解碼。

| 參數 | 說明 | 預設 |
|---|---|---|
| `input_frame` | 接收壓縮資料的 Receiver | — |
| `inbuf_storage_type` | 0 主機、1 裝置 | 1 |
| `videodecoder_context` | context handle | — |
| `scheduling_term` | 非同步 scheduling term，供 Response codelet 使用 | — |
| `codec` | 0：H.264（僅支援此項） | 0 |
| `disableDPB` | 啟用低延遲解碼，僅適用 IPPP 結構 | 0 |
| `output_format` | `nv12` 或 `yuv420planar` | — |

## VideoDecoderResponse（Codelet）

完成解碼，發布解碼後的 YUV 緩衝。

| 參數 | 說明 | 預設 |
|---|---|---|
| `output_transmitter` | 發布 YUV 資料（video buffer）的 Transmitter | — |
| `pool` | 輸出資料的記憶體配置器 | — |
| `outbuf_storage_type` | 0 主機、1 裝置 | 1 |
| `videodecoder_context` | context handle | — |

## VideoDecoderContext

實作解碼器 context，無參數。

相關：[[DS800-EXT-10-VideoEncoder]]（編碼端）、[[DS800-EXT-09-Multimedia]]（VideoBuffer 輸出格式）。
