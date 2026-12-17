---
title: DeepStream 6.4 Extensions Manual - VideoDecoderExtension
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/VideoDecoderExtension.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF H.264硬體解碼擴充(V4L2)：VideoDecoderRequest/Response/Context與disableDPB低延遲、輸出格式參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - H264
  - Decoder
  - V4L2
---

# DeepStream 6.4 VideoDecoderExtension

## 元件

| 元件 | 基底 | 角色 |
|------|------|------|
| `VideoDecoderRequest` | Codelet | 把壓縮資料排入解碼佇列 |
| `VideoDecoderResponse` | Codelet | 發佈解碼後 YUV |
| `VideoDecoderContext` | Component | 共用 context（無參數） |

## VideoDecoderRequest 參數

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `input_frame` | Handle\<Receiver\> | — | 壓縮輸入 |
| `inbuf_storage_type` | UINT32 | 1 | 0 host、1 device |
| `videodecoder_context` | Handle | — | context |
| `scheduling_term` | Handle\<AsynchronousSchedulingTerm\> | — | 通知 Response |
| `codec` | UINT32 | 0 | 只支援 H.264 |
| `disableDPB` | UINT32 | 0 | 低延遲解碼，**只適用 IPPP** |
| `output_format` | STRING | — | `nv12`（Y + UV 交錯）、`yuv420planar`（Y、U、V） |

## VideoDecoderResponse 參數

| 參數 | 說明 |
|------|------|
| `output_transmitter` | 發佈 YUV buffer |
| `pool` | 輸出記憶體池 |
| `outbuf_storage_type` | 0 host、1 device（預設 1） |
| `videodecoder_context` | context |

## 相關筆記

- [[DS640-EXT-09-VideoEncoderExtension]]
- [[DS640-PG-Gst-nvvideo4linux2]]
