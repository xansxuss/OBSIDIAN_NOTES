---
title: DeepStream 7.1 Extensions Manual - VideoDecoderExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/VideoDecoderExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF H.264 硬體解碼擴充（V4L2）：VideoDecoderRequest / Response / Context 與 disableDPB 低延遲、輸出格式參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - H264
  - Decoder
  - V4L2
---

# DeepStream 7.1 VideoDecoderExtension

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `edc99001-73bd-435c-af0c-e013dcda3439` |
| 版本 | 1.3.0（通用版頁面） |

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

- [[DS710-EXT-09-VideoEncoderExtension]]
- [[DS710-PG-Gst-nvvideo4linux2]]
