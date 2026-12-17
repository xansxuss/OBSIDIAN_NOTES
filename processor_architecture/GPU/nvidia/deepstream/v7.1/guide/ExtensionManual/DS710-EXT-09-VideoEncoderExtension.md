---
title: DeepStream 7.1 Extensions Manual - VideoEncoderExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/VideoEncoderExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF H.264 硬體編碼擴充（V4L2）：VideoEncoderRequest / Response / Context 三元件與編碼參數（profile、bitrate、preset、rate control）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - H264
  - Encoder
  - V4L2
---

# DeepStream 7.1 VideoEncoderExtension

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `ea5c44e4-15db-4448-a3a6-f32004303338` |
| 版本 | 1.2.0（通用版頁面；8.0 為 1.4.1） |
| 實作 | V4L2 API 驅動硬體編碼器，輸出 H.264 elementary stream |

## 元件

| 元件 | 基底 | 角色 |
|------|------|------|
| `VideoEncoderRequest` | Codelet | 把輸入 buffer 排入編碼佇列 |
| `VideoEncoderResponse` | Codelet | 取出編碼結果並發佈 |
| `VideoEncoderContext` | Component | 共用的編碼器 context（無參數） |

## VideoEncoderRequest 參數

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `input_frame` | Handle\<Receiver\> | — | 輸入影像 |
| `inbuf_storage_type` | UINT32 | 1 | 0 host、1 device |
| `scheduling_term` | Handle\<AsynchronousSchedulingTerm\> | — | 通知 Response 的事件狀態 |
| `videoencoder_context` | Handle | — | context |
| `codec` | INT32 | 0 | 只支援 0 = H.264 |
| `input_width` / `input_height` | UINT32 | — | 尺寸 |
| `input_format` | STRING | — | `nv12`、`yuv420planar` |
| `profile` | INT32 | 2 | 0 Baseline、1 Main、2 High |
| `bitrate` | INT32 | 20000000 | bps（rate_control_mode ≠ 0 時有效） |
| `framerate` | INT32 | 30 | FPS |
| `level` | INT32 | 14 | 0~14（1.0~5.1），Tegra only |
| `hw_preset_type` | INT32 | 1 | Tegra 0~3（ULTRAFAST~SLOW）；dGPU 0~7（p0~p7） |
| `iframe_interval` | INT32 | 30 | IDR 間隔，Tegra only |
| `rate_control_mode` | INT32 | 1 | 0 CQP、1 CBR、2 VBR，Tegra only |
| `qp` | UINT32 | 20 | 0~51，Tegra only |
| `config` | STRING | custom | `pframe_cqp`、`iframe_cqp`（Tegra）、`custom` |

## VideoEncoderResponse 參數

| 參數 | 說明 |
|------|------|
| `output_transmitter` | 發佈 H.264 位元流 |
| `pool` | 輸出記憶體池 |
| `outbuf_storage_type` | 0 host、1 device（預設 1） |
| `videoencoder_context` | context |

## 結構

```
[input] → VideoEncoderRequest ─(AsynchronousSchedulingTerm)→ VideoEncoderResponse → [H.264]
                    └──────────── VideoEncoderContext ───────────┘
```
