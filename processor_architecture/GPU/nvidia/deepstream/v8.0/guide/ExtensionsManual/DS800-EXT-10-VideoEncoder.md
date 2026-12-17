---
title: "DeepStream 8.0 VideoEncoderExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/VideoEncoderExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF H.264 視訊編碼 extension：VideoEncoderRequest/Response/Context 元件與參數（Tegra／dGPU 差異）
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - H264
  - NVIDIA
---

H.264 視訊編碼的 GXF 元件，以 V4L2 API 使用平台的硬體編碼引擎，輸出 H.264 elementary bitstream。支援 Tegra 與 dGPU；x86+dGPU 相依 DeepStream，執行前須安裝 DeepStream SDK 8.0。

由三個元件組成：`VideoEncoderRequest`、`VideoEncoderResponse`、`VideoEncoderContext`。

## VideoEncoderRequest（Codelet）

把輸入緩衝排入佇列以開始編碼。

| 參數 | 說明 | 預設 |
|---|---|---|
| `input_frame` | 接收輸入視訊緩衝的 Receiver | — |
| `inbuf_storage_type` | 輸入緩衝儲存：0 主機、1 裝置 | 1 |
| `scheduling_term` | 非同步 scheduling term，供 Response codelet 取得／設定事件狀態 | — |
| `videoencoder_context` | `VideoEncoderContext` handle | — |
| `codec` | 0：H.264（僅支援此項） | 0 |
| `input_height` / `input_width` | 輸入 frame 高／寬 | — |
| `input_format` | `nv12`（2 平面 pitch linear）或 `yuv420planar`（3 平面） | — |
| `profile` | 0 Baseline、1 Main、2 High | 2 |
| `bitrate` | 位元率（bps），`rate_control_mode != 0` 時使用 | 20000000 |
| `framerate` | 幀率 | 30 |
| `level` | H.264 level（0＝1.0 … 14＝5.1），**僅 Tegra**；dGPU 依解析度與資料率自動設定 | 14 |
| `hw_preset_type` | Tegra：0–4（ULTRAFAST/FAST/MEDIUM/SLOW）；dGPU：p0–p7 | 1 |
| `iframe_interval` | 兩個 IDR frame 的間隔，**僅 Tegra** | 30 |
| `rate_control_mode` | 0 固定 QP、1 CBR、2 VBR，**僅 Tegra** | 1 |
| `qp` | 固定 QP 模式使用，0–51，**僅 Tegra** | 20 |
| `config` | 預設組態：`pframe_cqp`（P frame、固定 QP 20、iframe_interval 5、Main、preset 0）、`iframe_cqp`（全 IDR、固定 QP 20）、`custom`（用使用者參數）；前兩者僅 Tegra，dGPU 請用 `custom` | `custom` |

## VideoEncoderResponse（Codelet）

完成編碼流程，發布編碼後的 H.264 bitstream。

| 參數 | 說明 | 預設 |
|---|---|---|
| `output_transmitter` | 發布壓縮資料（輸出 tensor）的 Transmitter | — |
| `pool` | 輸出資料的記憶體配置器 | — |
| `outbuf_storage_type` | 輸出緩衝：0 主機、1 裝置 | 1 |
| `videoencoder_context` | context handle | — |

## VideoEncoderContext

實作編碼器 context 的元件，無參數。

相關：[[DS800-EXT-11-VideoDecoder]]（對應解碼器）。
