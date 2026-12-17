---
title: "DeepStream 8.0 NvDsTranscodeExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsTranscodeExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream JPEG/視訊解碼與 H.264/H.265 V4L2 編碼元件
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Transcode
  - NVIDIA
---

多媒體解碼與編碼元件。

## 元件總覽

| 元件 | 說明 |
|---|---|
| `NvDsJpegDecoder` | 解碼 JPEG 影像 |
| `NvDsVideoDecoder` | 以 V4L2 API 解碼視訊串流 |
| `NvDsH264Encoder` | 以 V4L2 API 編碼 H.264 |
| `NvDsH265Encoder` | 以 V4L2 API 編碼 H.265 |

## NvDsJpegDecoder

| 參數 | 說明 | 預設 |
|---|---|---|
| `Enableperf` | 量測解碼時間 | False |
| `gpu-id` | GPU ID | 0 |
| `idct-method` | IDCT 演算法：0 islow、1 ifast、2 float | 1 |
| `max-errors` | 連續解碼錯誤 N 次後出錯（-1 永不失敗、0 自動、1 第一次錯誤就失敗） | 0 |
| `in` / `video-out` | 輸入 jpeg／輸出 video（RGBA） | — |

## NvDsVideoDecoder

| 參數 | 說明 | 預設 |
|---|---|---|
| `capture-io-mode` / `output-io-mode` | 擷取（src pad）／輸出（sink pad）端 I/O 模式：0 auto、2 mmap、5 dmabuf-import | 0 |
| `cudadec-memtype` | CUDA 解碼緩衝記憶體：0 device、1 pinned、2 unified | 2 |
| `drop-frame-interval` | 丟 frame 間隔（5 表示每 5 個取 1 個） | 0 |
| `skip-frames` | 0 全解、1 略過非參考、2 只解關鍵 frame | 0 |
| `num-extra-surfaces` | v4l2 驅動給的最小解碼表面之外額外的表面數 | 0 |
| `low-latency-mode` | 針對 I 與 IPPP frame 的位元流啟用低延遲模式 | — |
| `extract-sei-type5-data` | 擷取 SEI type5 未註冊資料並附加到輸出 buffer | — |
| `extra-controls` | 裝置額外的 v4l2 controls（CID） | — |
| `gpu-id` | 解碼器 GPU ID | 0 |
| `video-in` | jpeg；video（h264、h265、divx、vp8、vp9） | — |
| `video-out` | video（NV12） | — |

## NvDsH264Encoder 與 NvDsH265Encoder

參數相同，僅 `profile` 與輸出格式不同：

| 參數 | 說明 | 預設 |
|---|---|---|
| `bitrate` | v4l2 編碼位元率 | 4000000 |
| `control-rate` | 0 variable_bitrate、1 constant_bitrate | 1 |
| `iframeinterval` | Intra frame 出現頻率 | 30 |
| `force-idr` / `force-intra` | 強制 IDR／INTRA frame | False |
| `extended-colorformat` | 在 VUI 資訊中設定延伸色彩格式（像素值 0–255） | False |
| `capture-io-mode` / `output-io-mode` | 同上 | 0 |
| `extra-controls`、`gpu-id` | 額外 v4l2 controls、編碼器 GPU ID | —、0 |
| `profile` | H.264：0 Baseline、2 Main、4 High、7 High444；H.265：0 Main、1 Main10 | 0 |
| `video-in` | video（I420、NV12、P010_10LE） | — |
| `video-out` | h264 或 h265 | — |
