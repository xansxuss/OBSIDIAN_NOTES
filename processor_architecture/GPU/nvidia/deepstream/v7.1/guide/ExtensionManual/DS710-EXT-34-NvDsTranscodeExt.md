---
title: DeepStream 7.1 Extensions Manual - NvDsTranscodeExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsTranscodeExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 編解碼元件：NvDsVideoDecoder、NvDsH264/H265 編碼器（V4L2）、NvDsJpegDecoder 等多媒體編解碼包裝。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Encoder
  - Decoder
---

# DeepStream 7.1 NvDsTranscodeExt

> ⚠️ 7.1 / 7.0 本頁拒絕自動擷取，僅取得部分摘要，內容不完整。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `e5590555-9031-4187-a217-4518c149c2d0` |
| 版本 | 1.4.0（7.0 頁面） |

## 元件

| 元件 | 說明 |
|------|------|
| `NvDsVideoDecoder` | V4L2 硬體解碼（nvv4l2decoder） |
| `NvDsVideoEncoderH264` | V4L2 H.264 編碼（nvv4l2h264enc） |
| `NvDsVideoEncoderH265` | V4L2 H.265 編碼（nvv4l2h265enc） |
| `NvDsJpegDecoder` | JPEG 解碼（nvjpegdec） |

## 主要參數（依對應插件屬性）

| 元件 | 參數 |
|------|------|
| NvDsVideoDecoder | `capture-io-mode`、`output-io-mode`、`drop-frame-interval`、`num-extra-surfaces`、`skip-frames`、`cudadec-memtype`、`gpu-id`、`low-latency-mode` |
| H264 / H265 Encoder | `bitrate`、`iframeinterval`、`preset-level`、`profile`、`control-rate`、`idrinterval`、`insert-sps-pps`、`gpu-id` |
| NvDsJpegDecoder | `DeepStream`、`Enableperf`… |

> 元件類別名稱與參數依舊版摘要與插件屬性補充，實際以 Composer 元件清單為準。

## 相關筆記

- [[DS710-PG-Gst-nvvideo4linux2]] / [[DS710-PG-Gst-nvjpegdec]]
