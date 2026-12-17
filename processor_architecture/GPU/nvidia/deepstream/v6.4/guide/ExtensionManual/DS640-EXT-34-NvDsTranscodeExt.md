---
title: DeepStream 6.4 Extensions Manual - NvDsTranscodeExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsTranscodeExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 編解碼元件：NvDsVideoDecoder、NvDsH264/H265編碼器(V4L2)、NvDsJpegDecoder等多媒體編解碼包裝。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Encoder
  - Decoder
---

# DeepStream 6.4 NvDsTranscodeExt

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
| NvDsJpegDecoder | 依 nvjpegdec 插件屬性 |

## 相關筆記

- [[DS640-PG-Gst-nvvideo4linux2]] / [[DS640-PG-Gst-nvjpegdec]]
