---
title: DeepStream 7.1 Extensions Manual - NvDsOutputSinkExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsOutputSinkExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 輸出元件：NvDsFakeSink、NvDsFileOut（編碼存檔）、NvDsVideoRenderer、NvDsRtspOut、XvImageSink、AlsaAudioRenderer 參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Sink
  - RTSP
---

# DeepStream 7.1 NvDsOutputSinkExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `3fc9ad87-03e7-47a8-bbfc-8501c3f7ff2f` |
| 版本 | 1.6.0 |

## 元件

| 元件 | 內部管線 / 說明 |
|------|----------------|
| `NvDsFakeSink` | 丟棄資料（效能測試） |
| `NvDsFileOut` | queue → nvvideoconvert → encoder → parse → mux → filesink |
| `NvDsVideoRenderer` | queue → nvvideoconvert → renderer |
| `NvDsVideoRendererPropertyController` | renderer 屬性控制器（connector） |
| `NvDsRtspOut` | queue → nvvideoconvert → encoder → parse → rtppay → udpsink + RTSP server |
| `XvImageSink` | Xv 視訊 sink |
| `AlsaAudioRenderer` | ALSA 音效輸出 |

## NvDsFileOut

| 參數 | 預設 | 說明 |
|------|------|------|
| `output-file` | — | 輸出檔 |
| `codec` | 1 | 1 H.264、2 H.265、3 MPEG4 |
| `container` | 1 | 1 MP4、2 MKV |
| `enc-type` | 0 | 0 硬體、1 軟體 |
| `bitrate` | 0 | bps |
| `iframeinterval` | 0 | 硬體編碼器 I 幀間隔 |
| `profile` | 0 | 0 baseline、1 main、2 high、3 main10 |
| `gpu-id` / `nvbuf-memory-type` | 0 | |
| `sync` / `qos` | False | |

## NvDsVideoRenderer

| 參數 | 預設 | 說明 |
|------|------|------|
| `video-sink` | 2 | 1 fake、2 EGL、3 overlay |
| `width` / `height` / `offset-x` / `offset-y` | 0 | 視窗 |
| `sync` | True | |
| `conn-id` / `plane-id` / `set-mode` / `color-range` | — | nvdrmvideosink 用 |
| `prop-controller` | — | 屬性控制器 |

## NvDsRtspOut

| 參數 | 預設 | 說明 |
|------|------|------|
| `rtsp-port` | 8554 | RTSP server port |
| `codec` | 1 | 1 H.264、2 H.265、3 MPEG4 |
| `enc-type` | 0 | 硬體 / 軟體 |
| `bitrate` | 0 | |
| `iframeinterval` | 30 | |
| `profile` | 0 | |
| `sync` | True | |
| `video-in` / `audio-in` | — | NvDsOnRequestInput |

## NvDsFakeSink

`sync`（False）、`async`（True）、`dump`（False）、`num-buffers`（-1）、`max-lateness`（-1）、`silent`（True）、`qos`（False）… 等 GstBaseSink 屬性。

## XvImageSink / AlsaAudioRenderer

| 元件 | 主要參數 |
|------|---------|
| XvImageSink | `display`、`force-aspect-ratio`（True）、`sync`（True）、`max-lateness`（5000000）、亮度 / 對比 / 色調 / 飽和度 |
| AlsaAudioRenderer | `device`（default）、`buffer-time`（200000 µs）、`latency-time`（10000 µs）、`slave-method`（1 skew）、`provide-clock`（True）、`sync`（True） |
