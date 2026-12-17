---
title: "DeepStream 8.0 MultimediaExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/MultimediaExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 多媒體 extension：AudioBuffer/VideoBuffer 資料型別與支援的音訊／視訊格式列表
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - GXF
  - NVIDIA
---

GXF Core 中與多媒體相關的資料型別、介面與元件。

## AudioBuffer

類似標準 extension 中的 Tensor，持有音訊緩衝的記憶體與中繼資料。`AudioBufferInfo` 欄位：

| 欄位 | 說明 |
|---|---|
| channels | 每個音訊 frame 的聲道數 |
| samples | 每個 frame 的取樣數 |
| sampling_rate | 取樣率（Hz） |
| bytes_per_sample | 每個取樣的位元組數 |
| audio_format | `AudioFormat` |
| audio_layout | `AudioLayout` |

| AudioFormat | 說明 |
|---|---|
| `GXF_AUDIO_FORMAT_S16LE` | 16 位元有號 PCM |
| `GXF_AUDIO_FORMAT_F32LE` | 32 位元浮點 |

| AudioLayout | 說明 |
|---|---|
| `GXF_AUDIO_LAYOUT_INTERLEAVED` | 各聲道交錯：LRLRLR |
| `GXF_AUDIO_LAYOUT_NON_INTERLEAVED` | 各聲道不交錯：LLLRRR |

## VideoBuffer

類似 Tensor，持有視訊緩衝的記憶體與中繼資料。`VideoBufferInfo` 欄位：`width`、`height`、`color_format`（`VideoFormat`）、`color_planes`（該格式對應的 `ColorPlane`）、`surface_layout`（`SurfaceLayout`）。

### 支援的 VideoFormat（依類別）

| 類別 | 格式 |
|---|---|
| YUV 4:2:0 多平面 | `YUV420`、`YUV420_ER`、`YUV420_709`、`YUV420_709_ER`（BT.601／BT.709；ER = Extended Range） |
| NV12（UV 交錯） | `NV12`、`NV12_ER`、`NV12_709`、`NV12_709_ER` |
| YUV 4:4:4 | `NV24`、`NV24_ER`（UV 交錯） |
| 單平面 8 位元 RGB 類 | `RGBA`、`BGRA`、`ARGB`、`ABGR`、`RGBX`、`BGRX`、`XRGB`、`XBGR`、`RGB`、`BGR` |
| 多平面 RGB | `R8_G8_B8`、`B8_G8_R8`、`R16_G16_B16`、`B16_G16_R16`、`R32_G32_B32`、`B32_G32_R32` |
| 高位元 RGB 單平面 | `RGB16`、`BGR16`、`RGB32`、`BGR32` |
| 灰階 | `GRAY`（8 位元）、`GRAY16`、`GRAY32`、`GRAY32F`（浮點） |
| RGBD | `R8_G8_B8_D8`、`R16_G16_B16_D16`、`R32_G32_B32_D32`（多平面）、`RGBD8`、`RGBD16`、`RGBD32`（單平面） |
| 深度 | `D32F`、`D64F` |
| RAW Bayer（16 位元） | `RAW16_RGGB`、`RAW16_BGGR`、`RAW16_GRBG`、`RAW16_GBRG` |

以上皆加 `GXF_VIDEO_FORMAT_` 前綴。

### SurfaceLayout

| 值 | 說明 |
|---|---|
| `GXF_SURFACE_LAYOUT_PITCH_LINEAR` | pitch linear 表面記憶體 |
| `GXF_SURFACE_LAYOUT_BLOCK_LINEAR` | block linear 表面記憶體 |

相關：[[DS800-EXT-10-VideoEncoder]]、[[DS800-EXT-11-VideoDecoder]]。
