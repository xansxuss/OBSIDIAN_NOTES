---
title: DeepStream 6.4 Extensions Manual - MultimediaExtension
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/MultimediaExtension.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF多媒體擴充：AudioBuffer/VideoBuffer資料元件、支援的影像格式、surface layout與音訊格式。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - VideoBuffer
---

# DeepStream 6.4 MultimediaExtension

## 元件

| 元件 | 說明 |
|------|------|
| `nvidia::gxf::AudioBuffer` | 音訊 buffer 記憶體與中繼資料（類似 Tensor） |
| `nvidia::gxf::VideoBuffer` | 影像 buffer 記憶體與中繼資料（類似 Tensor） |

## 影像格式（皆加 `GXF_VIDEO_FORMAT_` 前綴）

| 類別 | 格式 |
|------|------|
| YUV 4:2:0 | YUV420、YUV420_ER、YUV420_709、YUV420_709_ER、NV12、NV12_ER、NV12_709、NV12_709_ER |
| YUV 4:4:4 | NV24、NV24_ER |
| 32-bit RGB | RGBA、BGRA、ARGB、ABGR、RGBX、BGRX、XRGB、XBGR |
| 24-bit RGB | RGB、BGR、R8_G8_B8、B8_G8_R8（planar） |
| 灰階 | GRAY、GRAY16、GRAY32、GRAY32F |
| 高位元 RGB | RGB16、BGR16、RGB32、BGR32、R16_G16_B16、B16_G16_R16、R32_G32_B32、B32_G32_R32 |
| 深度 | R8_G8_B8_D8、R16_G16_B16_D16、R32_G32_B32_D32、RGBD8、RGBD16、RGBD32、D32F、D64F |
| RAW Bayer | RAW16_RGGB、RAW16_BGGR、RAW16_GRBG、RAW16_GBRG |

## Surface layout

`GXF_SURFACE_LAYOUT_PITCH_LINEAR`、`GXF_SURFACE_LAYOUT_BLOCK_LINEAR`

## 音訊

| 項目 | 值 |
|------|----|
| 格式 | `S16LE`（16-bit PCM）、`F32LE`（32-bit float） |
| 排列 | `INTERLEAVED`（LRLRLR）、`NON_INTERLEAVED`（LLLRRR） |

## 相關筆記

- [[DS640-EXT-09-VideoEncoderExtension]] / [[DS640-EXT-10-VideoDecoderExtension]]
