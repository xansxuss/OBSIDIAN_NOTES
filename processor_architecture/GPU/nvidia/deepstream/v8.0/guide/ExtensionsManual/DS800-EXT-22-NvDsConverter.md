---
title: "DeepStream 8.0 NvDsConverterExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsConverterExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 視訊轉換（NvDsVideoConvert）與音訊轉換／重新取樣（AudioConvert/AudioResample）元件
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - VideoConvert
  - NVIDIA
---

轉換相關元件的 DeepStream extension。

## NvDsVideoConvert

在色彩空間之間轉換並縮放視訊（對應 nvvideoconvert 外掛）。皆為選用參數。

| 參數 | 說明 | 預設 |
|---|---|---|
| `bl-output` | block linear 輸出，僅適用 `memory:NVMM NV12` 輸出 | False |
| `compute-hw` | 縮放運算硬體：0 預設、1 GPU、2 VIC | 0 |
| `src-crop` / `dest-crop` | 裁切位置 `left:top:width:height`，例如 `20:20:40:50` | `0:0:0:0` |
| `flip-method` | 0 無、1 逆時針、2 旋轉 180、3 順時針、4 水平翻轉、5 右上對角、6 垂直翻轉、7 左上對角 | 0 |
| `gpu-id` | 運算用的 GPU ID | 0 |
| `interpolation-method` | 0 Nearest、1 Bilinear、2–5 Algo-1~4、6 Default | 6 |
| `nvbuf-memory-type` | 輸出緩衝的 `NvBufSurface` 記憶體：0 default、1 cuda-pinned、2 cuda-device、3 cuda-unified | 0 |
| `output-buffers` | 輸出緩衝數量 | 4 |
| `video-in` / `video-out` | 支援格式：I420、NV12、P010_10LE、BGRx、RGBA、GRAY8、GBR、RGB、BGR、UYVP | — |

## AudioConvert

轉換音訊格式（GStreamer `audioconvert`）。

| 參數 | 說明 | 預設 |
|---|---|---|
| `audio-in` / `audio-out` | 支援多種音訊格式（S8、U8、S16LE/BE、U16、S24_32、S32 等） | — |
| `dithering` | 抖動方法：0 none、1 rpdf、2 tpdf、3 tpdf-hf | 2 |
| `noise-shaping` | 0 none、1 error-feedback、2 simple、3 medium、4 high | 0 |

## AudioResample

重新取樣音訊。

| 參數 | 說明 | 預設 |
|---|---|---|
| `audio-in` / `audio-out` | 同上 | — |
| `quality` | 品質，0 最低、10 最佳 | 4 |
| `resample-method` | 0 nearest、1 linear、2 cubic、3 blackman-nuttall、4 kaiser | 4 |
| `sinc-filter-mode` | 0 interpolated、1 full、2 auto | 2 |
| `sinc-filter-auto-threshold` | auto 模式下的記憶體用量門檻（bytes） | 1048576 |
| `sinc-filter-interpolation` | 0 none、1 linear、2 cubic | 2 |

相關：[[DS800-EXT-23-NvDsDewarper]]。
