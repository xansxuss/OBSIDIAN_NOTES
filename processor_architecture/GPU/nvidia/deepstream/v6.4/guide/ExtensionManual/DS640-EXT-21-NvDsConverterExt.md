---
title: DeepStream 6.4 Extensions Manual - NvDsConverterExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsConverterExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: NvDsVideoConvert元件：包裝nvvideoconvert的色彩空間轉換與縮放參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - nvvideoconvert
---

# DeepStream 6.4 NvDsConverterExt

## `nvidia::deepstream::NvDsVideoConvert`（INvDsElement）

色彩空間轉換與縮放。

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `bl-output` | BOOL | False | block-linear 輸出（僅 NVMM NV12） |
| `compute-hw` | INT64 | 0 | 0 Default、1 GPU、2 VIC |
| `gpu-id` | UINT64 | 0 | GPU |
| `interpolation-method` | INT64 | 6 | 0 Nearest、1 Bilinear、2~5 Algo-1~4、6 Default |
| `nvbuf-memory-type` | INT64 | 0 | 0 default、1 pinned、2 device、3 unified |
| `output-buffers` | UINT64 | — | 輸出 buffer 數 |
| `src-crop` / `dest-crop` | STRING | — | `left:top:width:height` |
| `flip-method` | INT64 | 0 | 旋轉 / 翻轉 |
| `video-in` / `video-out` | Handle | — | 輸入 / 輸出 |

> 詳見 [[DS640-PG-Gst-nvvideoconvert]]。
