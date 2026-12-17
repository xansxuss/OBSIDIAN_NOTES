---
title: DeepStream 7.1 Extensions Manual - NvDsConverterExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsConverterExt.html
author: NVIDIA
published:
created: 2026-11-28
description: NvDsVideoConvert 元件：包裝 nvvideoconvert 的色彩空間轉換與縮放參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvvideoconvert
---

# DeepStream 7.1 NvDsConverterExt

> ⚠️ 7.1 本頁拒絕自動擷取，依 7.1 / 6.1 搜尋摘要與插件屬性整理，可能不完整。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `7fe1ae48-7bb3-49a8-98fb-142ba07eb273` |
| 版本 | 1.6.0 |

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

> `src-crop` / `dest-crop` / `flip-method` 依 Gst-nvvideoconvert 屬性補充，詳見 [[DS710-PG-Gst-nvvideoconvert]]。
