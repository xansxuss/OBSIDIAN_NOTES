---
title: DeepStream 7.1 Gst-nvvideoconvert 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvvideoconvert.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvvideoconvert 色彩格式轉換 / 縮放 / 裁切插件：支援格式、GObject 屬性、插值方法、記憶體類型與 dGPU/Jetson 差異。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvvideoconvert
  - NVMM
  - 色彩轉換
---

# DeepStream 7.1 Gst-nvvideoconvert 插件

## 一、功能概述

- 影像**色彩格式轉換 + 縮放 + 裁切**
- 支援 NVMM ↔ NVMM、RAW → NVMM、NVMM → RAW、RAW → RAW
- 輸入 / 輸出皆為帶 NvDsBatchMeta 的批次 GstBuffer（NVMM 或 RAW）

## 二、支援格式

| 平台 | 格式 |
|------|------|
| dGPU | NV12、I420、P010_10LE、BGRx、RGBA、GRAY8、RGB、BGR、**Y444、Y444_10LE、Y444_12LE**、BGR10A2_LE、UYVP、I420_12LE、**RGB10A2_LE**、GRAY16_LE |
| Jetson | NV12、I420、P010_10LE、BGRx、RGBA、GRAY8、RGB、BGR、BGR10A2_LE、UYVP、**UYVY、YUY2、YVYU、Y42B**、I420_12LE、GRAY16_LE |

- `I420_12LE`、`Y444_10LE`、`Y444_12LE` **僅支援 NVMM 記憶體**
- 12-bit NV12 以 `I420_12LE` caps 表示（GStreamer 1.16 沒有 12-bit NV12 caps），實際資料為 semiplanar，下游須當 12-bit NV12 處理
- 7.1 版本說明提到 x86/dGPU 新增 **Gray 16 LE** 與 **UYVY 轉換**（見 [[DS710-RN]]）；但插件頁面格式表中 UYVY 僅列於 Jetson，使用前請以 `gst-inspect-1.0 nvvideoconvert` 確認

## 三、GObject 屬性

| 屬性 | 說明 | 值 | 預設 |
|------|------|-----|------|
| `nvbuf-memory-type` | 配置記憶體類型 | dGPU 0~3、Jetson 0~4 | 0 |
| `src-crop` | 輸入裁切 `left:top:width:height`，超出範圍會被夾住，套用至整批 | String | — |
| `dest-crop` | 輸出區域 `left:top:width:height` | String | — |
| `interpolation-method` | 縮放插值 | 0~6 | 6 |
| `compute-hw` | 運算硬體 | 0~2 | 0 |
| `gpu-id` | GPU 編號（僅 dGPU） | Int | — |
| `output-buffers` | 輸出 buffer pool 大小 | UInt ≥ 1 | — |
| `bl-output` | NV12 輸出 block-linear NVMM（僅 Jetson） | Bool | false |
| `flip-method` | 旋轉 / 翻轉 | 0~7 | 0 |
| `allow-odd-crop` | 允許奇數裁切尺寸 | Bool | 1 |
| `contiguous-buffers` | 連續記憶體輸出 | Bool | 0 |
| `disable-passthrough` | 初始化時停用 passthrough | Bool | 0 |
| `copy-hw` | surface 複製硬體：1 GPU、2 VIC | Enum | 1 |

### 列舉值

**`compute-hw`**：0 預設（dGPU→GPU、Jetson→VIC）、1 GPU、2 VIC

**`interpolation-method`**：

| 值 | 名稱 | GPU | VIC |
|----|------|-----|-----|
| 0 | Nearest | Nearest | Nearest |
| 1 | Bilinear | Bilinear | Bilinear |
| 2 | Algo-1 | Cubic | 5-Tap |
| 3 | Algo-2 | Super | 10-Tap |
| 4 | Algo-3 | Lanczos | Smart |
| 5 | Algo-4 | 忽略 | Nicest |
| 6 | Default | Nearest | Nearest |

**`nvbuf-memory-type`**：0 預設（dGPU CUDA device / Jetson surface array）、1 pinned/host、2 device、3 unified、4 surface array（僅 Jetson）

## 四、常見用法

```bash
# NVMM NV12 → RGBA（供 nvdsosd CPU 模式）
... ! nvvideoconvert ! "video/x-raw(memory:NVMM), format=RGBA" ! nvdsosd ! ...

# 裁切輸入中央區域並縮放到 640x360
... ! nvvideoconvert src-crop="320:180:1280:720" interpolation-method=1 \
    ! "video/x-raw(memory:NVMM), width=640, height=360" ! ...

# NVMM → 系統記憶體（給 CPU 軟體元件，如 appsink / x264enc）
... ! nvvideoconvert ! "video/x-raw, format=I420" ! x264enc ! ...

# Jetson 用 VIC 轉換並水平翻轉
... ! nvvideoconvert compute-hw=2 flip-method=4 ! ...
```

## 相關筆記

- [[DS710-PG-Gst-nvstreammux-New]] — 新版 mux 不縮放，需在前面加 nvvideoconvert 統一 caps
- [[DS800-PG-Gst-nvvideoconvert]] — DS 8.0 版本（可對照）
