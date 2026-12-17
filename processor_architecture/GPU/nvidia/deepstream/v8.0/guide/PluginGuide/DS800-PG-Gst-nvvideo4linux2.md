---
title: DeepStream 8.0 Gst-nvvideo4linux2 插件（硬體編解碼）
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvvideo4linux2.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvvideo4linux2硬體解碼器/編碼器：支援codec與位元深度、解碼與編碼GObject屬性、dGPU與Jetson差異。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - nvv4l2decoder
  - nvv4l2h264enc
  - NVDEC
  - NVENC
---

# DeepStream 8.0 Gst-nvvideo4linux2 插件（硬體編解碼）

> 對應 GStreamer 元件：`nvv4l2decoder`（解碼）、`nvv4l2h264enc` / `nvv4l2h265enc` / `nvv4l2av1enc`（編碼）。

## 一、解碼器

### 支援格式

| Codec | 輸入 | 輸出 |
|-------|------|------|
| H.264 | 8-bit 4:2:0 | 8-bit NV12 |
| H.265 | 8/10/12-bit 4:2:0 與 4:4:4 | 8/10/12-bit NV12 或 YUV444（依串流） |
| AV1 | 8-bit 4:2:0 | 8-bit NV12 |
| JPEG / MJPEG | JPEG/MJPEG | — |

- **10/12-bit YUV444 僅 x86/dGPU**
- JPEG 解碼前需加開源 `jpegparse`

### 解碼 GObject 屬性

| 屬性 | 平台 | 說明 / 預設 |
|------|------|-------------|
| `drop-frame-interval` | 共用 | 每 N 幀輸出 1 幀（1~30），預設 0 |
| `num-extra-surfaces` | 共用 | 額外 surface（1~24），預設 0 |
| `skip-frames` | 共用 | 0 全部（預設）、1 跳過非參考幀（僅 Jetson）、2 只解 key frame |
| `capture-io-mode` / `output-io-mode` | 共用 | 預設 0（auto） |
| `cudadec-memtype` | dGPU | 0 device、1 pinned、**2 unified（預設）** |
| `low-latency-mode` | dGPU | 低延遲，預設 false |
| `gpu-id` | dGPU | 預設 0；Blackwell 世代同樣適用 |

Jetson 專屬（JP 7.0 / r38.2 BSP）：`capture-buffer-dynamic-allocation`、`disable-dpb`、`enable-error-check`、`enable-frame-type-reporting`、`enable-full-frame`、`enable-max-performance`、`mjpeg`；Jetson Thor 一併支援。

## 二、編碼器

### 支援格式

| Codec | 輸入 |
|-------|------|
| H.264 | 8-bit I420/NV12、YUV444 |
| H.265 | 8/10-bit I420/NV12、YUV444 |
| AV1 | 輸出支援 AV1 |

- **8/10-bit YUV444 輸入僅 x86/dGPU**

### 主要編碼 GObject 屬性

| 屬性 | 平台 | 說明 / 預設 |
|------|------|-------------|
| `bitrate` | 共用 | bps，預設 4000000 |
| `control-rate` | 共用 | 0 VBR、**1 CBR（預設）**、2 constant QP |
| `iframeinterval` | 共用 | 預設 30 |
| `idrinterval` | 共用 | 預設 256 |
| `profile` | 共用 | H.264：0 Baseline、2 Main、4 High、7 High444；H.265：0 Main、1 Main10、3 FREXT |
| `preset-id` | dGPU | 1~7（P1~P7），預設 1 |
| `tuning-info-id` | dGPU | 1 高畫質、**2 低延遲（預設）**、3 超低延遲、4 無損 |
| `maxbitrate` / `vbvbufsize` / `vbvinit` | dGPU | VBR / VBV buffer |
| `insert-sps-pps` / `num-B-Frames` / `preset-level` / `vbv-size` | Jetson | 串流用參數 |

## 三、平台差異總結

| 類別 | 屬性 / 功能 |
|------|-------------|
| 共用 | `drop-frame-interval`、`num-extra-surfaces`、`skip-frames`、I/O mode、`bitrate`、`control-rate`、`iframeinterval`、`profile` |
| dGPU 專屬 | `cudadec-memtype`、`gpu-id`、`low-latency-mode`、`preset-id`、`tuning-info-id`、10/12-bit YUV444 解碼、8/10-bit YUV444 編碼 |
| Jetson 專屬 | 動態 capture buffer、`disable-dpb`、`mjpeg`、`insert-sps-pps`、`num-B-Frames`、`preset-level` |

## 四、範例管線

```bash
# 解碼 H.264 檔案
gst-launch-1.0 filesrc location=sample_1080p_h264.mp4 ! qtdemux ! h264parse \
  ! nvv4l2decoder ! nvvideoconvert ! autovideosink

# 編碼 H.265 輸出 MP4（dGPU 低延遲 + P4）
... ! nvvideoconvert ! "video/x-raw(memory:NVMM), format=NV12" \
    ! nvv4l2h265enc bitrate=8000000 preset-id=4 tuning-info-id=2 iframeinterval=30 \
    ! h265parse ! qtmux ! filesink location=out.mp4
```

## 相關筆記

- [[DS800-PG-Gst-nvurisrcbin]] — 內部使用 nvv4l2decoder
- [[DS800-PG-Gst-nvvideoconvert]] — 編碼前格式轉換
