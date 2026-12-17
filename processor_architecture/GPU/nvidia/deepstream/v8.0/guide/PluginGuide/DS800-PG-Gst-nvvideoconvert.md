---
title: "DeepStream 8.0 Plugin Guide — Gst-nvvideoconvert"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvvideoconvert.html
author:
published:
created: 2026-11-20
description: Gst-nvvideoconvert 色彩格式轉換插件的支援格式、記憶體類型與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvvideoconvert
  - 色彩轉換
---

## 功能概述

Gst-nvvideoconvert 執行影像色彩格式轉換與縮放，支援 NVMM 與 RAW 記憶體之間的四種組合。

- 支援輸入與輸出畫面的裁切（src-crop / dest-crop）
- 以批次緩衝（batched buffer）搭配 `NvDsBatchMeta` 運作
- DS 8.0 新增 **U16 格式**支援

---

## 記憶體組合支援

| 輸入 | 輸出 | 支援 |
|------|------|------|
| NVMM | NVMM | ✓ |
| RAW | NVMM | ✓ |
| NVMM | RAW | ✓ |
| RAW | RAW | ✓ |

---

## 支援的色彩格式

### dGPU
`NV12`、`I420`、`P010_10LE`、`BGRx`、`RGBA`、`GRAY8`、`RGB`、`BGR`、`Y444`、`Y444_10LE`、`Y444_12LE`、`BGR10A2_LE`、`UYVP`、`I420_12LE`、`RGB10A2_LE`、`GRAY16_LE`、`BGRA64_LE`

### Jetson
`NV12`、`I420`、`P010_10LE`、`BGRx`、`RGBA`、`GRAY8`、`RGB`、`BGR`、`BGR10A2_LE`、`UYVP`、`UYVY`、`YUY2`、`YVYU`、`Y42B`、`I420_12LE`、`GRAY16_LE`、`BGRA64_LE`

---

## 使用注意事項

- 12-bit NV12 的 caps 顯示為 `I420_12LE`，但實際資料是 12-bit semiplanar，下游需以 12-bit NV12 處理
- `I420_12LE`、`Y444_10LE`、`Y444_12LE` 僅支援 NVMM 記憶體
- `BGRA64_LE` 僅支援與 `UYVP` 或 `BGRA64_LE` 之間的轉換
- Jetson 上若使用 `GRAY16_LE`、`BGR10A2_LE`、`RGB10A2_LE`、`BGRA64_LE`、`RGB`、`BGR`、`UYVP`、`I420_12LE`、YUV444 系列等格式，需明確設定：
  ```
  compute-hw=GPU
  copy-hw=GPU
  nvbuf-memory-type=nvbuf-mem-cuda-device
  ```

---

## 主要 Gst Properties

| 屬性 | 說明 | 預設值 |
|------|------|--------|
| `nvbuf-memory-type` | 配置的記憶體類型 | 0 |
| `src-crop` | 輸入裁切區域（left:top:width:height） | — |
| `dest-crop` | 輸出放置區域（left:top:width:height） | — |
| `interpolation-method` | 插值方法（0 最近鄰、1 雙線性，其餘為 GPU/VIC 專用） | 6 |
| `compute-hw` | 運算硬體：0 預設、1 GPU、2 VIC | 0 |
| `copy-hw` | 表面複製硬體：1 GPU、2 VIC | 1 |
| `gpu-id` | 指定 GPU（僅 dGPU） | — |
| `flip-method` | 旋轉或翻轉方式（0–7） | 0 |
| `bl-output` | Jetson 專用：NV12 輸出 block linear NVMM | false |
| `output-buffers` | 輸出緩衝池大小 | — |
| `allow-odd-crop` | 允許奇數尺寸裁切區域 | 1 |
| `disable-passthrough` | 初始化時停用 passthrough 模式 | 0 |
| `contiguous-buffers` | 啟用連續輸出緩衝 | 0 |

---

## 相關筆記

- [[DS800-PG-Gst-nvstreammux]] — 串流多工（上游縮放）
- [[DS800-PG-Gst-nvdewarper]] — 魚眼校正（通常接在 nvvideoconvert 之前）
