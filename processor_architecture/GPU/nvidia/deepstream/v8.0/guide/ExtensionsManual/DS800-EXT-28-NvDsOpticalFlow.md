---
title: "DeepStream 8.0 NvDsOpticalFlowExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsOpticalFlowExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 光流（NvDsOpticalFlow）與光流視覺化（NvDsOpticalFlowVisual）元件
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - OpticalFlow
  - NVIDIA
---

DeepStream 光流（Optical Flow）元件。

## NvDsOpticalFlow

GStreamer NV Optical Flow 外掛對應。

| 參數 | 說明 | 預設 |
|---|---|---|
| `dump-of-meta` | 傾印光流 meta | False |
| `gpu-id` | GPU ID | 0 |
| `grid-size` | 網格大小；0：`NVOF_GRID_SIZE_4x4` | 0 |
| `pool-size` | 光流記憶體池大小 | 7 |
| `preset-level` | 0 `NV_OF_PERF_LEVEL_FAST`、1 MEDIUM、2 SLOW | 0 |
| `qos` | 處理 QoS 事件 | False |
| `video-in` / `video-out` | video（NV12） | — |

## NvDsOpticalFlowVisual

光流視覺化外掛對應。

| 參數 | 說明 | 預設 |
|---|---|---|
| `gpu-id` | GPU ID | 0 |
| `video-in` | video（NV12、RGBA） | — |
| `video-out` | video（RGBA） | — |
