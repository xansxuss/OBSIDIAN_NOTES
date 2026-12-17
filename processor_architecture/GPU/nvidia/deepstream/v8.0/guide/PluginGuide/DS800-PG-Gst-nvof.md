---
title: DeepStream 8.0 Gst-nvof 插件（光流）
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvof.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvof硬體光流插件：支援平台、GObject屬性、NvDsOpticalFlowMeta輸出格式(S10.5定點數、4x4 grid)。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvof
  - OpticalFlow
  - 光流
---

# DeepStream 8.0 Gst-nvof 插件（光流）

## 一、功能概述

- 使用 NVIDIA **硬體光流加速器（NVOFA）** 計算兩幀間的運動向量
- 用途：物件偵測與追蹤、插幀（frame rate up-conversion）、深度估計、影像拼接

| 方向 | 內容 |
|------|------|
| 輸入 | 含 NV12 幀的 buffer（以前後兩幀為一組） |
| 輸出 | NV12 幀 + `NvDsOpticalFlowMeta`（光流向量圖） |

## 二、支援平台

- dGPU：**Turing 世代以後**（TU117 除外），含 Blackwell
- Jetson：Orin 世代以上（含 Jetson Thor）
- `gpu-id`、`preset-level=2` 僅 dGPU 有效

## 三、GObject 屬性

| 屬性 | 說明 | 值 |
|------|------|-----|
| `gpu-id` | GPU 編號（僅 dGPU） | Int |
| `dump-of-meta` | 將光流圖傾印為 `.bin` | Bool |
| `preset-level` | 0 FAST（預設）、1 MEDIUM、2 SLOW（僅 dGPU） | 0~2 |
| `grid-size` | 區塊大小；**僅支援 0（4×4）** | 0 |
| `pool-size` | 內部運動向量輸出 buffer 數 | Int ≥ 1（例 7） |

## 四、輸出 Metadata

| 項目 | 內容 |
|------|------|
| 結構 | `NvDsOpticalFlowMeta` |
| meta_type | `NVDS_OPTICAL_FLOW_META` |
| 位置 | `NvDsFrameMeta.frame_user_meta_list` |
| 向量 | `NvOFFlowVector { gshort flowx; gshort flowy; }` |
| 解析度 | 每 **4×4 像素區塊**一個向量 |
| 數值格式 | 有號 **S10.5 定點數**（1 sign + 10 整數 + 5 小數位，只用前 2 小數位 → 1/4 像素精度） |

轉浮點：

```c
float fx = vec->flowx / 32.0f;
float fy = vec->flowy / 32.0f;
```

## 五、範例管線

```bash
gst-launch-1.0 filesrc location=sample_1080p_h264.mp4 ! qtdemux ! h264parse ! nvv4l2decoder \
  ! m.sink_0 nvstreammux name=m width=1920 height=1080 batch-size=1 \
  ! nvof preset-level=0 ! nvofvisual ! nvvideoconvert ! autovideosink
```

> Sink：x86 dGPU 可用 `autovideosink`／`nv3dsink`；Jetson 統一改用 **nv3dsink**（`nveglglessink` 8.0 起已棄用）。

## 相關筆記

- [[DS800-PG-Gst-nvofvisual]] — 光流視覺化
