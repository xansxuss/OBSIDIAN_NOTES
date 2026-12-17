---
title: DeepStream 7.1 Gst-nvmultistreamtiler 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvmultistreamtiler.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvmultistreamtiler 多路拼接顯示插件：2D tile 合成、show-source 單路放大、square-seq-grid 自動排列與平台記憶體設定。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvmultistreamtiler
  - 顯示
---

# DeepStream 7.1 Gst-nvmultistreamtiler 插件

## 一、功能概述

- 將批次 buffer 合成為 **2D 拼接畫面（tile）**
- 每路幀縮放至其 tile 位置，**BBox metadata 同步縮放**
- 新來源超出既有 tile 空間時自動重新配置
- 低幀率來源會快取舊幀，避免畫面閃爍

| 方向 | 內容 |
|------|------|
| 輸入 | 帶 NvDsBatchMeta 的批次 Gst Buffer（NV12 / RGBA） |
| 輸出 | 單一合成 Gst Buffer + 轉換後的 NvDsBatchMeta（NV12 / RGBA） |

### 功能演進

| 功能 | 版本 |
|------|------|
| 2D tile 合成、BBox 隨縮放調整、多 GPU、單路放大預覽 | DS 2.0 |
| 可設定 CUDA 記憶體類型、執行期新增來源時重新配置 tile | DS 3.0 |

## 二、GObject 屬性

| 屬性 | 說明 | 值 |
|------|------|-----|
| `rows` / `columns` | 拼接列數 / 欄數 | Int ≥ 1 |
| `width` / `height` | 輸出寬高（像素） | Int ≥ 1 |
| `show-source` | 單路放大；-1 顯示全部 | -1 ~ 2147483647 |
| `gpu-id` | GPU 編號（僅 dGPU） | Int |
| `nvbuf-memory-type` | 輸出記憶體類型 | 0~4 |
| `custom-tile-config` | 自訂 tile 位置與解析度（程式設定，全部或全不設；保留未來使用） | `CustomTileConfig`，預設 null |
| `compute-hw` | 縮放硬體（僅 Jetson） | 0~2 |
| `square-seq-grid` | 依來源數自動排成正方形網格 | Bool |

## 三、排列規則

- **列優先（row-major）**：來源 0 在左上，由左至右填滿第一列再換列
- `show-source`：`-1` 合成全部；`≥ 0` 只顯示該路並放大
- `square-seq-grid=1`：依來源數選正方形網格，依序放置，空 tile 留在最後

```bash
# 範例：4 路拼成 2x2，輸出 1920x1080
... ! nvstreammux batch-size=4 width=1920 height=1080 ! nvinfer ... \
    ! nvmultistreamtiler rows=2 columns=2 width=1920 height=1080 \
    ! nvvideoconvert ! nvdsosd ! nveglglessink
```

## 四、平台差異

| 項目 | dGPU | Jetson |
|------|------|--------|
| `nvbuf-memory-type` | 0 預設（cuda-device）、1 pinned/host、2 device、3 unified | 0 預設（surface array）、4 surface array |
| `gpu-id` | 適用 | 不適用 |
| `compute-hw` | 不使用（預設 GPU） | 0 預設（VIC）、1 GPU、2 VIC |

## 相關筆記

- [[DS710-PG-Gst-nvdsosd]] — 疊加繪製
- [[DS710-PG-Gst-nvstreamdemux]] — 拆回各路（替代拼接）
- [[DS800-PG-Gst-nvmultistreamtiler]] — DS 8.0 版本（可對照）
