---
title: "DeepStream 8.0 Plugin Guide — Gst-nvmultistreamtiler"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvmultistreamtiler.html
author:
published:
created: 2026-11-20
description: Gst-nvmultistreamtiler 多串流拼貼插件的排版邏輯、縮放方式與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvmultistreamtiler
  - 多路顯示
  - 拼貼
---

## 功能概述

Gst-nvmultistreamtiler 將批次緩衝區（batched buffer）合成為單一 2D 拼貼畫面，常用於多路監控的預覽輸出。

- **輸入**：NV12 或 RGBA 批次緩衝區 + `NvDsBatchMeta`
- **輸出**：單一合成影格 + 座標轉換後的 `NvDsBatchMeta`
- **排列方式**：依 stream ID 以**列優先（row-major）**順序，從來源 0 開始，由左至右、由上至下

---

## 關鍵機制

| 機制 | 說明 |
|------|------|
| 座標同步 | 每個來源畫面縮放後，`NvDsObjectMeta` 中的 bounding box 座標會同步調整至拼貼後的位置 |
| 快取補幀 | 若某路來源幀率較低，使用舊影格填補，減少閃爍 |
| 動態重排 | 執行期新增來源超出容量時，自動重新配置版面 |
| 單路放大 | `show-source` 設定指定 stream ID 可全螢幕放大該路 |

---

## 主要 Gst Properties

| 屬性 | 型別 | 說明 |
|------|------|------|
| `rows` | 整數 | 拼貼輸出的列數 |
| `columns` | 整數 | 拼貼輸出的行數 |
| `width` | 整數 | 拼貼輸出總寬度（像素） |
| `height` | 整數 | 拼貼輸出總高度（像素） |
| `show-source` | 整數 | 放大顯示指定來源（-1 顯示全部） |
| `gpu-id` | 整數 | 指定 GPU（僅 dGPU） |
| `nvbuf-memory-type` | 整數 | CUDA 記憶體類型（dGPU: 0–3；Jetson: 0 或 4） |
| `compute-hw` | 整數 | 縮放運算硬體（0 預設、1 GPU、2 VIC；VIC 僅 Jetson） |
| `square-seq-grid` | 布林 | 依來源數量自動排成方形網格，空格置於最後 |
| `custom-tile-config` | 枚舉 | 自訂各來源位置與解析度（保留，預設 null） |

### `nvbuf-memory-type` 數值

| 平台 | 有效值 |
|------|--------|
| dGPU | 0（預設）、1 Pinned、2 Device、3 Unified |
| Jetson | 0（預設 surface array）、4（surface array） |

---

## 使用注意

- `compute-hw=2`（VIC）僅 Jetson 有效；dGPU 固定使用 GPU
- 輸入格式僅限 NV12 與 RGBA
- `show-source=-1` 顯示全部；`show-source=N`（N≥0）放大第 N 路
- `custom-tile-config` 目前為預留功能，尚未開放使用

---

## 版本演進

| DS 版本 | 新增功能 |
|---------|---------|
| DS 2.0 | 2D 拼貼、座標縮放、多 GPU、單路放大 |
| DS 3.0 | 可設定 CUDA 記憶體類型（Pinned/Device/Unified）、執行期重新配置 |

---

## 相關筆記

- [[DS800-PG-Gst-nvstreammux]] — 串流多工插件（上游）
- [[DS800-PG-Gst-nvstreamdemux]] — 批次解多工插件
- [[DS800-PG-Gst-nvdsosd]] — OSD 插件（通常接在 tiler 之後）
