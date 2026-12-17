---
title: DeepStream 6.4 插件指南 - Gst-nvdsosd
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsosd.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdsosd疊圖插件，繪製bounding box/文字/箭頭/圓形/RoI多邊形，CPU/GPU/VIC三種process-mode。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsosd
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdsosd

## 功能概述

`Gst-nvdsosd`（On-Screen Display）負責把 metadata 中紀錄的視覺化元素**實際畫到畫面上**：bounding box（可依設定做陰影/顏色/透明度混合）、文字、箭頭、圓形、線段、以及 RoI 多邊形（以一組線段表示）。所有要繪製的圖形參數都是透過 metadata 設定（例如 `NvOSD_RectParams`、`NvOSD_TextParams`、`NvOSD_ArrowParams`、`NvOSD_CircleParams`、`NvOSD_LineParams`），而非插件屬性本身控制外觀細節。

## 輸入與輸出

- **輸入**：CPU 模式下為 RGBA buffer；GPU 模式下可接受 RGBA/NV12 PL/NV12 BL；`NvDsBatchMeta`（內含 `NvDsFrameMeta`，含 bounding box/文字/線段參數）；`NvDsLineMeta`（RoI 多邊形）
- **輸出**：**原地修改**的 RGBA buffer，疊加好 bounding box、文字與多邊形

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `gpu-id` | 執行運算的 GPU（dGPU 限定） |
| `display-clock` | 是否顯示系統時鐘 |
| `display-text` | 是否顯示文字 |
| `clock-font` / `clock-font-size` | 時鐘字型與大小（CPU 模式用 Pango 字型，GPU 模式用 TrueType 字型） |
| `x-clock-offset` / `y-clock-offset` / `clock-color` | 時鐘顯示位置與顏色（ARGB） |
| `process-mode` | 繪圖模式：`0`=CPU、`1`=GPU、`2`=VIC（僅 Jetson，已淘汰） |
| `hw-blend-color-attr` | HW（VIC）模式下各類別的混合顏色設定（格式 `Class_ID,R,G,B,A`，以 `:` 分隔多個類別）；**未來版本將移除** |
| `display-bbox` | 是否繪製 bounding box |
| `display-mask` | 是否繪製實例分割遮罩 |

## 特性演進

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| Pango/Cairo 文字繪製 | | DS 2.0 |
| VIC（Jetson）與 GPU 繪製 bounding box | | DS 2.0 |
| 多邊形線段繪製 | | DS 3.0 |
| Bounding box 混合（blending） | 依 `NvOSD_RectParams` 的 `bg_color` 繪製；HW 模式需另設 `hw-blend-color-attr` | DS 4.0 |
| 箭頭繪製 | 依 `NvOSD_ArrowParams` | DS 5.0 |
| 圓形繪製 | 依 `NvOSD_CircleParams` | DS 5.0 |

> 註：物件模糊化（blur-bbox，DS 8.0）與旋轉框（OBB，DS 9.0）為 6.4 之後版本才新增的特性，6.4 當時尚未支援。

## 相關筆記

- [[DS640-PG-01-MetaData]] — nvdsosd 繪製所依據的 `NvDsFrameMeta`/`NvOSD_*Params` 結構
- [[DS640-PG-Gst-nvtracker]] — 追蹤 ID 等資訊經常搭配 nvdsosd 一起顯示於畫面
- [[DS640-PG-Gst-nvmultistreamtiler]] — 多路畫面平鋪顯示時，通常在 tiler 之後才接 nvdsosd
