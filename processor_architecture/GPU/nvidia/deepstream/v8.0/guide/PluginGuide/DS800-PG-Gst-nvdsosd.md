---
title: "DeepStream 8.0 Plugin Guide — Gst-nvdsosd"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsosd.html
author:
published:
created: 2026-11-20
description: Gst-nvdsosd On-Screen Display 插件的繪製類型、模式與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvdsosd
  - OSD
  - 視覺化
---

## 功能概述

Gst-nvdsosd 在影像上疊加邊界框、文字、箭頭、線段、圓形及 RoI 多邊形，是 pipeline 最末端的視覺化插件。

- 輸入：RGBA buffer（CPU 模式）或 RGBA / NV12 PL / NV12 BL buffer（GPU 模式）+ 上游 metadata
- 在 buffer 上**原地（in-place）**繪製，輸出即為修改後的 buffer
- 文字與多邊形參數透過 metadata 設定

---

## 支援的繪製類型

| 類型 | 設定結構 | 備註 |
|------|---------|------|
| 邊界框（bbox） | `NvOSD_RectParams` | 支援背景混合色（bg_color）；GPU 模式支援模糊（blur） |
| 文字 | `NvOSD_TextParams` | 使用 Pango + Cairo 函式庫 |
| 實例遮罩（mask） | `display-mask` 屬性控制 | 顯示 nvinfer 輸出的實例分割遮罩 |
| 箭頭 | `NvOSD_ArrowParams` | GPU 模式自 DS 6.2 起支援 |
| 圓形 | `NvOSD_CircleParams` | — |
| 線段 / 多邊形 | `NvOSD_LineParams` | — |

> GPU 模式**不支援**設定邊界框邊框的透明度（opacity）。

---

## 主要 Gst Properties

### 模式與裝置
| 屬性 | 說明 |
|------|------|
| `process-mode` | 0 CPU 模式 / 1 GPU 模式（預設） |
| `gpu-id` | 指定 GPU（僅 dGPU） |

### 顯示控制
| 屬性 | 說明 |
|------|------|
| `display-bbox` | 是否繪製邊界框 |
| `display-mask` | 是否繪製實例遮罩 |
| `display-text` | 是否顯示文字 |

### 時鐘顯示
| 屬性 | 說明 |
|------|------|
| `display-clock` | 是否顯示系統時鐘 |
| `clock-font` / `clock-font-size` | 字型與字級（0–60） |
| `x-clock-offset` / `y-clock-offset` | 時鐘位置偏移 |
| `clock-color` | 時鐘顏色（0xRRGGBBAA 格式） |

### 模糊功能（僅 GPU 模式）
| 屬性 | 說明 |
|------|------|
| `blur-bbox` | 是否啟用物件模糊 |
| `blur-on-gie-class-ids` | 指定要模糊的物件，格式 `<gie_id,class_id;gie_id,class_id>` |

---

## 相關筆記

- [[DS800-PG-Gst-nvinfer]] — 推論插件（產生繪製所需 metadata）
- [[DS800-PG-Gst-nvtracker]] — 追蹤插件（產生物件 ID）
