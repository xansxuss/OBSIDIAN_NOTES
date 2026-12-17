---
title: "DeepStream 8.0 Plugin Guide — Gst-nvdewarper"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdewarper.html
author:
published:
created: 2026-11-20
description: Gst-nvdewarper 魚眼鏡頭校正插件的投影類型、設定檔參數與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvdewarper
  - 魚眼校正
  - 360度相機
---

## 功能概述

Gst-nvdewarper 對相機輸入進行影像校正（dewarping），支援 18 種投影轉換，常用於魚眼鏡頭或 360 度相機。

**處理流程：**
1. 讀取設定檔，建立最多 4 組校正面設定
2. 接收解碼後的 RGBA 影格
3. 產生最多 4 個校正面
4. 以 NPP API 縮放至輸出解析度
5. 將含校正面的 buffer 推送給下游

**輸出 metadata**：`NvDewarperSurfaceMeta`（含 projection_type、surface_index、source_id、num_filled_surfaces）

---

## 支援的投影類型（18 種）

| 編號 | 轉換方式 | 適用場景 |
|------|---------|---------|
| 1 | 魚眼 → PushBroom | 360-D 應用 |
| 2 | 魚眼 → 垂直徑向圓柱 | 360-D 應用 |
| 3 | 透視 → 透視 | 一般校正 |
| 4 | 魚眼 → 透視 | 魚眼取景 |
| 5 | 魚眼 → 魚眼 | 格式轉換 |
| 6 | 魚眼 → 圓柱 | 全景展開 |
| 7 | 魚眼 → 等距長方投影 | 全景展開 |
| 8 | 魚眼 → Panini | 廣角壓縮 |
| 9 | 透視 → 等距長方投影 | — |
| 10 | 透視 → Panini | — |
| 11 | 等距長方 → 圓柱 | — |
| 12 | 等距長方 → 等距長方 | 重新投影 |
| 13 | 等距長方 → 魚眼 | — |
| 14 | 等距長方 → Panini | — |
| 15 | 等距長方 → 透視 | — |
| 16 | 等距長方 → PushBroom | 360-D 應用 |
| 17 | 等距長方 → 立體投影 | — |
| 18 | 等距長方 → 垂直徑向圓柱 | 360-D 應用 |

---

## 主要 Gst Properties

| 屬性 | 說明 |
|------|------|
| `config-file` | 設定檔路徑 |
| `gpu-id` | GPU 裝置編號（僅 dGPU） |
| `source-id` | 來源 ID（如相機 ID） |
| `num-batch-buffers` | 每個 buffer 的校正面數量（0–4） |
| `num-output-buffers` | 配置的輸出 buffer 數量 |
| `nvbuf-memory-type` | 記憶體類型（dGPU 與 Jetson 選項不同） |

---

## 設定檔參數

### 全域參數
| 參數 | 說明 |
|------|------|
| `output-width` / `output-height` | 校正面縮放後的輸出尺寸 |
| `dewarp-dump-frames` | 要輸出的校正影格數（除錯用） |
| `aisle-calibration-file` | 360-D 走道校準 CSV（設定後忽略 `[surface<n>]`） |
| `spot-calibration-file` | 360-D 定點校準 CSV |

### `[surface<n>]` 參數（n 為 0–3）
| 類別 | 參數 |
|------|------|
| 基本 | `projection-type`、`surface-index`、`width`、`height` |
| 視角 | `yaw`、`pitch`、`roll`、`top-angle`、`bottom-angle` |
| 光學 | `focal-length`、`src-fov`、`distortion`、`src-x0`、`src-y0` |
| 其他 | `cuda-address-mode`（0 clamp / 1 border）、`rot-axes`、`control`、`rot-matrix`、`dst-focal-length`、`dst-principal-point` |

---

## 使用注意

- `nvstreammux` 的 `batch-size` 必須為校正面數量的倍數
- 需對應設定 `num-surfaces-per-frame`

---

## 相關筆記

- [[DS800-PG-Gst-nvvideoconvert]] — 色彩格式轉換（通常在 nvdewarper 之後）
- [[DS800-PG-Gst-nvstreammux]] — 串流多工插件
