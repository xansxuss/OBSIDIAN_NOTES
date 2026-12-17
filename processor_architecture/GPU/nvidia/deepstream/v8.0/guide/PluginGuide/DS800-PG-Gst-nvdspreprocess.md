---
title: "DeepStream 8.0 Plugin Guide — Gst-nvdspreprocess"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdspreprocess.html
author:
published:
created: 2026-11-20
description: Gst-nvdspreprocess 自訂前處理插件的 ROI 設定、自訂函式庫介面與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvdspreprocess
  - 前處理
  - ROI
---

## 功能概述

Gst-nvdspreprocess 是可自訂的前處理插件，允許對每路串流分別設定前處理需求（例如 ROI），並將前處理後的張量透過 metadata 傳給下游推論插件。

**預設功能：**
1. 依網路需求對設定好的 ROI 進行縮放與格式轉換
2. 將縮放後的 ROI 組成原始張量（raw tensor），透過 user metadata 傳給下游

---

## 運作模式

| 模式 | `process-on-frame` | 說明 |
|------|-------------------|------|
| **PGIE（主推論）** | 1 | 處理整個畫面或 ROI |
| **SGIE（次推論）** | 0 | 處理前級偵測到的物件 |

**輸入**：Gst buffer + NvDsBatchMeta
**輸出**：Gst buffer + NvDsBatchMeta + `NvDsPreProcessBatchMeta`（批次層級 user metadata）

---

## ROI 設定（`[group-<id>]`）

| 參數 | 說明 |
|------|------|
| `src-ids` | 此群組套用的來源 ID（分號分隔） |
| `process-on-roi` | 啟用時處理 ROI；否則處理整個畫面（需同時啟用 `process-on-frame`） |
| `roi-params-src-<id>` | 指定來源的 ROI（`left;top;width;height`，可設定多組） |
| `operate-on-class-ids` | 只處理指定 class-id 的物件（SGIE 模式） |
| `process-on-all-objects` | 處理所有物件或只處理 ROI 內的物件（SGIE 模式） |
| `input-object-min/max-width/height` | 限制要處理的物件尺寸範圍 |
| `draw-roi` / `roi-color` | 是否在畫面上繪製 ROI 及顏色（R;G;B;A） |

---

## 自訂前處理函式庫

提供兩個可替換介面：

| 介面 | 說明 |
|------|------|
| `custom_transform` | 自訂各群組的縮放與色彩轉換（預設依設定檔 ROI 轉換） |
| `custom_tensor_function` | 自訂張量準備方式（預設從已轉換 ROI 建立原始張量） |

```
custom-lib-path = /path/to/custom_preprocess.so
custom-tensor-preparation-function = CustomTensorPreparation
```

**群組層級**：`custom-input-transformation-function`（各群組的自訂轉換函式名稱）

預設函式庫 `nvdspreprocess_lib` 支援 2D 卷積模型的 NCHW / NHWC 張量格式。`[user-configs]` 區段的鍵值以 string map 傳給自訂函式庫自行解析。

---

## 主要 `[property]` 設定

| 類別 | 參數 |
|------|------|
| 基本控制 | `enable`、`unique-id`、`gpu-id`（僅 dGPU）、`process-on-frame` |
| 推論對象 | `target-unique-ids`、`operate-on-gie-id`（SGIE 模式） |
| 網路輸入 | `network-input-order`（0 NCHW、1 NHWC、2 CUSTOM）、`network-input-shape`、`network-color-format`（0 RGB、1 BGR、2 GRAY）、`tensor-data-type`、`tensor-name` |
| 縮放 | `processing-width`、`processing-height`、`maintain-aspect-ratio`、`symmetric-padding`、`scaling-filter`、`scaling-pool-compute-hw`、`scaling-pool-memory-type` |
| 緩衝池 | `scaling-buf-pool-size`、`tensor-buf-pool-size` |
| 自訂庫 | `custom-lib-path`、`custom-tensor-preparation-function` |

---

## Gst Properties

| 屬性 | 說明 |
|------|------|
| `config-file` | 設定檔路徑 |
| `unique-id` | 此插件的唯一 ID |
| `gpu-id` | 指定 GPU（僅 dGPU） |
| `enable` | 啟用 / 停用插件 |
| `process-on-frame` | 1 PGIE 模式 / 0 SGIE 模式 |
| `target-unique-ids` | 要前處理的 GIE unique-id 清單 |
| `operate-on-gie-id` | SGIE 模式下操作的上游 GIE ID |

---

## `[user-configs]` 預設函式庫常用參數

| 參數 | 說明 |
|------|------|
| `pixel-normalization-factor` | 像素縮放係數 |
| `offsets` | 各色彩通道要減去的平均值（乘上 normalization factor） |
| `mean-file` | PPM 格式的平均值檔路徑 |

---

## 相關筆記

- [[DS800-PG-Gst-nvinfer]] — 推論插件（接收前處理張量）
- [[DS800-PG-Gst-nvinferserver]] — Triton 推論插件
