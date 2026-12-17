---
title: DeepStream 6.4 插件指南 - Gst-nvdspreprocess (Alpha)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdspreprocess.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdspreprocess(Alpha)可自訂前處理插件，依ROI分組處理、自訂張量準備函式，搭配nvinfer的input-tensor-meta模式。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdspreprocess
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdspreprocess (Alpha)

## 功能概述

`Gst-nvdspreprocess` 是一個**可自訂的前處理插件**，提供自訂函式庫介面讓每一路串流（或每組串流）可以有各自不同的前處理需求。插件可運作於 **PGIE 模式**（對整張畫面）或 **SGIE 模式**（對上游已偵測出的物件、在指定 ROI 內做二級推論前處理）。預設實作提供兩大功能：

1. **依預先定義的 ROI 分組處理**：同一群組內的 ROI 套用相同的前處理演算法（`process-on-roi` 群組鍵啟用）
2. **自訂張量準備函式**：透過自訂函式庫（`.so`）提供的張量準備函式，將已轉換好的 ROI/全畫面資料打包成張量；預設實作提供從已轉換的 ROI/全畫面準備原始張量的功能

## 輸入與輸出

- **輸入**：輸入視訊 Gst Buffer + `NvDsBatchMeta`
- **控制參數**：`config-file`（設定檔路徑）、`gpu-id`
- **輸出**：附加前處理後張量 metadata（`GstNvDsPreProcessBatchMeta`），供下游 [[DS640-PG-Gst-nvinfer]]（啟用 `input-tensor-meta` 屬性）或 [[DS640-PG-Gst-nvinferserver]] 直接消費，跳過各自內建的前處理步驟

## 主要設定檔鍵值（`[group-<id>]` 群組）

| 鍵值 | 說明 |
|---|---|
| `src-ids` | 此群組套用的來源串流 ID 清單 |
| `process-on-roi` | 啟用後僅對指定 ROI（而非整張畫面）做前處理 |
| `roi-params-src-<N>` | 格式 `left;top;width;height`，定義某來源串流的 ROI |
| `draw-roi` | 除錯用：在畫面上繪製 ROI 框線 |
| `custom-lib-path` | 自訂前處理函式庫 `.so` 檔路徑 |
| `custom-tensor-preparation-function` | 自訂函式庫中張量準備函式的名稱 |
| `network-input-shape` | 網路輸入張量形狀，格式 `batch;channel;height;width` |

## 使用方式（典型管線片段）

```
... ! nvstreammux ! nvdspreprocess config-file=config_preprocess.txt ! \
nvinfer config-file-path=config_infer_primary.txt input-tensor-meta=1 ! ...
```

需同時在 `Gst-nvinfer`（或 `nvinferserver`）設定 `input-tensor-meta=true`，讓推論插件直接讀取 `nvdspreprocess` 準備好的張量，而非自己再做一次前處理。

## 特性演進

| 特性 | 說明 | 首次支援版本 |
|---|---|---|
| 依串流/串流群組做 ROI 處理 | 同群組內的 ROI 套用相同演算法 | DS 6.0 |
| 全畫面/ROI 處理模式切換 | `process-on-roi` 鍵啟用 ROI 模式 | DS 6.0 |
| 自訂函式庫介面 | 自訂轉換與張量準備函式 | DS 6.0 |

> 註：此插件在 6.4 文件中仍標示為 **Alpha** 階段。

## 相關筆記

- [[DS640-PG-Gst-nvinfer]] — 需設定 `input-tensor-meta=1` 才能接收本插件輸出的張量 metadata
- [[DS640-PG-Gst-nvinferserver]] — 對應的 Triton 推論插件也支援 `input_tensor_from_meta`
- [[project-556-ai-alert]] — 使用者多路推論告警系統若需要針對畫面特定區域（如海面/港區ROI）做偵測，本插件的ROI分組機制是現成選項
