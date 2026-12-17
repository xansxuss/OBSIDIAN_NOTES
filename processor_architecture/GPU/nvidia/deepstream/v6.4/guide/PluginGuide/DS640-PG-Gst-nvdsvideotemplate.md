---
title: DeepStream 6.4 插件指南 - Gst-nvdsvideotemplate
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsvideotemplate.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdsvideotemplate自訂影像處理插件範本，透過customlib掛載自訂演算法，同步/非同步buffer處理模式。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsvideotemplate
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdsvideotemplate

## 功能概述

`Gst-nvdsvideotemplate` 是一個**範本插件**（開源，OSS），提供**自訂函式庫掛載介面**，讓開發者無需從零實作一個全新的 GStreamer 插件，就能對**單一或批次畫面**套用自訂演算法/轉換邏輯。支援 NV12 與 RGBA 輸入；插件接受批次化的 NVMM（硬體）或 RAW（軟體）buffer，輸出批次化的 NVMM 硬體 buffer。

## 核心自訂函式庫介面

| 介面函式 | 說明 |
|---|---|
| `SetInitParams` | 依協商好的 caps 建立對應解析度的輸出緩衝池 |
| `HandleEvent` | 處理標準 GStreamer 事件及自訂事件（如 PAD_ADDED/PAD_DELETED） |
| `GetCompatibleCaps` | 回傳要設定在插件 SINK/SRC pad 上的固定化 caps |
| `SetProperty` | 設定自訂函式庫使用的屬性 |

## 同步/非同步處理模式

- **Buffer_Ok**：由插件本身負責把 buffer 推送到下游
- **Buffer_Async**：由自訂函式庫自行負責把 buffer 推送到下游（適合需要非同步處理的演算法）
- `Buffer_Error`、`Buffer_Drop` 兩種狀態在當時版本**尚未實作**

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `customlib-name` | 自訂函式庫 `.so` 名稱 |
| `gpu-id` | 運算所用 GPU 裝置 |
| `customlib-props` | 自訂函式庫屬性，格式 `key:value` 字串，可多次設定（內部以向量維護） |

## 典型管線片段

```
nvinfer config-file-path=config_infer_primary.txt ! \
nvdsvideotemplate customlib-name="libcustom_impl.so" customlib-props="scale-factor:2.0" ! \
nvmultistreamtiler ! nvvideoconvert ! ...
```

## 相關筆記

- [[DS640-PG-Gst-nvdsaudiotemplate]] — 音訊版本的對應範本插件
