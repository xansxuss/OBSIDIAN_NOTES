---
title: "DeepStream 8.0 Plugin Guide — Gst-nvdsvideotemplate"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsvideotemplate.html
author:
published:
created: 2026-11-20
description: Gst-nvdsvideotemplate 自訂算法插件模板的自訂函式庫介面與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvdsvideotemplate
  - 自訂插件
  - 模板
---

## 功能概述

Gst-nvdsvideotemplate 是開源（OSS）的插件模板，提供自訂函式庫掛鉤（hook）介面，讓開發者不需要實作新的 GStreamer 插件，即可在批次影像處理管線中加入任意算法。

- **輸入**：批次 NVMM 硬體緩衝區（也支援 RAW SW 緩衝區）
- **輸出**：批次 NVMM 硬體緩衝區
- DS 5.1 起正式提供

---

## 自訂函式庫介面（`IDSCustomLibrary`）

開發者需實作以下純虛擬函式：

| 函式 | 說明 |
|------|------|
| `SetInitParams(DSCustom_CreateParams*)` | 傳入初始化參數（GstElement 範圍等） |
| `SetProperty(Property&)` | 接收插件設定的 customlib-props 鍵值 |
| `HandleEvent(GstEvent*)` | 處理 GStreamer 事件 |
| `QueryProperties()` | 回傳屬性查詢結果（char*） |
| `ProcessBuffer(GstBuffer*)` | 主要處理函式，傳入 GstBuffer |

### Buffer 回傳狀態

| 狀態 | 說明 |
|------|------|
| `Buffer_Ok` | 由插件負責將 buffer 推送至下游 |
| `Buffer_Async` | 由自訂函式庫自行負責推送 buffer |
| `Buffer_Error` / `Buffer_Drop` | 目前尚未實作 |

---

## 主要 Gst Properties

| 屬性 | 說明 | 預設值 | 平台 |
|------|------|--------|------|
| `gpu-id` | GPU 裝置 ID | 0 | dGPU |
| `customlib-name` | 自訂函式庫路徑 | null | dGPU |
| `customlib-props` | 自訂函式庫屬性（`key:value` 格式，可設定多次，內部維護 vector） | null | dGPU |
| `dummy-meta-insert` | 啟用 dummy metadata 插入（除錯用） | false | dGPU |
| `fill-dummy-batch-meta` | 填入 nvstreammux 送來的 dummy batch meta | false | dGPU |
| `config-file` | 設定檔路徑（優先於個別屬性） | — | dGPU |

---

## 範例 Pipeline

```bash
# 單路串流
gst-launch-1.0 filesrc location=sample.mp4 ! decodebin ! \
  nvstreammux name=mux batch-size=1 width=1920 height=1080 ! \
  nvdsvideotemplate customlib-name=libnvds_opticalflow_lib.so \
  customlib-props="schema-type:0" ! fakesink

# 多路串流
gst-launch-1.0 nvstreammux name=mux batch-size=4 width=1920 height=1080 ! \
  nvdsvideotemplate customlib-name=/path/to/custom.so \
  customlib-props="key1:val1" customlib-props="key2:val2" ! fakesink
```

---

## 使用注意

- 自訂函式庫必須繼承 `DSCustomLibraryBase`（base class 提供 buffer pool 建立、caps 處理抽象化）
- `customlib-props` 可設定多次，每次傳入一組 `key:value`，內部以 vector 維護
- 此插件為開源，可參考 DS SDK 附帶的 reference implementation 修改

---

## 相關筆記

- [[DS800-PG-Gst-nvdspreprocess]] — 前處理插件（同為可自訂函式庫的插件）
- [[DS800-PG-Gst-nvinfer]] — TensorRT 推論插件
