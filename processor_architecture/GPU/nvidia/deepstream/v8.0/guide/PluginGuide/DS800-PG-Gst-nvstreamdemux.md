---
title: "DeepStream 8.0 Plugin Guide — Gst-nvstreamdemux"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvstreamdemux.html
author:
published:
created: 2026-11-20
description: Gst-nvstreamdemux 批次解多工插件的功能、Pad 設計與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvstreamdemux
  - 解多工
---

## 功能概述

Gst-nvstreamdemux 是 `nvstreammux`（串流多工）的反向操作：將批次緩衝區（batched buffer）拆解成個別的單一來源緩衝區。

- **不複製影像資料**：直接建立新的 `GstBuffer`，使用原始影像記憶體的指標，零拷貝
- **輸入**：一個包含多幀的批次 `GstBuffer` + `NvDsBatchMeta`
- **輸出**：每路來源各一個 `GstBuffer`（非批次、單一來源）+ 該來源相關 metadata

---

## Pad 設計

| 類型 | 說明 |
|------|------|
| Sink pad | 一個：接收批次 buffer |
| Src pads | 動態（request pad）：每路來源建立一個 |

Src pad 命名格式：`src_%u`（`%u` 為來源索引，對應 `NvDsBatchMeta` 中的 `source_id`）

---

## 主要 Gst Properties

| 屬性 | 說明 | 預設值 |
|------|------|--------|
| `attach-sys-ts-as-ntp` | 將系統時間戳記附加為 NTP 時間戳記 | false |

---

## 使用方式

```bash
# 典型 pipeline 範例
gst-launch-1.0 -e \
  nvstreammux name=mux batch-size=2 width=1920 height=1080 ! \
  nvinfer config-file-path=/path/to/config.txt ! \
  nvstreamdemux name=demux \
  filesrc location=stream1.mp4 ! qtdemux ! h264parse ! nvv4l2decoder ! queue ! mux.sink_0 \
  filesrc location=stream2.mp4 ! qtdemux ! h264parse ! nvv4l2decoder ! queue ! mux.sink_1 \
  demux.src_0 ! nveglglessink \
  demux.src_1 ! nveglglessink
```

---

## 使用注意

- 連接 src pad 時，需使用 `gst_element_get_request_pad("src_%u")` 動態請求
- 若未連接某個 src pad，該路來源的 buffer 會被靜默丟棄
- DS 6.1 起支援 `GstMeta` 與 `NvDsMeta` 複製（與 nvstreammux 相同）
- `attach-sys-ts-as-ntp=TRUE` 時，會將所有 src pad 連到獨立的 sink 元件

---

## 相關筆記

- [[DS800-PG-Gst-nvstreammux]] — 串流多工插件（上游）
- [[DS800-PG-Gst-nvmultistreamtiler]] — 多串流拼接插件
