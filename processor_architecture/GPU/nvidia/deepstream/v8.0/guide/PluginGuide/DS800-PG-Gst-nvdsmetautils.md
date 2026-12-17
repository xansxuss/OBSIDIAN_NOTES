---
title: "DeepStream 8.0 Plugin Guide — Gst-nvdsmetautils"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsmetautils.html
author:
published:
created: 2026-11-20
description: Gst-nvdsmetautils 包含 nvdsmetainsert 與 nvdsmetaextract 兩個 metadata 序列化/反序列化插件
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvdsmetautils
  - nvdsmetainsert
  - nvdsmetaextract
  - metadata
  - SEI
---

## 功能概述

`gst-nvdsmetautils` 套件包含兩個互補的插件，用於在 pipeline 中序列化與反序列化 DeepStream metadata：

| 插件 | 功能 |
|------|------|
| `nvdsmetainsert` | 序列化 NvDsBatchMeta，嵌入 H.264/H.265 SEI（unregistered user data）位元流 |
| `nvdsmetaextract` | 從含 SEI 的位元流中解析 metadata，還原為 NvDsBatchMeta 或 gst meta |

DS 6.1 起正式提供。

---

## Gst-nvdsmetainsert

### 運作方式

1. 接收含 `NvDsBatchMeta` 的 NVMM Gst Buffer
2. 呼叫自訂序列化函式庫的 `serialize_data(GstBuffer*)` 序列化 metadata
3. 將序列化後的資料以 `NvDsUserMeta` / gst meta 附加至同一 buffer
4. 下游 nvenc 編碼器將此 metadata 嵌入位元流的 SEI unregistered 欄位

### Gst Properties

| 屬性 | 說明 | 預設值 |
|------|------|--------|
| `serialize-lib` | 序列化函式庫路徑 | null（dGPU） |

---

## Gst-nvdsmetaextract

### 運作方式

1. 接收含 SEI metadata 的 NVMM Gst Buffer
2. 呼叫自訂反序列化函式庫的 `deserialize_data(GstBuffer*)` 解析 metadata
3. 還原為 gst meta 或更新既有 `NvDsBatchMeta`

### Gst Properties

| 屬性 | 說明 | 預設值 |
|------|------|--------|
| `deserialize-lib` | 反序列化函式庫路徑 | null（dGPU） |

---

## 典型使用場景

### 場景一：錄影並保留 metadata

```
nvstreammux → nvinfer → nvdsmetainsert serialize-lib=libnvds_video_metadata_serialization.so \
→ nvv4l2h264enc → qtmux → filesink
```

### 場景二：播放時還原 metadata

```
filesrc → qtdemux → h264parse → nvdsmetaextract deserialize-lib=libnvds_video_metadata_serialization.so \
→ nvdsosd → nveglglessink
```

### 音訊 metadata 序列化

```
nvstreammux → nvdsmetainsert serialize-lib=libnvds_audio_metadata_serialization.so \
→ nvstreamdemux → audioconvert → avenc_aac → qtmux → filesink
```

---

## 使用注意

- `serialize-lib` 與 `deserialize-lib` 均須自行實作（DS SDK 提供 reference implementation）
- DS 8.0 新增 `Gst-nvdsmetamux` 插件（與 nvdsmetautils 為不同插件）：合併多個 sink pad 的 `NvDsBatchMeta`，依 PTS 同步影像，可篩選 source/model ID

---

## 相關筆記

- [[DS800-PG-Gst-nvstreamdemux]] — 批次解多工（搭配音訊 metadata 錄製）
- [[DS800-PG-Gst-nvinfer]] — 推論插件（產生要序列化的 metadata）
