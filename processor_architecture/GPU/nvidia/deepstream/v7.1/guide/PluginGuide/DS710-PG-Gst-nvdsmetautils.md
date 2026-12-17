---
title: DeepStream 7.1 Gst-nvdsmetautils 插件（nvdsmetainsert / nvdsmetaextract）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdsmetautils.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdsmetautils 內含 nvdsmetainsert / nvdsmetaextract：metadata 序列化與還原，支援 H.264 SEI 嵌入與影像 / 音訊 NvDsBatchMeta 傳遞。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdsmetautils
  - SEI
  - metadata
---

# DeepStream 7.1 Gst-nvdsmetautils 插件

## 一、功能概述

套件包含兩個插件，負責 metadata **序列化**與**反序列化**；皆提供 custom library hook，可替換序列化邏輯而不必另寫插件。

| 元件 | 作用 | 輸入 | 輸出 |
|------|------|------|------|
| `nvdsmetainsert` | 將 NvDsBatchMeta 或自訂 GstMeta 序列化並附加到 buffer | NVMM GstBuffer（批次影像 / 音訊） | 同 buffer（原地修改） |
| `nvdsmetaextract` | 反序列化並還原成 GstMeta 或 NvDsBatchMeta | NVMM GstBuffer（批次或非批次） | 同 buffer（原地修改） |

## 二、GObject 屬性

| 元件 | 屬性 | 預設 | 平台 |
|------|------|------|------|
| nvdsmetainsert | `serialize-lib` | null | dGPU |
| nvdsmetaextract | `deserialize-lib` | null | dGPU |

## 三、Custom Library 介面

| 函式 | 所屬 | 說明 |
|------|------|------|
| `serialize_data` | nvdsmetainsert | 輸入 GstBuffer，序列化 metadata，以 NvDsUserMeta 或 GstMeta 附加回同一 buffer |
| `deserialize_data` | nvdsmetaextract | 輸入 GstBuffer，反序列化 metadata，附加為 GstMeta 或更新既有 NvDsBatchMeta |

## 四、內建參考函式庫與用途

| 函式庫 | 用途 |
|--------|------|
| `libnvds_sei_serialization.so` | **H.264 SEI 嵌入**：編碼器把 metadata 寫入位元流的 SEI unregistered data；解碼端開啟 SEI 擷取後由 nvdsmetaextract 還原 |
| `libnvds_video_metadata_serialization.so` | 將 `NvDsFrameMeta`、`NvDsObjectMeta` 序列化為 NvDsUserMeta，下游重建（適合 RDMA 等傳輸） |
| `libnvds_audio_metadata_serialization.so` | `NvDsAudioFrameMeta` 的相同流程 |

## 五、範例管線

> 以下需 `export USE_NEW_NVSTREAMMUX=yes`。`CLEAR_NVDS_BATCH_META=yes` 只在**單一管線內示範來回轉換**時需要，實際傳輸不需要。

```
# SEI 寫入
decode → nvstreammux → nvdsvideotemplate → nvmultistreamtiler
       → nvdsmetainsert serialize-lib=libnvds_sei_serialization.so
       → nvv4l2h264enc → filesink

# SEI 讀取
filesrc → h264parse → nvv4l2decoder（extract-sei-type5-data=1）
        → nvdsmetaextract deserialize-lib=libnvds_sei_serialization.so → sink

# 影像 metadata 來回
decode → nvstreammux → nvinfer
       → nvdsmetainsert serialize-lib=libnvds_video_metadata_serialization.so
       → nvdsmetaextract deserialize-lib=libnvds_video_metadata_serialization.so
       → nvmultistreamtiler → nvdsosd → sink

# 音訊 metadata 來回
audio src → nvstreammux → nvinferaudio
          → nvdsmetainsert (audio lib) → nvdsmetaextract (audio lib) → fakesink
```

## 應用情境

- 推論結果**隨影像位元流一起送出**（SEI），接收端不需另開 metadata 通道
- 跨 process / 跨機器（RDMA）傳遞 DeepStream metadata

## 相關筆記

- [[DS710-PG-Gst-nvvideo4linux2]] — `extract-sei-type5-data`、`sei-uuid`
- [[DS800-PG-Gst-nvdsmetautils]] — DS 8.0 版本（可對照）
