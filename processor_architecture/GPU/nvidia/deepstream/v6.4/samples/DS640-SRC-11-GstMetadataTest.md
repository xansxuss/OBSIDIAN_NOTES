---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-gst-metadata-test
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-gst-metadata-test/deepstream_gst_metadata.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-gst-metadata-test 原始碼解析：gst_buffer_add_nvds_meta 在 nvstreammux 之前(decoder/h264parse)掛載自訂Metadata，並透過transform_func轉換成批次層級User Meta的完整機制。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - gst-metadata
  - NvDsUserMeta
---

# deepstream-gst-metadata-test 原始碼解析

> 檔案：`deepstream_gst_metadata.c`（約 542 行）。本篇解決一個特定問題：**`NvDsBatchMeta` 是由 `nvstreammux` 建立的，那麼位在 streammux「之前」的元件（如 `h264parse`、`nvv4l2decoder`）要怎麼附加自訂 Metadata，並讓它在 streammux 之後仍然可以被讀取？** 答案是 `gstnvdsmeta.h` 提供的 `gst_buffer_add_nvds_meta()` + 一組轉換函式（`gst_to_nvds_meta_transform_func`）。

相關筆記：[[DS640-SRC-04-Test4]]、[[DS640-SRC-09-ImageMetaTest]]、[[DS640-PG-01-MetaData]]

## 一、管線拓樸與資料流

```
filesrc → h264parse [附加 H264parseMeta] → nvv4l2decoder [附加 NvDecoderMeta] → nvstreammux → pgie [讀出兩種 Meta] → nvvideoconvert → nvdsosd → sink
```

三個探針分別掛在 `h264parse`、`decoder`、`pgie` 的 **src pad**：前兩個負責「製造」Metadata，第三個負責「消費」（此時已在 `nvstreammux` 之後，Metadata 已被自動轉換成批次層級的 `NvDsUserMeta`）。

## 二、程式碼功能分類

### 1. 自訂 Metadata 結構與四件組回呼函式（本篇核心樣板）

每種自訂 Metadata（`NvDecoderMeta`、`H264parseMeta`）都定義 **4 個函式**：copy_func、release_func、gst_to_nvds_meta_transform_func、gst_nvds_meta_release_func。這組「copy + release + transform + transform_release」的四函式樣板，是任何要在 `nvstreammux` 之前掛 Metadata 的插件都必須提供的介面。

### 2. `gst_buffer_add_nvds_meta`：在 streammux 之前掛 Metadata 到 GstBuffer

```c
NvDsMeta *meta = gst_buffer_add_nvds_meta (buf, h264parse_meta, NULL,
    h264parse_meta_copy_func, h264parse_meta_release_func);
meta->meta_type = (GstNvDsMetaType) NVDS_GST_META_BEFORE_DECODER_EXAMPLE;
meta->gst_to_nvds_meta_transform_func = h264parse_gst_to_nvds_meta_transform_func;
meta->gst_to_nvds_meta_release_func = h264parse_gst_nvds_meta_release_func;
```
`gst_buffer_add_nvds_meta()` 把 Metadata 掛在 **GstBuffer 層級**（`GstMeta` 機制），因為此時 `nvstreammux` 還沒執行，不存在批次 Metadata 結構。重點是額外設定的 `gst_to_nvds_meta_transform_func`——**`nvstreammux` 內部會自動偵測每個流經的 buffer 上掛的 `NvDsMeta`，並呼叫這個 transform 函式，把它轉成 `NvDsUserMeta` 掛進對應幀的 `frame_meta->frame_user_meta_list`**，這樣下游才能用標準的 `NvDsBatchMeta` API 讀到。

### 3. `nvdecoder_src_pad_buffer_probe`：示範假資料

真實場景中這些欄位應該來自解碼器實際回報的資訊（I/P/B 幀類型、解碼錯誤狀態），範例用取餘數的方式製造假資料，純粹示範掛載流程。

### 4. `nvinfer_src_pad_buffer_probe`：消費端——從 `frame_user_meta_list` 讀回兩種 Metadata

此探針掛在 `pgie` 的 src pad（`nvstreammux` **之後**），這裡讀到的已經是轉換過的 `NvDsUserMeta`，而非原始掛在 GstBuffer 上的 `NvDsMeta`——印證了 streammux 完成轉換的機制。

## 三、與其他範例的關係

- 這是理解「自訂 Metadata 跨 `nvstreammux` 邊界傳遞」機制最直接的範例，與 [[DS640-SRC-04-Test4]]/[[DS640-SRC-09-ImageMetaTest]] 的 User Meta 屬於 streammux **之後**才掛載的情況不同（不需要 transform_func）。
- 與 [[DS640-SRC-14-UserMetadataTest]] 構成一組對照（streammux 前 vs 後）。

## 相關筆記

- [[DS640-SRC-04-Test4]] / [[DS640-SRC-09-ImageMetaTest]] / [[DS640-SRC-14-UserMetadataTest]]
- [[DS640-PG-01-MetaData]]
