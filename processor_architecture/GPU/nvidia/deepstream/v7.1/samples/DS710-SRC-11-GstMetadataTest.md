---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-gst-metadata-test
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-gst-metadata-test/deepstream_gst_metadata.c
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-gst-metadata-test 原始碼解析：gst_buffer_add_nvds_meta 在 nvstreammux 之前（decoder/h264parse）掛載自訂 Metadata，並透過 transform_func 轉換成批次層級 User Meta 的完整機制。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - gst-metadata
  - NvDsUserMeta
---

# deepstream-gst-metadata-test 原始碼解析

> 檔案：`deepstream_gst_metadata.c`（約 542 行）。本篇解決一個特定問題：**`NvDsBatchMeta` 是由 `nvstreammux` 建立的，那麼位在 streammux「之前」的元件（如 `h264parse`、`nvv4l2decoder`）要怎麼附加自訂 Metadata，並讓它在 streammux 之後仍然可以被讀取？** 答案是 `gstnvdsmeta.h` 提供的 `gst_buffer_add_nvds_meta()` + 一組轉換函式（`gst_to_nvds_meta_transform_func`）。

## 一、管線拓樸與資料流

```
filesrc → h264parse [附加 H264parseMeta] → nvv4l2decoder [附加 NvDecoderMeta] → nvstreammux → pgie [讀出兩種 Meta] → nvvideoconvert → nvdsosd → sink
```

三個探針分別掛在 `h264parse`、`decoder`、`pgie` 的 **src pad**：前兩個負責「製造」Metadata，第三個負責「消費」（此時已在 `nvstreammux` 之後，Metadata 已被自動轉換成批次層級的 `NvDsUserMeta`）。

## 二、程式碼功能分類

### 1. 自訂 Metadata 結構與四件組回呼函式（本篇核心樣板）

每種自訂 Metadata（`NvDecoderMeta`、`H264parseMeta`）都定義 **4 個函式**：

```c
typedef struct _NvDecoderMeta { guint frame_type; guint frame_num; gboolean dec_err; } NvDecoderMeta;

static gpointer decoder_meta_copy_func(gpointer data, gpointer user_data) {
  // 深拷貝：g_malloc0 一塊新記憶體，memcpy 整個結構（此結構無指標欄位，直接整塊拷貝即可）
}
static void decoder_meta_release_func(gpointer data, gpointer user_data) {
  // g_free 釋放
}
static gpointer decoder_gst_to_nvds_meta_transform_func(gpointer data, gpointer user_data) {
  // 把 NvDsUserMeta->user_meta_data（型別為 NvDecoderMeta*）再呼叫一次 copy_func，
  // 轉成「nvds 層級」的 User Meta 內容
}
static void decoder_gst_nvds_meta_release_func(gpointer data, gpointer user_data) {
  // 釋放上面 transform 產生的 nvds 層級 Metadata
}
```
`H264parseMeta` 也是一模一樣的四件組（`h264parse_meta_copy_func`/`release_func`/`gst_to_nvds_meta_transform_func`/`gst_nvds_meta_release_func`）。這組「copy + release + transform + transform_release」的四函式樣板，是任何要在 `nvstreammux` 之前掛 Metadata 的插件都必須提供的介面。

### 2. `gst_buffer_add_nvds_meta`：在 streammux 之前掛 Metadata 到 GstBuffer

```c
static GstPadProbeReturn h264parse_src_pad_buffer_probe (GstPad *pad, GstPadProbeInfo *info, gpointer u_data) {
  H264parseMeta *h264parse_meta = g_malloc0(sizeof(H264parseMeta));
  h264parse_meta->parser_frame_num = parsed_frame_number++;

  NvDsMeta *meta = gst_buffer_add_nvds_meta (buf, h264parse_meta, NULL,
      h264parse_meta_copy_func, h264parse_meta_release_func);
  meta->meta_type = (GstNvDsMetaType) NVDS_GST_META_BEFORE_DECODER_EXAMPLE;  // 自訂 meta type id
  meta->gst_to_nvds_meta_transform_func = h264parse_gst_to_nvds_meta_transform_func;
  meta->gst_to_nvds_meta_release_func = h264parse_gst_nvds_meta_release_func;
  return GST_PAD_PROBE_OK;
}
```
`gst_buffer_add_nvds_meta()` 把 Metadata 掛在 **GstBuffer 層級**（`GstMeta` 機制，GStreamer 原生，不依賴 `NvDsBatchMeta`），因為此時 `nvstreammux` 還沒執行，不存在批次 Metadata 結構。重點是額外設定的 `meta->gst_to_nvds_meta_transform_func` 與 `..._release_func`——**`nvstreammux` 內部會自動偵測每個流經的 buffer 上掛的 `NvDsMeta`，並呼叫這個 transform 函式，把它轉成 `NvDsUserMeta` 掛進對應幀的 `frame_meta->frame_user_meta_list`**，這樣下游（`pgie` 之後）才能用標準的 `NvDsBatchMeta` API 讀到。

`NVDS_DECODER_GST_META_EXAMPLE`/`NVDS_GST_META_BEFORE_DECODER_EXAMPLE` 兩個自訂 meta type id 透過 `nvds_get_user_meta_type("NVIDIA.DECODER.GST_USER_META")` 這類字串註冊取得，確保 id 不與其他插件衝突。

### 3. `nvdecoder_src_pad_buffer_probe`：示範假資料（dummy metadata）

```c
decoder_meta->frame_type = (frame_number % 3);
decoder_meta->frame_num = frame_number++;
decoder_meta->dec_err = ((frame_number % 4) / 3);
```
真實場景中這些欄位應該來自解碼器實際回報的資訊（I/P/B 幀類型、解碼錯誤狀態），範例用取餘數的方式製造假資料，純粹示範掛載流程。

### 4. `nvinfer_src_pad_buffer_probe`：消費端——從 `frame_user_meta_list` 讀回兩種 Metadata

```c
for (l_user_meta = frame_meta->frame_user_meta_list; ...) {
  user_meta = (NvDsUserMeta *)(l_user_meta->data);
  if (user_meta->base_meta.meta_type == NVDS_DECODER_GST_META_EXAMPLE) {
    decoder_meta = (NvDecoderMeta *) user_meta->user_meta_data;
    g_print("Dec Meta retrieved ... frame_num = %d\n", decoder_meta->frame_num);
  }
  if (user_meta->base_meta.meta_type == NVDS_GST_META_BEFORE_DECODER_EXAMPLE) {
    h264parse_meta = (H264parseMeta *) user_meta->user_meta_data;
    g_print("Parser Meta retrieved ... frame_num = %d\n", h264parse_meta->parser_frame_num);
  }
}
```
此探針掛在 `pgie` 的 src pad（`nvstreammux` **之後**），這裡讀到的已經是轉換過的 `NvDsUserMeta`（在 `frame_meta->frame_user_meta_list` 裡），而非原始掛在 GstBuffer 上的 `NvDsMeta`——印證了 streammux 完成轉換的機制。

## 三、與其他範例的關係

- 這是理解「自訂 Metadata 跨 `nvstreammux` 邊界傳遞」機制最直接的範例，與 [[DS710-SRC-04-Test4]]/[[DS710-SRC-09-ImageMetaTest]] 的 User Meta（`NVDS_EVENT_MSG_META`/`NVDS_CROP_IMAGE_META`）屬於 streammux **之後**才掛載的情況不同（不需要 transform_func，因為當下已存在 `NvDsBatchMeta`）。

## 相關筆記

- [[DS710-SRC-04-Test4]] / [[DS710-SRC-09-ImageMetaTest]]
- [[DS710-PG-01-MetaData]]
