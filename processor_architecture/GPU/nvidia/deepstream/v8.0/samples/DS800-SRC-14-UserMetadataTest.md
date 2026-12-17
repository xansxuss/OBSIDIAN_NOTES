---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-user-metadata-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-user-metadata-test/deepstream_user_metadata_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-user-metadata-test 原始碼解析：nvds_acquire_user_meta_from_pool 在 streammux 之後掛載 frame 層級 User Meta 的標準四步驟樣板
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - NvDsUserMeta
---

# deepstream-user-metadata-test 原始碼解析

> 檔案：`deepstream_user_metadata_app.c`（約 412 行）。與 [[DS800-SRC-11-GstMetadataTest]] 是一組對照：本篇示範的是 **`nvstreammux` 之後**（`NvDsBatchMeta` 已存在時）如何掛載自訂 User Meta，流程比 streammux 之前簡單得多——不需要 `transform_func` 這一層轉換。

## 一、管線拓樸

```
filesrc → h264parse → nvv4l2decoder → nvstreammux → pgie(探針1:掛載) → nvvideoconvert → nvdsosd(探針2:讀取) → sink
```

兩個探針都掛在 `nvstreammux` **之後**的元件上（`pgie` 的 src pad、`nvdsosd` 的 sink pad），這是與 [[DS800-SRC-11-GstMetadataTest]] 最關鍵的拓樸差異。

## 二、程式碼功能分類

### 1. 掛載端：`nvinfer_src_pad_buffer_probe`——標準 4 參數樣板

```c
user_meta = nvds_acquire_user_meta_from_pool(batch_meta);
user_meta->user_meta_data = (void *)set_metadata_ptr();                               // ① 資料指標
user_meta->base_meta.meta_type = NVDS_USER_FRAME_META_EXAMPLE;                         // ② 自訂 type id
user_meta->base_meta.copy_func = (NvDsMetaCopyFunc)copy_user_meta;                     // ③ 拷貝函式
user_meta->base_meta.release_func = (NvDsMetaReleaseFunc)release_user_meta;            // ④ 釋放函式
nvds_add_user_meta_to_frame(frame_meta, user_meta);
```
重點是從 `nvds_acquire_user_meta_from_pool()`（而非 [[DS800-SRC-11-GstMetadataTest]] 用的 `gst_buffer_add_nvds_meta()`）取得 `NvDsUserMeta`，因為此時 `NvDsBatchMeta`／`frame_meta` 已經存在（`streammux` 已執行完畢），可以直接把 User Meta 掛進 `frame_meta->frame_user_meta_list`，**不需要** `gst_to_nvds_meta_transform_func` 這組轉換介面。

### 2. 資料本體：16 個隨機整數陣列

```c
#define USER_ARRAY_SIZE 16
gchar *user_metadata = (gchar*)g_malloc0(USER_ARRAY_SIZE);
for(i = 0; i < USER_ARRAY_SIZE; i++)
  user_metadata[i] = rand() % 255;
```
`copy_user_meta`／`release_user_meta` 對應 `g_malloc0`＋`memcpy` 深拷貝、`g_free` 釋放，是最小可行的 User Meta 資料生命週期管理範例（無巢狀指標，直接整塊拷貝）。

### 3. 讀取端：`osd_sink_pad_buffer_probe`——遍歷 `frame_user_meta_list`

```c
for (l_user_meta = frame_meta->frame_user_meta_list; ...) {
  user_meta = (NvDsUserMeta *) (l_user_meta->data);
  if (user_meta->base_meta.meta_type == NVDS_USER_FRAME_META_EXAMPLE) {
    user_meta_data = (gchar *) user_meta->user_meta_data;
    for (i = 0; i < USER_ARRAY_SIZE; i++) g_print(...);
  }
}
```
依 `meta_type` 篩選出自己掛載的 User Meta（避免讀到其他插件掛的 Meta），這是讀取 frame 層級 User Meta 的標準寫法。README 註明：此探針印出的 16 個整數應與掛載端印出的完全一致，可作為驗證 copy/release 機制正確性的依據。

## 三、與 [[DS800-SRC-11-GstMetadataTest]] 的核心差異對照

| | streammux 之前（GstMetadataTest） | streammux 之後（本篇） |
|---|---|---|
| 掛載 API | `gst_buffer_add_nvds_meta()` | `nvds_acquire_user_meta_from_pool()` |
| 掛載層級 | `GstBuffer`（`GstMeta` 機制） | `NvDsFrameMeta->frame_user_meta_list` |
| 需要 transform_func | 需要（streammux 會自動轉換一次） | 不需要 |
| 回呼函式數量 | 4 個（copy/release/transform/transform_release） | 2 個（copy/release） |

## 相關筆記

- [[DS800-SRC-11-GstMetadataTest]]（streammux 之前掛載對照）
- [[DS800-SRC-01-Test1]]（pgie 四類偵測器基礎管線）
