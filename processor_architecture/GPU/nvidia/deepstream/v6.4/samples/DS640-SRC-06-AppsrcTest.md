---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-appsrc-test
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-appsrc-test/deepstream_appsrc_test_app.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-appsrc-test 原始碼解析：以 GstAppSrc 手動餵入原始 YUV/RGBA frame、GstAppSink 取出 Metadata，tee 分流顯示與應用層處理。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - appsrc
  - appsink
  - GStreamer
---

# deepstream-appsrc-test 原始碼解析

> 檔案：`deepstream_appsrc_test_app.c`（約 530 行）。示範如何用 **`appsrc`**（應用程式推送資料進 GStreamer 管線）取代一般的 `filesrc`/`uridecodebin`，適合「影像來源不是標準容器格式，而是程式自己產生/讀取的原始 raw frame」的場景。

相關筆記：[[DS640-SRC-07-AppsrcCudaTest]]、[[DS640-PG-Gst-nvstreammux]]、[[DS640-PG-Gst-nvvideoconvert]]

## 一、管線拓樸

```
appsrc → nvvideoconvert1 → capsfilter(NVMM) → nvstreammux → pgie → nvvideoconvert2 → nvdsosd → tee ──┬→ sink（顯示）
                                                                                                       └→ appsink（取回 Metadata，印出統計）
```

## 二、程式碼功能分類

### 1. `AppSrcData` 結構與 appsrc 的 need-data / enough-data 機制

`appsrc` 的資料推送採**拉力回壓（pull-based backpressure）**模式：
- `"need-data"` signal → `start_feed()` → 用 `g_idle_add(read_data, data)` 掛一個 **idle source** 持續餵資料。
- `"enough-data"` signal → `stop_feed()` → `g_source_remove(data->sourceid)` 移除 idle handler，避免 appsrc 內部佇列無限堆積。

### 2. `read_data`：讀檔 → 封裝 GstBuffer → 設定自訂 PTS → push

```c
buffer = gst_buffer_new_allocate(NULL, data->frame_size, NULL);
gst_buffer_map(buffer, &map, GST_MAP_WRITE);
ret = fread(map.data, 1, data->frame_size, data->file);
...
GST_BUFFER_PTS(buffer) = gst_util_uint64_scale(data->appsrc_frame_num, GST_SECOND, data->fps);
gst_app_src_push_buffer((GstAppSrc*)data->app_source, buffer);
```
`CUSTOM_PTS` 巨集控制是否手動計算 PTS（等間隔時間戳），關閉時改用 `do-timestamp=TRUE`。

### 3. appsrc caps 與 capsfilter 的雙重格式宣告

`appsrc` 的 caps 宣告「我送出的是系統記憶體裡的 I420/NV12/RGBA raw 影像」；`nvvideoconvert1` 負責轉成 `"memory:NVMM"`（GPU 顯存格式），`capsfilter` 強制其輸出 caps 必須帶 NVMM feature。

### 4. 新舊 `nvstreammux` 切換（環境變數開關）

```c
const gchar* new_mux_str = g_getenv("USE_NEW_NVSTREAMMUX");
gboolean use_new_mux = !g_strcmp0(new_mux_str, "yes");
```
6.4 的新版 `nvstreammux`（Gst-nvstreammux2）可自動從上游 caps 推斷寬高，此處用環境變數做切換示範。

### 5. `tee` 雙輸出：顯示 + Metadata 擷取

`appsink` 設定 `emit-signals=TRUE` 搭配 `"new-sample"` signal，用 `gst_app_sink_pull_sample()` 取出 `NvDsBatchMeta`，統計 vehicle/person 數，示範「應用程式如何從管線尾端主動把推論結果拉回自己的程式邏輯」。

### 6. Jetson WAR：`copy-hw=2`

Jetson 上 `cudaMemcopy` 已知問題的暫時解法，設在 `nvvidconv1`。

## 三、與 CUDA 版本的差異

本篇用 **CPU 記憶體 + `nvvideoconvert` 轉換** 的方式餵資料；[[DS640-SRC-07-AppsrcCudaTest]] 則展示如何**直接餵 CUDA device memory**，略過這道轉換。

## 相關筆記

- [[DS640-SRC-07-AppsrcCudaTest]]
- [[DS640-PG-Gst-nvstreammux]] / [[DS640-PG-Gst-nvvideoconvert]]
