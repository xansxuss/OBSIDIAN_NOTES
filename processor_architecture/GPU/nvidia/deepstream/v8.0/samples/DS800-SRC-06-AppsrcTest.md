---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-appsrc-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-appsrc-test/deepstream_appsrc_test_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-appsrc-test 原始碼解析：以 GstAppSrc 手動餵入原始 YUV/RGBA frame、GstAppSink 取出 Metadata，tee 分流顯示與應用層處理。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - appsrc
  - appsink
  - GStreamer
---

# deepstream-appsrc-test 原始碼解析

> 檔案：`deepstream_appsrc_test_app.c`（約 530 行）。示範如何用 **`appsrc`**（應用程式推送資料進 GStreamer 管線）取代一般的 `filesrc`/`uridecodebin`，適合「影像來源不是標準容器格式，而是程式自己產生/讀取的原始 raw frame」的場景（例如自訂攝影機驅動、記憶體中的影像陣列）。

## 一、管線拓樸

```
appsrc → nvvideoconvert1 → capsfilter(NVMM) → nvstreammux → pgie → nvvideoconvert2 → nvdsosd → tee ──┬→ sink（顯示）
                                                                                                       └→ appsink（取回 Metadata，印出統計）
```

## 二、程式碼功能分類

### 1. `AppSrcData` 結構與 appsrc 的 need-data / enough-data 機制

```c
typedef struct _AppSrcData {
  GstElement *app_source;
  long frame_size;      // 一張 frame 的 byte 數（由 width*height*format 推算）
  FILE *file;           // raw 檔案指標
  gint appsrc_frame_num;
  guint fps;
  guint sourceid;       // GSource id，用來開關 idle handler
} AppSrcData;
```
`appsrc` 的資料推送採**拉力回壓（pull-based backpressure）**模式：
- `"need-data"` signal → `start_feed()` → 用 `g_idle_add(read_data, data)` 掛一個 **idle source**（GLib main loop 空閒時反覆呼叫）持續餵資料。
- `"enough-data"` signal → `stop_feed()` → `g_source_remove(data->sourceid)` 移除 idle handler，暫停餵料，避免 appsrc 內部佇列無限堆積。
- 這一組 need-data/enough-data + idle-source 是 appsrc 應用的標準樣板，`sourceid` 歸零防止重複掛載同一個 idle source。

### 2. `read_data`：讀檔 → 封裝 GstBuffer → 設定自訂 PTS → push

```c
buffer = gst_buffer_new_allocate(NULL, data->frame_size, NULL);
gst_buffer_map(buffer, &map, GST_MAP_WRITE);
ret = fread(map.data, 1, data->frame_size, data->file);
map.size = ret;
gst_buffer_unmap(buffer, &map);
if (ret > 0) {
  GST_BUFFER_PTS(buffer) = gst_util_uint64_scale(data->appsrc_frame_num, GST_SECOND, data->fps);
  gst_app_src_push_buffer((GstAppSrc*)data->app_source, buffer);
} else if (ret == 0) {
  gst_app_src_end_of_stream((GstAppSrc*)data->app_source);  // 檔案讀完，送 EOS
}
```
`CUSTOM_PTS` 巨集控制是否手動計算 PTS（`frame_num × GST_SECOND / fps`，等間隔時間戳）；關閉時改用 `do-timestamp=TRUE` 讓 GStreamer 自動依系統時間戳記。手動 PTS 可保證輸出時間軸穩定，不受讀檔/CPU 排程抖動影響。

### 3. appsrc caps 與 capsfilter 的雙重格式宣告

```c
g_object_set(data.app_source, "caps",
    gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, format,
        "width", width, "height", height, "framerate", fps, NULL), NULL);
...
caps = gst_caps_new_simple("video/x-raw", "format", vidconv_format, NULL);
feature = gst_caps_features_new("memory:NVMM", NULL);
gst_caps_set_features(caps, 0, feature);
g_object_set(caps_filter, "caps", caps, NULL);
```
`appsrc` 的 caps 宣告「我送出的是系統記憶體（CPU）裡的 I420/NV12/RGBA raw 影像」；`nvvideoconvert1` 負責把這份 CPU 記憶體轉成 `"memory:NVMM"`（GPU 顯存格式），`caps_filter` 強制其輸出 caps 必須帶 NVMM feature，確保 `nvstreammux` 收到的是正確的 GPU buffer。

### 4. 新舊 `nvstreammux` 切換（環境變數開關）

```c
const gchar* new_mux_str = g_getenv("USE_NEW_NVSTREAMMUX");
gboolean use_new_mux = !g_strcmp0(new_mux_str, "yes");
if (!use_new_mux) {
  g_object_set(streammux, "width", width, "height", height, "batch-size", 1, "live-source", TRUE, ...);
} else {
  g_object_set(streammux, "batch-size", 1, "batched-push-timeout", ..., NULL);  // 新版 mux 不需手動指定 width/height
}
```
DeepStream 7.x 的新版 `nvstreammux`（Gst-nvstreammux2）可自動從上游 caps 推斷寬高，不再需要顯式設定，此處用環境變數 `USE_NEW_NVSTREAMMUX=yes` 做切換示範。

### 5. `tee` 雙輸出：顯示 + Metadata 擷取

```c
tee_source_pad1 = gst_element_request_pad_simple(tee, "src_0");  // → nvosd → sink（顯示）
tee_source_pad2 = gst_element_request_pad_simple(tee, "src_1");  // → appsink（取回資料）
```
`appsink` 設定 `emit-signals=TRUE` 搭配 `"new-sample"` signal 連到 `new_sample()`，用 `gst_app_sink_pull_sample()` 取出 `GstSample` → `GstBuffer` → `NvDsBatchMeta`，統計 vehicle/person 數並印出含 PTS 的除錯訊息，示範「應用程式如何從管線尾端主動把推論結果拉回自己的程式邏輯」而非只在 probe 裡處理。

### 6. Jetson WAR：`copy-hw=2`

```c
if (prop.integrated) {
  sink = gst_element_factory_make("nv3dsink", ...);
  g_object_set(nvvidconv1, "copy-hw", 2, NULL);  // Jetson cudaMemcopy 已知問題的暫時解法
}
```

## 三、與 CUDA 版本的差異

本篇用 **CPU 記憶體 + `nvvideoconvert` 轉換** 的方式餵資料，寫法簡單但多一次 host→device 拷貝；[[DS800-SRC-07-AppsrcCudaTest]] 則展示如何**直接餵 CUDA device memory**，略過這道轉換，詳見該篇。

## 相關筆記

- [[DS800-SRC-07-AppsrcCudaTest]]
- [[DS800-PG-Gst-nvstreammux]] / [[DS800-PG-Gst-nvvideoconvert]]
