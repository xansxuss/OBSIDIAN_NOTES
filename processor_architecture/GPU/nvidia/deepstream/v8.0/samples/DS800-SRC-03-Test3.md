---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-test3
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-test3/deepstream_test3_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-test3 原始碼解析：多路 URI 來源（uridecodebin/nvurisrcbin）動態 source bin、nvmultistreamtiler 拼接畫面、PERF_MODE 效能測試模式。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - GStreamer
  - multi-stream
  - test3
---

# deepstream-test3 原始碼解析

> 檔案：`deepstream_test3_app.c`（約 590 行）。示範 **多路、多種協定來源**（檔案 / RTSP / 任意 URI）的動態 source bin 建立，以及 `nvmultistreamtiler` 將多路畫面拼成單一 2D 網格輸出。

## 一、管線拓樸

```
source-bin-00 (uridecodebin/nvurisrcbin) ┐
source-bin-01                            ├→ nvstreammux → queue → pgie → queue → nvdslogger
source-bin-0N                            ┘     → nvmultistreamtiler → queue → nvvideoconvert
                                                → queue → nvdsosd → queue → sink
```

輸入可為任意數量 URI（命令列 `argv[1..N]`），或 YAML 的 `source-list` 群組；每路獨立包成一個 `source_bin`，再接到 `nvstreammux` 對應的 `sink_%u` pad。

## 二、程式碼功能分類

### 1. `create_source_bin`：動態來源 Bin（Ghost Pad 樣板）

```c
GstElement *create_source_bin (guint index, gchar * uri) {
  bin = gst_bin_new(bin_name);                       // "source-bin-00" 等
  uri_decode_bin = PERF_MODE
      ? gst_element_factory_make("nvurisrcbin", ...)  // 效能模式：NVIDIA 專用來源元件
      : gst_element_factory_make("uridecodebin", ...); // 一般模式：GStreamer 通用解碼 bin
  g_object_set(uri_decode_bin, "uri", uri, NULL);
  g_signal_connect(uri_decode_bin, "pad-added", cb_newpad, bin);
  g_signal_connect(uri_decode_bin, "child-added", decodebin_child_added, bin);
  gst_bin_add(bin, uri_decode_bin);
  gst_element_add_pad(bin, gst_ghost_pad_new_no_target("src", GST_PAD_SRC));
  return bin;
}
```
重點是 **Ghost Pad 技巧**：`uridecodebin`/`nvurisrcbin` 內部會依串流格式動態產生 pad（`pad-added` signal），建立當下無法預知；因此先用 `gst_ghost_pad_new_no_target()` 建立一個「尚未綁定目標」的虛擬 src pad 掛在外層 `bin` 上，等真正的 decoder src pad 出現後，才在 `cb_newpad` 回呼中用 `gst_ghost_pad_set_target()` 補上目標——這樣外部管線可以在 bin 建立當下就先連接這個 ghost pad，不必等待內部真正 pad 產生。

### 2. `cb_newpad`：只接受 NVIDIA 解碼輸出

```c
if (!strncmp(name, "video", 5)) {
  if (gst_caps_features_contains(features, GST_CAPS_FEATURES_NVMM)) {
    gst_ghost_pad_set_target(GST_GHOST_PAD(bin_ghost_pad), decoder_src_pad);
  } else {
    g_printerr("Error: Decodebin did not pick nvidia decoder plugin.\n");
  }
}
```
檢查 pad caps 是否帶有 `"memory:NVMM"` 這個 **GstCapsFeatures**，代表該 buffer 使用 NVIDIA 的 GPU 顯存格式（`NvBufSurface`），而非一般系統記憶體；只有 video 類型且走 NVMM 的 pad 才會被接上，確保後續 `nvstreammux` 收到的是 GPU 原生 buffer，避免額外的記憶體拷貝。

### 3. `decodebin_child_added`：遞迴監聽巢狀 decodebin

```c
if (g_strrstr(name, "decodebin") == name) {
  g_signal_connect(object, "child-added", decodebin_child_added, user_data); // 遞迴掛回呼
}
if (g_strrstr(name, "source") == name) {
  g_object_set(object, "drop-on-latency", true, NULL); // RTSP 來源延遲丟幀
}
```
`uridecodebin` 內部可能巢狀建立子 `decodebin`（例如容器格式先 demux 再逐層解碼），此回呼遞迴地對每個新建立的子元件掛上同一個 `child-added` signal，確保不管巢狀多深都能攔截到最終的 `rtspsrc`/`souphttpsrc` 等來源元件並設定 `drop-on-latency`（RTSP 串流延遲過高時丟棄緩衝，避免累積延遲）。

### 4. `PERF_MODE`：效能測試專用分支

```c
PERF_MODE = g_getenv("NVDS_TEST3_PERF_MODE") && !g_strcmp0(g_getenv("NVDS_TEST3_PERF_MODE"), "1");
```
由環境變數 `NVDS_TEST3_PERF_MODE=1` 開啟，影響三處：
1. `create_source_bin` 改用 `nvurisrcbin`（內建 GPU 解碼排程最佳化）並設定 `file-loop=TRUE`（檔案播完自動迴圈，持續測試）、`cudadec-memtype=0`。
2. `sink` 改為 `fakesink`（不實際渲染畫面，避免顯示開銷影響吞吐量量測）。
3. `nvstreammux` 的 `nvbuf-memory-type` 依 Jetson(`4`=NVBUF_MEM_SURFACE_ARRAY) / x86(`2`=NVBUF_MEM_CUDA_DEVICE) 設為對應最佳記憶體型別。

### 5. Tiler 排版計算

```c
tiler_rows = (guint) sqrt(num_sources);
tiler_columns = (guint) ceil(1.0 * num_sources / tiler_rows);
g_object_set(tiler, "rows", tiler_rows, "columns", tiler_columns, ...);
```
以來源數量的平方根取列數、無條件進位取欄數，自動湊出接近正方形的網格（例如 4 路 → 2×2；5 路 → 2×3）。

### 6. `tiler_src_pad_buffer_probe`：探針位置的差異

本範例的 probe 掛在 **`pgie` 的 src pad**（而非 test1/test2 的 `nvosd` sink pad），也就是推論結果剛產生、尚未經過 tracker/tiler 處理時就統計數量並印出 `g_print`，純粹是示範「越早攔截 Metadata，看到的是越原始的偵測結果」，debug 用的疊字繪製程式碼整段用 `#if 0` 關閉保留。

### 7. `nvdslogger`

串在 `pgie` 之後、`tiler` 之前的 `nvdslogger` 元件是官方提供的效能量測插件，會定期印出 FPS 等統計資訊，純粹掛載不需額外設定。

## 三、與其他範例的關係

- 多路來源 + Ghost Pad 樣板是 `deepstream-app`（見 [[DS800-SA-03-deepstream-app]]）內部大量使用的核心技巧的簡化版。
- `PERF_MODE` 的 `nvurisrcbin`／`nvbuf-memory-type` 設定可對照 [[DS800-PG-Gst-nvurisrcbin]]、[[DS800-PG-Gst-nvstreammux]]。

## 相關筆記

- [[DS800-SRC-02-Test2]] / [[DS800-SA-03-deepstream-app]]
- [[DS800-PG-Gst-nvmultistreamtiler]] / [[DS800-PG-Gst-nvurisrcbin]] / [[DS800-PG-Gst-nvstreammux]]
