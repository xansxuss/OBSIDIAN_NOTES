---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-image-decode-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-image-decode-test/deepstream_image_decode_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-image-decode-test 原始碼解析：以 jpegparse + nvv4l2decoder(mjpeg模式) 多路靜態 JPEG/MJPEG 圖片批次推論與 tiler 拼接。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - JPEG
  - image-decode
---

# deepstream-image-decode-test 原始碼解析

> 檔案：`deepstream_image_decode_app.c`（約 480 行）。示範如何把**靜態 JPEG 影像**（而非影片串流）當作 DeepStream 的輸入來源進行批次推論，管線結構與 [[DS800-SRC-03-Test3]] 高度相似，差異集中在 `create_source_bin` 的解碼鏈選型。

## 一、管線拓樸

```
source-bin-00 (filesrc/multifilesrc → jpegparse → nvv4l2decoder) ┐
source-bin-0N                                                    ├→ nvstreammux → nvvideoconvert → pgie
                                                                  ┘   → nvmultistreamtiler → nvvideoconvert → nvdsosd → sink
```

## 二、程式碼功能分類

### 1. `create_source_bin`：JPEG 專用解碼鏈（非 `uridecodebin`）

```c
if (strstr(uri, "%d")) {
  source = gst_element_factory_make("multifilesrc", "source"); // 支援 "img_%d.jpg" 這種序號萬用字元
  multi_file_src = TRUE;
} else {
  source = gst_element_factory_make("filesrc", "source");
}
jpegparser = gst_element_factory_make("jpegparse", "jpeg-parser");
decoder = gst_element_factory_make("nvv4l2decoder", "nvv4l2-decoder");

const char *dot = strrchr(uri, '.');
if (!strcmp(dot+1,"mjpeg") || !strcmp(dot+1,"mjpg") || !strcmp(dot+1,"mp4") || multi_file_src) {
  if (prop.integrated) {
    g_object_set(decoder, "mjpeg", 1, NULL);   // 告知解碼器輸入是 Motion-JPEG 串流而非單張靜態圖
  }
}
```
與一般影片來源不同，這裡固定使用 `jpegparse`（JPEG bitstream 解析，而非 `h264parse`）接 `nvv4l2decoder`（同一顆硬體解碼器晶片同時支援 H.264/H.265/JPEG 解碼，只是輸入格式不同）。`multifilesrc` 可讀取一整組依序編號的圖檔（例如 `cam1_%d.jpg`），適合「資料夾裡一堆靜態圖片」的場景；`decoder` 的 `"mjpeg"` 屬性只在判斷副檔名為 mjpeg/mjpg/mp4 或使用 multifilesrc 時才設定（純 `.jpg` 單張圖片不需要）。

### 2. Ghost Pad 建立方式與 test3 的差異

本範例 `create_source_bin` 在**建立當下就直接**用 `gst_element_get_static_pad(decoder, "src")` 取得 decoder 的 src pad 並 `gst_ghost_pad_set_target()`（因為 `jpegparse`/`nvv4l2decoder` 是靜態 pad，一建立就存在），**不需要** [[DS800-SRC-03-Test3]] 那種「先建立無目標 ghost pad，等 `pad-added` signal 才補上目標」的流程——因為 JPEG 解碼鏈都是靜態拓樸，沒有 `uridecodebin` 那種依內容動態決定 demux/decoder 組合的不確定性。

### 3. `tiler_src_pad_buffer_probe`：與 test3 完全相同的統計探針

掛在 `pgie` 的 src pad，統計 vehicle/person 數量並印出，疊字繪製程式碼同樣用 `#if 0` 關閉保留（純粹示範如何從 Metadata 取資料，不含 OSD 渲染）。

### 4. 新舊 `nvstreammux` 切換（與多個範例共用的樣板）

同 [[DS800-SRC-06-AppsrcTest]]，用環境變數 `USE_NEW_NVSTREAMMUX` 切換是否手動指定 `width`/`height`。

### 5. `nvinfer`/`nvinferserver` 雙模式與批次大小覆寫

與其他範例相同的樣板：依 `-t inferserver` 參數切換推論元件類型；載入設定檔後讀回 `batch-size` 若與實際來源數不符就印警告並覆寫。

## 三、與其他範例的關係

- 管線骨架（多路來源 + streammux + tiler）與 [[DS800-SRC-03-Test3]] 幾乎一致，差異僅在來源端的 `jpegparse` vs `uridecodebin`。
- 物件/畫面裁切 JPEG 編碼（`NvDsObjEncCtx`）的更完整示範見 [[DS800-SRC-09-ImageMetaTest]]。

## 相關筆記

- [[DS800-SRC-03-Test3]] / [[DS800-SRC-09-ImageMetaTest]]
- [[DS800-PG-Gst-nvmultistreamtiler]]
