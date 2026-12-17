---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-test1
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-test1/deepstream_test1_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-test1 原始碼逐段解析：最簡單的單路 H.264 → 解碼 → 單一 PGIE 推論 → OSD 顯示管線，4 類別偵測計數。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - GStreamer
  - test1
---

# deepstream-test1 原始碼解析

> 檔案：`deepstream_test1_app.c`（約 345 行）。這是 DeepStream SDK 最基礎的範例，示範「單路影片 → 解碼 → 單一主推論（PGIE）→ OSD 繪製」的最小管線。

## 一、管線拓樸

```
filesrc → h264parse → nvv4l2decoder ┐
                                     ├→ nvstreammux → nvinfer(pgie) → nvvideoconvert → nvdsosd → sink
                                     ┘        (batch-size=1)
```

- 輸入只能是 **H.264 elementary stream**（`.h264`）或一份 YAML 設定檔（`.yml`/`.yaml`），兩種模式二選一，由副檔名判斷（`g_str_has_suffix`）。
- `sink` 依平台 / 是否為 Jetson（`prop.integrated`、`__aarch64__`）在編譯期與執行期雙重判斷，分別建立 `nv3dsink`（Jetson / aarch64）或 `nveglglessink`（x86 dGPU）。

## 二、程式碼功能分類

### 1. 推論型別判斷（`pgie_type`）

```c
NvDsGieType pgie_type = NVDS_GIE_PLUGIN_INFER;
if (yaml_config) {
  RETURN_ON_PARSER_ERROR(nvds_parse_gie_type(&pgie_type, argv[1], "primary-gie"));
}
if (pgie_type == NVDS_GIE_PLUGIN_INFER_SERVER) {
  pgie = gst_element_factory_make ("nvinferserver", "primary-nvinference-engine");
} else {
  pgie = gst_element_factory_make ("nvinfer", "primary-nvinference-engine");
}
```
只有在 YAML 模式下才會呼叫 `nvds_parse_gie_type()` 讀取 `primary-gie` 群組裡的 `plugin-type` 欄位，決定要建立 `nvinfer`（TensorRT 本地推論）還是 `nvinferserver`（Triton Inference Server）。`.h264` 模式固定走 `nvinfer`。

### 2. 設定注入二分法

- **`.h264` 模式**：手動 `g_object_set()`——固定 `batch-size=1`、`MUXER_OUTPUT_WIDTH/HEIGHT=1920x1080`、`batched-push-timeout=40000us`，`pgie` 的 `config-file-path` 寫死為 `dstest1_pgie_config.txt`。
- **`.yml` 模式**：全部透過 `nvds_yml_parser.h` 提供的 `nvds_parse_file_source()` / `nvds_parse_streammux()` / `nvds_parse_gie()` 讀取 YAML 對應群組（`source`、`streammux`、`primary-gie`）寫入元件屬性。`RETURN_ON_PARSER_ERROR` 巨集統一處理回傳碼，非 `NVDS_YAML_PARSER_SUCCESS` 就印錯誤並 `return -1`。

### 3. `osd_sink_pad_buffer_probe`（Metadata 擷取與疊字）

掛在 `nvosd` 的 **sink pad**（OSD 繪製前，所有推論 Metadata 都已附加完成）：

1. `gst_buffer_get_nvds_batch_meta(buf)` 取得 `NvDsBatchMeta`。
2. 雙層巡覽：`frame_meta_list` → 每幀的 `obj_meta_list`，依 `class_id`（`PGIE_CLASS_ID_VEHICLE=0`、`PGIE_CLASS_ID_PERSON=2`）累加 `vehicle_count` / `person_count`。
3. `nvds_acquire_display_meta_from_pool()` 向 Metadata Pool 取得一塊 `NvDsDisplayMeta`，填入 `NvOSD_TextParams`（位置、字型、顏色、底色），再用 `nvds_add_display_meta_to_frame()` 掛回該幀，讓 `nvdsosd` 在渲染時疊加「Person = N Vehicle = M」文字。
4. 回傳 `GST_PAD_PROBE_OK`，不丟棄 buffer。

### 4. Pad 動態連結

`nvstreammux` 沒有固定數量的 sink pad，需要 `gst_element_request_pad_simple(streammux, "sink_0")` 主動要求一個，再與 `decoder` 的靜態 `src` pad 以 `gst_pad_link()` 手動連結；其餘元件用 `gst_element_link_many()` 一次串接。

### 5. `bus_call`（Pipeline 匯流排訊息）

標準樣板：監聽 `GST_MESSAGE_EOS` → 呼叫 `g_main_loop_quit()`；`GST_MESSAGE_ERROR` → 印出 `GST_OBJECT_NAME(msg->src)` 與 `error->message` 後同樣跳出主迴圈。

### 6. CUDA 裝置屬性查詢

```c
cudaGetDevice(&current_device);
cudaGetDeviceProperties(&prop, current_device);
```
取得 `cudaDeviceProp.integrated` 判斷是否為 Jetson（iGPU）平台，決定渲染元件（`nv3dsink` vs `nveglglessink`）。

## 三、與 test2~test5 的差異

本範例**沒有** tracker、沒有 SGIE（次級分類器）、沒有 tiler，是理解 DeepStream GStreamer 管線骨架與 Metadata probe 機制的最佳起點。

## 相關筆記

- [[DS800-SA-01-C-Sample-Apps]] — 官方 Samples 導覽（概覽，非逐行解析）
- [[DS800-SRC-02-Test2]] — 加入 Tracker + 雙 SGIE
- [[DS800-PG-Gst-nvinfer]] / [[DS800-PG-Gst-nvstreammux]] / [[DS800-PG-Gst-nvdsosd]]
