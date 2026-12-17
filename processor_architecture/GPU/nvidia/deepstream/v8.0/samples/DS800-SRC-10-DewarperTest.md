---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-dewarper-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-dewarper-test/deepstream_dewarper_test.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-dewarper-test 原始碼解析：nvdewarper 魚眼/全景校正插件用法、num-surfaces-per-frame 多視角批次展開、三種輸出 sink（fakesink/eglsink/mp4檔案）。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - nvdewarper
  - fisheye
---

# deepstream-dewarper-test 原始碼解析

> 檔案：`deepstream_dewarper_test.c`（約 512 行）。示範 **`nvdewarper`**（魚眼鏡頭 / 360° 全景影像的去扭曲校正插件）的管線接法，以及它會把 1 路輸入「展開」成多個視角輸出（`num-surfaces-per-frame`）時，`nvstreammux` 的 `batch-size`/`num-surfaces-per-frame` 必須對應調整的關鍵細節。

## 一、管線拓樸

```
source-bin-0i (uridecodebin) → nvvideoconvert → capsfilter(RGBA,NVMM) → nvdewarper(source-id=i)
  ┐
  ├→ nvstreammux(batch-size = num_sources × num-batch-buffers) → nvmultistreamtiler → sink
```

`nvdewarper` 的輸出同一路來源會依設定檔展開成 N 個「虛擬視角」（例如魚眼校正成多個 PTZ 視角），因此 `streammux` 收到的 batch 數量不是來源數，而是 **來源數 × 每來源展開的視角數**。

## 二、程式碼功能分類

### 1. 命令列參數：混合式手動解析（非 GOption）

```c
Usage: %s --config <dewarp_config_filename> --sink <1/2/3> --enc_type <0/1> <uri1> <id1> [<uri2> <id2>] ...
```
用簡單的 `while` 迴圈 + `strcmp` 逐一吃掉 `--config`/`--sink`/`--enc_type` 選項（而非 `GOptionEntry`），每吃掉一對選項就把 `num_sources` 減 1（因為 `num_sources` 最初是用 `(argc-1)/2` 粗估，選項也佔用參數位置，須扣除）。每個來源後面固定跟著一個 `source_id` 整數，供 `nvdewarper` 的 `"source-id"` 屬性使用（必須與 dewarper 設定檔裡的來源區段對應）。

### 2. 每路來源的前處理鏈：`nvvideoconvert → capsfilter(RGBA+NVMM) → nvdewarper`

```c
caps = gst_caps_new_simple("video/x-raw", "format", "RGBA", NULL);
feature = gst_caps_features_new(MEMORY_FEATURES, NULL);   // "memory:NVMM"
gst_caps_set_features(caps, 0, feature);
g_object_set(caps_filter, "caps", caps, NULL);

nvdewarper = gst_element_factory_make("nvdewarper", NULL);
g_object_set(nvdewarper, "config-file", dewarp_filename, "source-id", source_id, NULL);
```
`nvdewarper` 要求輸入必須是 **RGBA + NVMM**（GPU 顯存），所以解碼出來的 NV12 要先經 `nvvideoconvert` 轉色彩空間，再用 `capsfilter` 強制鎖定格式，才能接上 `nvdewarper`。`config-file` 指向描述魚眼校正參數（投影模型、輸出視角數、ROI 等）的設定檔（`config_dewarper.txt` 等，數種校正模型：`fish_dist_correction`、`perspective`、`rot_axes`、`rot_matrix`），`source-id` 讓 `nvdewarper` 知道這路輸入對應設定檔裡哪一組校正參數。

### 3. `num-batch-buffers`：動態讀回展開視角數，據此設定 streammux

```c
guint max_surface_per_frame;
g_object_get(nvdewarper, "num-batch-buffers", &max_surface_per_frame, NULL);  // 讀出設定檔內宣告的視角數
g_object_set(streammux,
    "batch-size", num_sources * max_surface_per_frame,   // 總 batch = 來源數 × 每來源視角數
    "num-surfaces-per-frame", max_surface_per_frame, NULL);
```
這是本範例的**核心機制**：`nvdewarper` 設定檔裡宣告了每路來源要展開成幾個輸出視角（`num-batch-buffers`），程式執行期動態讀回這個數值，用來正確設定 `nvstreammux` 的 `batch-size`（否則 batch 數量對不上會造成管線錯誤或畫面遺失）與 `"num-surfaces-per-frame"`（告知 streammux 同一個 PTS 時間戳記會有多個 surface 屬於同一幀）。

### 4. 三種輸出模式（`--sink` 參數）與可選硬體/軟體編碼

- `sink_type=1`：`fakesink`（純測試）。
- `sink_type=2`：`nv3dsink`/`nveglglessink`（畫面顯示，預設）。
- `sink_type=3`：**落地存檔** — 多拼接一條 `nvvideoconvert → capsfilter(I420) → h264enc(硬體nvv4l2h264enc或軟體x264enc，依--enc_type) → h264parse → mp4mux → filesink("out.mp4")`。

### 5. Debug 輔助：`GST_DEBUG_BIN_TO_DOT_FILE_WITH_TS`

```c
gst_element_set_state(pipeline, GST_STATE_PLAYING);
GST_DEBUG_BIN_TO_DOT_FILE_WITH_TS(GST_BIN(pipeline), GST_DEBUG_GRAPH_SHOW_ALL, "dewarper_test_playing");
```
官方範例中少見的技巧：在管線進入 PLAYING 狀態後立即輸出 GraphViz `.dot` 檔（需設定環境變數 `GST_DEBUG_DUMP_DOT_DIR`），可用 `dot -Tpng` 轉成圖片直接視覺化整條管線的實際元件連接拓樸，對除錯複雜的多來源動態管線非常有用。

## 三、與其他範例的關係

- `nvdewarper` 的設定檔語法細節可參考隨附的 `NVIDIA_Warp360_Programming_Guide.pdf`（未另立筆記，PDF 原文保留在原始碼目錄）。
- 多路來源的 Ghost Pad 建立樣板與 [[DS800-SRC-03-Test3]] 相同。

## 相關筆記

- [[DS800-SRC-03-Test3]]
- [[DS800-PG-Gst-nvdewarper]]
