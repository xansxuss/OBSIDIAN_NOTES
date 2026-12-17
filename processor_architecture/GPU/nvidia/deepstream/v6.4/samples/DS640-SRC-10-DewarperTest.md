---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-dewarper-test
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-dewarper-test/deepstream_dewarper_test.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-dewarper-test 原始碼解析：nvdewarper魚眼/全景校正插件用法、num-surfaces-per-frame多視角批次展開、三種輸出sink(fakesink/eglsink/mp4檔案)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - nvdewarper
  - fisheye
---

# deepstream-dewarper-test 原始碼解析

> 檔案：`deepstream_dewarper_test.c`（約 512 行）。示範 **`nvdewarper`**（魚眼鏡頭 / 360° 全景影像去扭曲校正插件）的管線接法，以及它把 1 路輸入「展開」成多個視角輸出（`num-surfaces-per-frame`）時，`nvstreammux` 的 `batch-size`/`num-surfaces-per-frame` 必須對應調整的關鍵細節。

相關筆記：[[DS640-SRC-03-Test3]]、[[DS640-PG-Gst-nvdewarper]]

## 一、管線拓樸

```
source-bin-0i (uridecodebin) → nvvideoconvert → capsfilter(RGBA,NVMM) → nvdewarper(source-id=i)
  ┐
  ├→ nvstreammux(batch-size = num_sources × num-batch-buffers) → nvmultistreamtiler → sink
```

`nvdewarper` 同一路來源會依設定檔展開成 N 個「虛擬視角」，因此 `streammux` 收到的 batch 數量是 **來源數 × 每來源展開的視角數**。

## 二、程式碼功能分類

### 1. 命令列參數：混合式手動解析（非 GOption）

```
Usage: %s --config <dewarp_config_filename> --sink <1/2/3> --enc_type <0/1> <uri1> <id1> [<uri2> <id2>] ...
```
用簡單的 `while` 迴圈 + `strcmp` 逐一吃掉選項；每個來源後面固定跟著一個 `source_id` 整數，供 `nvdewarper` 的 `"source-id"` 屬性使用。

### 2. 每路來源的前處理鏈：`nvvideoconvert → capsfilter(RGBA+NVMM) → nvdewarper`

`nvdewarper` 要求輸入必須是 **RGBA + NVMM**，所以解碼出來的 NV12 要先經 `nvvideoconvert` 轉色彩空間，再用 `capsfilter` 強制鎖定格式。`config-file` 指向描述魚眼校正參數的設定檔（`fish_dist_correction`、`perspective`、`rot_axes`、`rot_matrix` 等投影模型），`source-id` 讓 `nvdewarper` 知道這路輸入對應設定檔裡哪一組校正參數。

### 3. `num-batch-buffers`：動態讀回展開視角數，據此設定 streammux

```c
guint max_surface_per_frame;
g_object_get(nvdewarper, "num-batch-buffers", &max_surface_per_frame, NULL);
g_object_set(streammux,
    "batch-size", num_sources * max_surface_per_frame,
    "num-surfaces-per-frame", max_surface_per_frame, NULL);
```
核心機制：執行期動態讀回設定檔內宣告的視角數，用來正確設定 `nvstreammux` 的 `batch-size` 與 `num-surfaces-per-frame`，否則 batch 數量對不上會造成管線錯誤或畫面遺失。

### 4. 三種輸出模式（`--sink` 參數）與可選硬體/軟體編碼

- `sink_type=1`：`fakesink`。
- `sink_type=2`：`nv3dsink`/`nveglglessink`（預設顯示）。
- `sink_type=3`：**落地存檔** — 多拼接 `nvvideoconvert → capsfilter(I420) → h264enc(硬體/軟體) → h264parse → mp4mux → filesink`。

### 5. Debug 輔助：`GST_DEBUG_BIN_TO_DOT_FILE_WITH_TS`

管線進入 PLAYING 狀態後立即輸出 GraphViz `.dot` 檔（需設定環境變數 `GST_DEBUG_DUMP_DOT_DIR`），可視覺化整條管線的實際元件連接拓樸，對除錯複雜的多來源動態管線非常有用。

## 三、與其他範例的關係

- `nvdewarper` 的設定檔語法細節可參考隨附的 `NVIDIA_Warp360_Programming_Guide.pdf`。
- 多路來源的 Ghost Pad 建立樣板與 [[DS640-SRC-03-Test3]] 相同。

## 相關筆記

- [[DS640-SRC-03-Test3]]
- [[DS640-PG-Gst-nvdewarper]]
