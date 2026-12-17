---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-nvof-test
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-nvof-test/deepstream_nvof_test.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-nvof-test 原始碼解析：多路來源 + nvof 硬體光流擷取 MV user-meta + nvofvisual 色輪視覺化，動態 tiler rows/columns 計算。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - OpticalFlow
  - nvof
---

# deepstream-nvof-test 原始碼解析

> 檔案：`deepstream_nvof_test.c`（約 409 行）。示範 `nvof`（硬體光流）與 `nvofvisual`（光流視覺化）兩個元件的串接，支援多路輸入。

相關筆記：[[DS640-SRC-03-Test3]]、[[DS640-PG-Gst-nvof]]、[[DS640-PG-Gst-nvofvisual]]

## 一、管線拓樸

```
(每路) uridecodebin → queue → nvvideoconvert → capsfilter(NV12,固定解析度)
                                                        ↘
                                                    nvstreammux → nvof → queue → nvofvisual → queue → nvmultistreamtiler → sink
```

與 [[DS640-SRC-03-Test3]] 相同的多路來源樣板（`create_source_bin` + ghost pad），差異在於每路來源在進 `streammux` 前多接了一段 `queue → nvvideoconvert → capsfilter`，**強制把每路輸出統一轉成 NV12、固定寬高**，確保批次內每個 frame 格式一致，這是 `nvof` 元件正確運作的前提。

## 二、程式碼功能分類

### 1. 動態 tiler 排列計算

```c
tiler_rows = (guint) sqrt (num_sources);
tiler_columns = (guint) ceil (1.0 * num_sources / tiler_rows);
```
依來源數自動算出接近正方形的排列，與 [[DS640-SRC-03-Test3]] 的 tiler 設定邏輯相同。

### 2. 平台分支選擇 sink

```c
cudaGetDeviceProperties(&prop, current_device);
if (prop.integrated) {
  sink = gst_element_factory_make ("nv3dsink", ...);      // Jetson（iGPU）
} else {
  sink = gst_element_factory_make ("nveglglessink", ...); // x86 dGPU
}
```
用 `cudaDeviceProp.integrated` 在執行期判斷是否為 Jetson。

### 3. `USE_NEW_NVSTREAMMUX` 環境變數分支

新版 `nvstreammux` 不接受 `width`/`height`/`batched-push-timeout` 這些舊版專屬屬性，新版 pipeline 建議把 sink 設為非同步／不同步，避免新 streammux 的批次節奏與 sink 時鐘衝突。

### 4. `nvof`／`nvofvisual` 元件本身零參數設定

程式碼只用 `gst_element_factory_make` 建立兩元件，未呼叫任何 `g_object_set`，代表完全採用預設參數（`grid-size`、`preset-level` 等皆為硬體光流預設值），示範的重點在管線拓樸而非參數調校。

## 三、與官方文件的對應

元件參數詳見 [[DS640-PG-Gst-nvof]]、[[DS640-PG-Gst-nvofvisual]]。

## 相關筆記

- [[DS640-SRC-03-Test3]]（多路來源樣板、tiler）
- [[DS640-PG-Gst-nvof]] / [[DS640-PG-Gst-nvofvisual]]
