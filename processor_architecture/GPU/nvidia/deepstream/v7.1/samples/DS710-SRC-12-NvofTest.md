---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-nvof-test
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-nvof-test/deepstream_nvof_test.c
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-nvof-test 原始碼解析：多路來源 + nvof 硬體光流擷取 MV user-meta + nvofvisual 色輪視覺化，動態 tiler rows/columns 計算
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - OpticalFlow
  - nvof
---

# deepstream-nvof-test 原始碼解析

> 檔案：`deepstream_nvof_test.c`（約 409 行）。示範 `nvof`（硬體光流）與 `nvofvisual`（光流視覺化）兩個元件的串接，支援多路輸入。

## 一、管線拓樸

```
(每路) uridecodebin → queue → nvvideoconvert → capsfilter(NV12,固定解析度)
                                                        ↘
                                                    nvstreammux → nvof → queue → nvofvisual → queue → nvmultistreamtiler → sink
```

與 [[DS710-SRC-03-Test3]] 相同的多路來源樣板（`create_source_bin` + ghost pad），差異在於每路來源在進 `streammux` 前多接了一段 `queue → nvvideoconvert → capsfilter`，**強制把每路輸出統一轉成 NV12、固定寬高**（`MUXER_OUTPUT_WIDTH/HEIGHT`），確保批次內每個 frame 格式一致，這是 `nvof` 元件正確運作的前提（光流計算需要一致的輸入格式）。

值得注意：此處用了「雙重連結」寫法——`source_bin` 的 src pad 同時連到 `streammux` 的 request pad（`sinkpad`/`srcpad`）**又**連到 `queue` 的 sink pad（`sinkpad1`/`srcpad1`），屬於程式碼的重複／冗餘寫法（實際上只需要連到 `queue`，再由 `queue→nvvideoconvert→capsfilter` 鏈接到 streammux），閱讀原始碼時勿被誤導。

## 二、程式碼功能分類

### 1. 動態 tiler 排列計算

```c
tiler_rows = (guint) sqrt (num_sources);
tiler_columns = (guint) ceil (1.0 * num_sources / tiler_rows);
g_object_set (G_OBJECT (tiler), "rows", tiler_rows, "columns", tiler_columns, ...);
```
依來源數自動算出接近正方形的 `rows × columns` 排列，而非寫死 1×1，這點與 [[DS710-SRC-03-Test3]] 的 tiler 設定邏輯相同。

### 2. 平台分支選擇 sink

```c
cudaGetDeviceProperties(&prop, current_device);
if (prop.integrated) {
  sink = gst_element_factory_make ("nv3dsink", "nv3d-sink");      // Jetson（iGPU）
} else {
#ifdef __aarch64__
  sink = gst_element_factory_make ("nv3dsink", ...);              // aarch64 dGPU（如 IGX）
#else
  sink = gst_element_factory_make ("nveglglessink", ...);         // x86 dGPU
#endif
}
```
用 `cudaDeviceProp.integrated` 在執行期判斷是否為 Jetson（內顯），而非只靠編譯期的 `__aarch64__` 巨集，因為 aarch64 架構也可能搭配 dGPU（如 IGX 平台）。

### 3. `USE_NEW_NVSTREAMMUX` 環境變數分支

```c
if(!use_new_mux) {
  g_object_set(streammux, "width", ..., "height", ..., "batched-push-timeout", ..., NULL);
}
if(use_new_mux) {
  g_object_set(sink, "async", FALSE, "sync", FALSE, NULL);
}
```
新版 `nvstreammux`（GstBin 實作）不接受 `width`/`height`/`batched-push-timeout` 這些舊版專屬屬性，且新版 pipeline 建議把 sink 設為非同步／不同步，避免新 streammux 的批次節奏與 sink 時鐘衝突。這是 DeepStream 7.x 系列範例的通用新舊 streammux 相容寫法（可與 [[DS710-SRC-03-Test3]] 對照）。

### 4. `nvof`／`nvofvisual` 元件本身零參數設定

程式碼只用 `gst_element_factory_make` 建立兩元件，未呼叫任何 `g_object_set`，代表完全採用預設參數（`grid-size`、`preset-level` 等皆為硬體光流預設值），示範的重點在管線拓樸而非參數調校。

## 三、與官方文件的對應

元件參數詳見 [[DS800-EXT-28-NvDsOpticalFlow]]（DS 8.0 ExtensionsManual，NvDsOpticalFlow/NvDsOpticalFlowVisual）；DS 7.1 的 `nvof`/`nvofvisual` 為對應的 GStreamer 外掛層級元件。

## 相關筆記

- [[DS710-SRC-03-Test3]]（多路來源樣板、tiler）
- [[DS800-EXT-28-NvDsOpticalFlow]]
