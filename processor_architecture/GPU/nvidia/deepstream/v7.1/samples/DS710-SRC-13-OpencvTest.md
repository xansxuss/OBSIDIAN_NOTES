---
title: DeepStream 7.1 Sample App 原始碼解析 - deepstream-opencv-test
source: /opt/nvidia/deepstream/deepstream-7.1/sources/apps/sample_apps/deepstream-opencv-test/deepstream_opencv_test.c
author: NVIDIA
published:
created: 2026-12-11
description: deepstream-opencv-test 原始碼解析：dsexample 插件搭配 OpenCV 做物件高斯模糊，NV12→RGBA 轉換與 full-frame/blur-objects 屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/samples
tags:
  - DeepStream
  - deepstream-7.1
  - sample-code
  - OpenCV
  - dsexample
---

# deepstream-opencv-test 原始碼解析

> 檔案：`deepstream_opencv_test.c`（約 471 行）。在 [[DS710-SRC-01-Test1]] 的基礎上插入 `dsexample` 元件，示範如何用 OpenCV 對偵測到的物件做影像處理（本例為高斯模糊）。

## 一、管線拓樸

```
uridecodebin → nvvideoconvert1 → capsfilter1(NVMM,固定解析度)
  → nvstreammux → pgie/nvinferserver → nvvideoconvert(轉RGBA) → capsfilter(RGBA)
  → dsexample(OpenCV模糊) → nvdsosd → sink
```

與 [[DS710-SRC-01-Test1]] 的差異：多了一段 `nvvideoconvert→capsfilter` 把 NV12 轉成 `dsexample` 要求的 RGBA 格式，再接 `dsexample` 做物件區域的影像處理，最後才進 `nvdsosd` 疊字疊框。

## 二、程式碼功能分類

### 1. `dsexample` 參數設定——full-frame vs object 模式

```c
g_object_set (G_OBJECT (dsexample), "full-frame", FALSE, NULL);
g_object_set (G_OBJECT (dsexample), "blur-objects", TRUE, NULL);
```
`full-frame=FALSE` 代表只處理偵測到的物件區域（而非整張 frame），`blur-objects=TRUE` 則啟用對這些物件區域做高斯模糊。README 特別註記：由於官方已從 `gst-dsexample` 移除 OpenCV 依賴，此功能須先在 `gst-dsexample` 的 Makefile 中設定 `WITH_OPENCV=1` 重新編譯該插件才能實際生效。

### 2. RGBA 轉換的必要性

```c
g_object_set (G_OBJECT (nvvidconv), "nvbuf-memory-type", 1, NULL);  // 僅 dGPU 平台設定
```
只在非 Jetson（`!prop.integrated`）平台才設定 `nvbuf-memory-type=1`（cuda-pinned），因為 OpenCV 在 CPU 上做模糊運算需要 pinned memory 加速 CPU↔GPU 傳輸；Jetson 平台因記憶體本身是統一定址（unified memory），不需要這項設定。

### 3. `-t inferserver` 參數位移陷阱

```c
if (is_nvinfer_server) {
  source_bin = create_source_bin (0, argv[3]);   // -t inferserver <uri> → uri 在 argv[3]
} else {
  source_bin = create_source_bin (0, argv[1]);   // <uri> → uri 在 argv[1]
}
```
與 [[DS710-SRC-01-Test1]] 相同的參數解析樣板：多了 `-t inferserver` 兩個 token 時，URI 的位置要往後位移兩格，這是所有支援雙模式推論（nvinfer/nvinferserver）的範例共用的寫法。

### 4. osd_sink_pad_buffer_probe——僅統計、不繪製

與 [[DS710-SRC-01-Test1]] 的計數＋display_meta 疊字邏輯完全相同（統計 Vehicle/Person 數量並用 `NvDsDisplayMeta` 疊加文字），本篇重點不在此而在 `dsexample` 的影像處理鏈，故不重複說明。

## 三、與其他範例的關係

- 影像處理鏈的位置（`streammux` 之後、`nvdsosd` 之前）與 [[DS710-SRC-10-DewarperTest]] 的 dewarper 插入點概念類似：都是在物件偵測前後插入一段額外的影像轉換/處理元件。
- `dsexample` 本身是 DeepStream SDK 內建的範例自訂插件原始碼（`sources/gst-plugins/gst-dsexample/`），本篇僅分析其**使用方式**，插件原始碼解析屬於 Service Maker/插件系列的範圍。

## 相關筆記

- [[DS710-SRC-01-Test1]]
- [[DS710-SRC-10-DewarperTest]]
