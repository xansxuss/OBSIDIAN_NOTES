---
title: DeepStream 6.4 官方文件 - 以OpenCV實作自訂GStreamer插件範例
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_sample_custom_gstream.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: gst-dsexample範例插件示範如何用OpenCV在DeepStream中整合自訂演算法，含原地轉換(in-place transform)實作模式。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - OpenCV
  - 自訂插件
  - nvidia
---

# DeepStream 6.4 官方文件 - 以OpenCV實作自訂GStreamer插件範例

## 功能概述

DeepStream SDK 提供機制，讓開發者可透過修改**範例插件 `gst-dsexample`** 的方式，將**第三方或自訂演算法**整合進參考應用程式。原始碼位於 `sources/gst-plugins/gst-dsexample`。此插件繼承自 GStreamer 的 `GstBaseTransform` 類別。

> 啟用 OpenCV 功能需在插件 Makefile 中加上編譯旗標 `WITH_OPENCV=1`；需要 OpenCV 搭配 CUDA 編譯支援（`opencv_cudaimgproc`、`opencv_cudafilters`，來自 `opencv_contrib`，需從原始碼編譯）。另有獨立的 CUDA 加速版本位於 `sources/gst-plugins/gst-dsexample-cuda`。

## gst-dsexample 插件示範內容

- 整個畫面的處理（可含降採樣/色彩轉換）
- 畫面中各物件裁切區域的處理
- 以 **OpenCV GaussianBlur** 對物件做**原地（in-place）模糊化**（`blur_objects` 函式）
- 提供**兩種版本**（標準版 `gstdsexample.cpp`、最佳化版 `gstdsexample_optimized.cpp`，後者支援批次並行前處理）

> 因插件**不產生新的 buffer，只新增/更新既有 metadata**，故實作為 **in-place transform**（原地轉換）插件。

## 自訂函式庫介面（`dsexample_lib`）

隨附一個簡易靜態函式庫 `dsexample_lib`，示範自訂函式庫與本插件的介接方式，產生形如 `Obj_label` 的簡易標籤：

| 函式 | 說明 |
|---|---|
| `DsExampleCtxInit` | 初始化自訂函式庫 |
| `DsExampleCtxDeinit` | 反初始化自訂函式庫 |
| `DsExampleProcess` | 對輸入畫面做處理 |

## 啟用與設定方式

於既有設定檔（如 `source4_720p_dec_infer-resnet_tracker_sgie_tiled_display.txt`）加入：

```ini
[ds-example]
enable=1
processing-width=640
processing-height=480
```

## 在自訂管線中使用

```bash
gst-launch-1.0 ... nvvideoconvert nvbuf-mem-cuda-unified ! \
'video/x-raw(memory:NVMM), format=RGBA' ! dsexample full-frame=0 blur-objects=1 ! \
nvdsosd ! nveglglessink
```

> **Jetson 平台限制**：自訂 GStreamer 插件須設定環境變數 `DS_NEW_BUFAPI=1`，可參考 `gst_dsexample_class_init()` 內的範例作法。

## 相關筆記

- [[DS640-PG-Gst-nvdsvideotemplate]] — 另一種不需理解GstBaseTransform即可掛載自訂演算法的官方範本插件（相較gst-dsexample更易用，屬正式支援的OSS範本機制）
