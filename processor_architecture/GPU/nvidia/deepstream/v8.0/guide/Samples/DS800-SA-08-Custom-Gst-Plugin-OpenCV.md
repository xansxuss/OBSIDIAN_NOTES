---
title: "DeepStream 8.0 自訂GStreamer插件整合OpenCV範例"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_sample_custom_gstream.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-15
description: DeepStream 8.0官方gst-dsexample範例插件說明，示範以GstBaseTransform為基礎整合OpenCV自訂影像處理邏輯
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Samples
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - OpenCV
  - 自訂插件
---

## 概述

DeepStream SDK 提供一套機制，可透過修改範例插件 `gst-dsexample` 將第三方或自訂演算法整合進參考應用程式。此插件繼承自 GStreamer 的 [`GstBaseTransform`](https://gstreamer.freedesktop.org/data/doc/gstreamer/head/gstreamer-libs/html/GstBaseTransform.html) 類別，屬標準的 in-place transform 插件。

## 啟用 OpenCV 功能

編譯 `dsexample` 插件時加上旗標：

```makefile
WITH_OPENCV=1
```

> 若需 CUDA 加速版本，需使用 `opencv_contrib` 提供的 `opencv_cudaimgproc`、`opencv_cudafilters` 等模組，並從原始碼建置支援 CUDA 的 OpenCV（詳細建置步驟請參考插件自身 README）。

## gst-dsexample 插件示範內容

- 處理整個畫面（含必要時的降採樣／色彩空間轉換）
- 處理主要偵測器（Primary Detector）偵測到的物件，從畫面中裁切這些物件分別處理
- 以 OpenCV `GaussianBlur` 對物件區域進行模糊化範例

此外，8.0 版本也提供一個獨立的 **CUDA 加速版本**：`sources/gst-plugins/gst-dsexample-cuda`。

## 使用範例管線

```bash
... ! nvbuf-mem-cuda-unified ! 'video/x-raw(memory:NVMM), format=RGBA' ! dsexample full-frame=0 blur-objects=1 ! nvdsosd ! nveglglessink
```

## 自訂邏輯實作

插件內附一個簡易靜態函式庫 `dsexample_lib`，示範自訂函式庫與此 GStreamer 插件之間的介接方式，主要函式包含：

- `DsExampleCtxInit` — 初始化自訂函式庫
- `DsExampleCtxDeinit` — 釋放自訂函式庫資源
- `DsExampleProcess` — 處理單一輸入影格

若要替換為自訂邏輯，將上述函式呼叫替換為對應的自訂函式庫 API 即可；若函式庫介面有變動，`get_converted_mat`（將 NvBufSurface 轉為 OpenCV Mat 的輔助函式）也可能需要同步修改。

## 在自訂插件中加入 NVTX 標記

與其他 DeepStream GStreamer 插件相同，可在自訂插件程式碼中加入 NVTX API 標記點，搭配 Nsight Systems 擷取該插件執行區間的效能剖析資料（可參考 [[DS800-TS-02-FAQ]] 「以 NVTX 進行效能剖析」一節的操作方式）。

## 相關筆記

- [[DS800-TS-02-FAQ]] — NVTX 效能剖析操作
- [[DS800-SA-01-C-Sample-Apps]] — C/C++ 範例程式總覽（gst-dsexample 原始碼所在目錄）
