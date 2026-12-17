---
title: DeepStream 7.1 Service Maker 插件原始碼解析 - sample_video_feeder
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/sample_video_feeder/sample_video_feeder.cpp
author: NVIDIA
published:
created: 2026-12-11
description: sample_video_feeder 原始碼解析：Service Maker DataFeeder::IDataProvider實作，從檔案讀取原始影像資料並依CPU/GPU、內外部記憶體策略封裝成Buffer餵給appsrc
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - DataFeeder
  - appsrc
  - CUDA
---

# sample_video_feeder 原始碼解析

> 檔案：`sample_video_feeder.cpp`（插件註冊）＋`sample_video_feeder.hpp`（邏輯實作）。示範 `DataFeeder::IDataProvider` 介面：從檔案讀取原始（raw）影像位元組資料，依設定的記憶體策略（CPU/GPU、內部/外部管理）封裝成 `Buffer` 物件餵給 `appsrc`，概念對應傳統範例的 `deepstream_test1_app`／`deepstream_appsrc_test_app` 手動呼叫 `gst_app_src_push_buffer()` 的資料來源角色，但改用 Service Maker 的回呼式資料供應介面。

## 一、屬性：檔案路徑、影格尺寸/格式、記憶體策略

```cpp
DS_CUSTOM_FACTORY_DEFINE_PARAM(location, path, ..., "")
DS_CUSTOM_FACTORY_DEFINE_PARAM(frame-width, integer, ..., 0)
DS_CUSTOM_FACTORY_DEFINE_PARAM(frame-height, integer, ..., 0)
DS_CUSTOM_FACTORY_DEFINE_PARAM(format, string, ..., "RGBA")
DS_CUSTOM_FACTORY_DEFINE_PARAM(use-gpu-memory, boolean, ..., false)
DS_CUSTOM_FACTORY_DEFINE_PARAM(use-external-memory, boolean, ..., false)
```
六個屬性涵蓋「讀哪個檔案」（`location`）、「每幀多大/什麼格式」（`frame-width/height`/`format`）、以及**兩個獨立的記憶體策略旗標**：`use-gpu-memory`（資料最終要不要落在 GPU 記憶體）與 `use-external-memory`（`Buffer` 物件要不要由本模組自行配置記憶體再交給框架管理，或是反過來讓框架內部的 buffer pool 代為配置）——兩個旗標可以獨立組合，對應 `read()` 方法裡四種分支（見下）。

## 二、`FileDataSource::read()`——依兩個布林旗標組合出四種資料供應路徑

```cpp
virtual Buffer read(DataFeeder& feeder, unsigned int size, bool& eos) {
  if (fp_ == nullptr) { ... fopen(location) ...; }   // 第一次呼叫時才開檔
  ...
  if (use_gpu_memory) {
    if (buffer_ == nullptr) buffer_ = malloc(frame_size);
    fread(buffer_, 1, frame_size, fp_);
    if (use_external_memory) {
      cudaMalloc(&cuda_device_data, frame_size);
      cudaMemcpy(cuda_device_data, buffer_, frame_size, cudaMemcpyHostToDevice);
      return VideoBuffer(width, height, color_format, NVBUF_MEM_CUDA_DEVICE, cuda_device_data, gpu_id);
    } else {
      VideoBuffer buffer(width, height, color_format, NVBUF_MEM_CUDA_DEVICE);
      buffer.write([&](void* data, size_t len){ cudaMemcpy(data, buffer_, len, cudaMemcpyHostToDevice); return len; });
      return buffer;
    }
  } else {
    if (use_external_memory) {
      void* data = malloc(frame_size);
      fread(data, 1, frame_size, fp_);
      return Buffer(frame_size, data);
    } else {
      Buffer buffer(frame_size);
      buffer.write([&](void* data, size_t len){ return fread(data, 1, frame_size, fp_); });
      return buffer;
    }
  }
}
```

### 1. 延遲開檔（lazy initialization）
`fp_ == nullptr` 時才呼叫 `feeder.getProperty("location", location)` 並 `fopen()`——因為 `DataFeeder` 物件可能在 Pipeline 建構階段就已產生，但實際檔案路徑屬性要到設定階段才確定，延遲到第一次真正被要求資料時才開檔，避免建構順序相依問題。

### 2. `use-gpu-memory=true`：先讀進主機記憶體緩衝區，再決定複製方式
不論後續記憶體策略為何，GPU 路徑一律先用 `malloc(frame_size)` 配置一塊**可重複使用**的主機端暫存緩衝區（`buffer_`，是物件的成員變數而非區域變數，故跨多次 `read()` 呼叫重複使用、避免重複配置/釋放），再視 `use-external-memory`：
   - **`true`（外部管理記憶體）**：自行 `cudaMalloc` 配置裝置記憶體、`cudaMemcpy` 搬運，再用建構子直接包入裝置指標的 `VideoBuffer(..., cuda_device_data, gpu_id)`——框架本身不介入記憶體配置，呼叫端對這塊記憶體的生命週期負全責。
   - **`false`（框架管理記憶體）**：改用 `VideoBuffer` 的「空白建構＋`write()` 回呼」模式，由框架內部的 buffer pool 配置裝置記憶體，使用者只需在回呼中把資料 `cudaMemcpy` 進框架給的位址（`data`），框架負責後續釋放。

### 3. `use-gpu-memory=false`：純 CPU 路徑的對應兩種記憶體管理方式
邏輯與 GPU 路徑對稱：`use-external-memory=true` 時自行 `malloc()` 後用 `Buffer(frame_size, data)` 建構子直接包入指標；`false` 時改用 `Buffer(frame_size)` 空白建構＋`write()` 回呼，讓框架的 buffer pool 配置記憶體、呼叫端只需在回呼中 `fread()` 填入資料。

這組「**外部管理（呼叫端自行配置+框架接手所有權）** vs **框架管理（框架配置+呼叫端用回呼寫入）**」的二元設計貫穿 `Buffer`/`VideoBuffer` 整個 API，是 Service Maker 資料交換模型的核心概念之一。

### 4. 格式決定影格大小與色彩格式的映射

```cpp
if (format == "RGBA") { color_format = NVBUF_COLOR_FORMAT_RGBA; frame_size = width*height*4; }
else if (format == "I420" || format == "NV12") { color_format = NVBUF_COLOR_FORMAT_YUV420; frame_size = width*height*1.5; }
else { color_format = NVBUF_COLOR_FORMAT_NV12; frame_size = size; use_gpu_memory = false; }
```
RGBA 固定 4 bytes/pixel；I420/NV12 類 YUV420 格式固定 1.5 bytes/pixel（色度取樣減半）；其餘未知格式則退回使用框架提示的 `size` 參數並強制關閉 GPU 記憶體路徑（保守的安全退路，避免對不認識的格式做出錯誤的記憶體大小假設）。

### 5. EOS 處理——讀取失敗或檔案結束時的標準收尾
```cpp
} while (false);
eos = true;
return Buffer();
```
四條路徑中任何一步失敗（`fread` 回傳 0、`cudaMalloc`/`cudaMemcpy` 失敗等）都會 `break` 出 `do...while(false)` 單次迴圈，統一落到函式尾端設定 `eos=true` 並回傳空 `Buffer()`，讓 `DataFeeder` 框架得知資料來源已結束並停止繼續呼叫 `read()`（對應 [[DS710-SM-MOD-01-AddMessageMetaProbe]] 系列之外的另一種「資料生產者」角色，與訊號消費者 `DataReceiver` 相對）。

## 三、與其他模組/範例的關係

- `DataFeeder`/`IDataProvider` 的通用機制定義於 `data_feeder.hpp`，概念對應傳統 `appsrc` 手動 push buffer 模式（[[DS710-SRC-01-AppsrcTest]] 系列範例）。
- 與 [[DS710-SM-MOD-06-SampleSignalHandler]] 同樣繼承自 `SignalHandler`（`DataFeeder` 是 `SignalHandler` 的衍生類別），但封裝了執行緒安全的資料生產迴圈。

## 相關筆記

- [[DS710-SM-MOD-06-SampleSignalHandler]]
- [[DS710-SRC-01-AppsrcTest]]
