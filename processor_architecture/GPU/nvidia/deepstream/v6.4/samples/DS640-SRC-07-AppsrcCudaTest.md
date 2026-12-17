---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-appsrc-cuda-test
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-appsrc-cuda-test/deepstream_appsrc_cuda_test_app.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-appsrc-cuda-test 原始碼解析：手動建構 NvBufSurface 並以 cudaMalloc/cudaMemcpy 直接餵 GPU device memory 進 appsrc，略過系統記憶體轉換。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - appsrc
  - CUDA
  - NvBufSurface
---

# deepstream-appsrc-cuda-test 原始碼解析

> 檔案：`deepstream_appsrc_cuda_test_app.c`（約 680 行）。是 [[DS640-SRC-06-AppsrcTest]] 的進階版——**不透過 `nvvideoconvert` 做 CPU→GPU 轉換**，而是直接用 CUDA Runtime API 配置 device memory、手動填好一份 `NvBufSurface` 結構，再把它包裝成 `GstBuffer` 餵進 `appsrc`。本篇是理解 **`NvBufSurface` 底層記憶體佈局**最直接的範例。

相關筆記：[[DS640-SRC-06-AppsrcTest]]、[[DS640-PG-Gst-nvvideoconvert]]

## 一、與 appsrc-test 的管線差異

```
appsrc(NVMM caps) → nvvideoconvert1(GPU) → capsfilter → nvstreammux → pgie → nvvideoconvert2 → nvdsosd → tee → sink / appsink
                                                                                              （Jetson 另加 transform(identity) 做 EGL 相容）
```
appsrc 的 caps 直接宣告 `"memory:NVMM"` feature，因為推上去的 buffer 本身已經是包著 GPU 指標的 `NvBufSurface`。

## 二、程式碼功能分類

### 1. `read_data`：CUDA device memory 手動配置與拷貝

```c
void *file_data = malloc(data->frame_size);
fread(file_data, 1, data->frame_size, data->file);
void *cuda_device_data;
cudaMalloc((void**)&cuda_device_data, data->frame_size);
cudaMemcpy(cuda_device_data, file_data, data->frame_size, cudaMemcpyHostToDevice);
free(file_data);
```

### 2. 手動建構 `NvBufSurface` / `NvBufSurfaceParams`（本篇核心）

```c
NvBufSurface *nvbufsurface = calloc(1, sizeof(NvBufSurface));
nvbufsurface->numFilled = 1;
nvbufsurface->memType = NVBUF_MEM_CUDA_DEVICE;
nvbufsurface->surfaceList[0].planeParams.num_planes = data->num_planes; // RGBA=1, NV12=2, I420=3
```
是學習 NV12/I420/RGBA **記憶體佈局（pitch、plane 數、bytesPerPix）**最直接的教材：
- **RGBA**：1 個 plane，`pitch = width × 4`，`bytesPerPix = 4`。
- **NV12**：2 個 plane（Y 全解析度 + UV 交錯半解析度），plane1 `bytesPerPix = 2`。
- **I420**：3 個 plane（Y、U、V 皆獨立，U/V 半寬半高），每個 plane `bytesPerPix = 1`。
- `offset[i]` 用前一個 plane 的 `offset + psize` 累加，確保 `isContiguous=TRUE` 時各 plane 正確緊鄰排列。

### 3. `gst_buffer_new_wrapped_full` + 自訂釋放回呼

```c
GstBuffer *outbuf = gst_buffer_new_wrapped_full(0, nvbufsurface, sizeof(NvBufSurface), 0,
    sizeof(NvBufSurface), nvbufsurface, outbuf_unref_callback);
```
讓 GStreamer **不複製** `nvbufsurface`，在 buffer refcount 歸零時呼叫自訂回呼 `cudaFree` 釋放 GPU 記憶體，避免洩漏。

### 4. Jetson 專用的額外轉換鏈

Jetson 平台在 `nvdsosd` 之後多插一道 `nvvideoconvert` 轉回 NV12、再經過一個 `identity` 元件才接顯示 sink，相容 EGL 顯示路徑的已知限制。

### 5. `nvbuf-memory-type` / `compute-hw` 屬性

多處 `nvvideoconvert` 設定 `"nvbuf-memory-type", 2`（CUDA device）與 `"compute-hw", 1`（GPU 計算單元而非 VIC），確保全程停留在 CUDA device memory。

## 三、與其他範例的關係

- 基礎 appsrc 樣板（need-data/enough-data、PTS 設定）與 [[DS640-SRC-06-AppsrcTest]] 完全相同，差異集中在 `read_data()` 內部的記憶體路徑。

## 相關筆記

- [[DS640-SRC-06-AppsrcTest]]
- [[DS640-PG-Gst-nvvideoconvert]]
