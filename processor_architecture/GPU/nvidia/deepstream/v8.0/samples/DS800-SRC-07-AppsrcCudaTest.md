---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-appsrc-cuda-test
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-appsrc-cuda-test/deepstream_appsrc_cuda_test_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-appsrc-cuda-test 原始碼解析：手動建構 NvBufSurface 並以 cudaMalloc/cudaMemcpy 直接餵 GPU device memory 進 appsrc，略過系統記憶體轉換。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - appsrc
  - CUDA
  - NvBufSurface
---

# deepstream-appsrc-cuda-test 原始碼解析

> 檔案：`deepstream_appsrc_cuda_test_app.c`（約 680 行）。是 [[DS800-SRC-06-AppsrcTest]] 的進階版——**不透過 `nvvideoconvert` 做 CPU→GPU 轉換**，而是直接用 CUDA Runtime API 配置 device memory、手動填好一份 `NvBufSurface` 結構，再把它包裝成 `GstBuffer` 餵進 `appsrc`。本篇是理解 **`NvBufSurface` 底層記憶體佈局**最直接的範例。

## 一、與 appsrc-test 的管線差異

```
appsrc(NVMM caps) → nvvideoconvert1(GPU) → capsfilter → nvstreammux → pgie → nvvideoconvert2 → nvdsosd → tee → sink / appsink
                                                                                              （Jetson 另加 transform(identity) 做 EGL 相容）
```
appsrc 的 caps 直接宣告 `"memory:NVMM"` feature（而非 appsrc-test 的純系統記憶體 caps），因為推上去的 buffer 本身已經是包著 GPU 指標的 `NvBufSurface`。

## 二、程式碼功能分類

### 1. `read_data`：CUDA device memory 手動配置與拷貝

```c
void *file_data = malloc(data->frame_size);
fread(file_data, 1, data->frame_size, data->file);          // 1) 讀進一般 host 記憶體
void *cuda_device_data;
cudaMalloc((void**)&cuda_device_data, data->frame_size);     // 2) GPU 上配置同大小 buffer
cudaMemcpy(cuda_device_data, file_data, data->frame_size, cudaMemcpyHostToDevice); // 3) H2D 拷貝
free(file_data);
```
與 appsrc-test 用 `nvvideoconvert` 做轉換不同，這裡**手動**完成「host 檔案 → device 記憶體」的搬移，之後整個流程都是在 GPU 記憶體上操作。

### 2. 手動建構 `NvBufSurface` / `NvBufSurfaceParams`（本篇核心）

```c
NvBufSurface *nvbufsurface = calloc(1, sizeof(NvBufSurface));
nvbufsurface->numFilled = 1;
nvbufsurface->surfaceList = calloc(1, sizeof(NvBufSurfaceParams));   // batch-size=1
nvbufsurface->memType = NVBUF_MEM_CUDA_DEVICE;                       // 明確宣告記憶體型別
nvbufsurface->surfaceList[0].planeParams.num_planes = data->num_planes; // RGBA=1, NV12=2, I420=3

// Plane 0（Y 平面 / 或 RGBA 全平面）
planeParams.width[0]  = data->width;
planeParams.height[0] = data->height;
planeParams.pitch[0]  = (color_format==RGBA) ? width*4 : width;      // RGBA 每像素4 byte，YUV 平面1 byte
planeParams.bytesPerPix[0] = (color_format==RGBA) ? 4 : 1;
planeParams.psize[0]  = pitch[0] * height[0];                        // 該平面總 byte 數

// Plane 1、2（NV12 的 UV 平面 / I420 的 U、V 平面）：寬高減半
for (i = 1; i < num_planes; i++) {
  planeParams.width[i]  = data->width_planeN;   // width/2
  planeParams.height[i] = data->height_planeN;  // height/2
  planeParams.pitch[i]  = (NV12) ? width : width_planeN;  // NV12 UV交錯整寬，I420 U/V各半寬
  planeParams.offset[i] = offset[i-1] + psize[i-1];       // 平面依序緊接排列（contiguous）
  planeParams.bytesPerPix[i] = (NV12) ? 2 : 1;            // NV12 UV交錯=2 bytes/pix，I420單色plane=1
  planeParams.psize[i]  = pitch[i] * height[i];
}

nvbufsurface->batchSize = 1;
nvbufsurface->gpuId = current_device;
nvbufsurface->surfaceList[0].dataSize = psize[0] + psize[1] + psize[2]; // 三平面（未用則為0）加總
nvbufsurface->isContiguous = TRUE;             // 所有平面在同一塊連續記憶體中
nvbufsurface->surfaceList[0].dataPtr = cuda_device_data;  // 指向步驟1配置的 GPU 指標
```

這段是學習 NV12/I420/RGBA **記憶體佈局（pitch、plane 數、bytesPerPix）**最直接的教材：
- **RGBA**：1 個 plane，`pitch = width × 4`，`bytesPerPix = 4`。
- **NV12**：2 個 plane（Y 全解析度 + UV 交錯半解析度），plane1 的 `bytesPerPix = 2`（因為 U、V 交錯存放）。
- **I420**：3 個 plane（Y、U、V 皆獨立，U/V 為半寬半高），每個 plane `bytesPerPix = 1`。
- `offset[i]` 用前一個 plane 的 `offset + psize` 累加，確保 `isContiguous=TRUE` 時各 plane 在同一塊記憶體中正確緊鄰排列。

### 3. `gst_buffer_new_wrapped_full` + 自訂釋放回呼

```c
GstBuffer *outbuf = gst_buffer_new_wrapped_full (0, nvbufsurface, sizeof(NvBufSurface), 0,
    sizeof(NvBufSurface), nvbufsurface, outbuf_unref_callback);
```
`gst_buffer_new_wrapped_full()` 讓 GStreamer **不複製** `nvbufsurface` 這塊記憶體，而是直接包裝、並在 buffer 的 refcount 歸零時呼叫自訂的 `outbuf_unref_callback`：

```c
static void outbuf_unref_callback (gpointer data) {
  NvBufSurface *nvbufsurface = (NvBufSurface *) data;
  cudaFree(nvbufsurface->surfaceList[0].dataPtr);   // 釋放 GPU device memory
  free(nvbufsurface->surfaceList);                  // 釋放 surfaceList 陣列
  free(nvbufsurface);                                // 釋放 NvBufSurface 本身
}
```
這是手動管理 GPU 記憶體生命週期的關鍵：GStreamer buffer pool 不知道裡面包的是 CUDA 指標，必須靠這個回呼在正確時機呼叫 `cudaFree`，否則會造成 GPU 記憶體洩漏。

### 4. Jetson 專用的額外轉換鏈

```c
if (prop.integrated) {
  transform = gst_element_factory_make("identity", "nvegl-transform");
  // nvosd → nvvidconv3 → capsfilter(NV12) → transform(identity) → sink
}
```
Jetson 平台在 `nvdsosd` 之後多插一道 `nvvideoconvert` 轉回 NV12、再經過一個 `identity` 元件（佔位用，維持與桌機版管線拓樸的程式碼對稱，不做實際轉換）才接顯示 sink，為了相容 EGL 顯示路徑的已知限制。

### 5. `nvbuf-memory-type` / `compute-hw` 屬性

多處 `nvvideoconvert` 設定 `"nvbuf-memory-type", 2`（`NVBUF_MEM_CUDA_DEVICE`）與 `"compute-hw", 1`（使用 GPU 計算單元而非 VIC 硬體單元做縮放/格式轉換），確保整條鏈路全程停留在 CUDA device memory，不發生不必要的記憶體型別轉換。

## 三、與其他範例的關係

- 基礎 appsrc 樣板（need-data/enough-data、PTS 設定）與 [[DS800-SRC-06-AppsrcTest]] 完全相同，差異集中在 `read_data()` 內部的記憶體路徑。
- `NvBufSurface`/`NvBufSurfaceParams` 結構定義可對照官方 Metadata API 參考（NvBufSurface API reference，筆記庫中已有：`processor_architecture/GPU/nvidia/NvBufSurface API reference.md`）。

## 相關筆記

- [[DS800-SRC-06-AppsrcTest]]
- [[DS800-PG-Gst-nvvideoconvert]]
