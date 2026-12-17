---
title: DeepStream 7.1 Implementing a Custom GStreamer Plugin with OpenCV Integration
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_sample_custom_gstream.html
author: NVIDIA
published:
created: 2026-11-23
description: gst-dsexample 自訂插件範例：GstBaseTransform 流程、simple / optimized 版本、deepstream-app 啟用方式、NvBufSurface 轉 OpenCV 與 NVTX。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/Samples
tags:
  - DeepStream
  - deepstream-7.1
  - dsexample
  - OpenCV
  - GStreamer
---

# DeepStream 7.1 Custom GStreamer Plugin（gst-dsexample）

## 一、插件說明

- 位置：`sources/gst-plugins/gst-dsexample`；繼承 **GstBaseTransform** 的 in-place transform 插件
- 示範：整幀處理（可縮放 / 色彩轉換）、PGIE 物件裁切處理、以 OpenCV 原地修改畫面

| 版本 | 檔案 | 特性 |
|------|------|------|
| Simple | `gstdsexample.cpp` | 前處理與處理依序執行 |
| Optimized | `gstdsexample_optimized.cpp` | 批次前處理與處理平行執行 |

- 範例靜態函式庫 `dsexample_lib` 示範自訂函式庫介面：`DsExampleCtxInit`、`DsExampleCtxDeinit`、`DsExampleProcess`（產生 "Obj_label" 標籤）
- 開啟 OpenCV 功能：Makefile 加 `WITH_OPENCV=1`

## 二、在 deepstream-app 啟用

```ini
[ds-example]
enable=1
processing-width=640
processing-height=480
full-frame=0
blur-objects=0
unique-id=15
```

| 屬性 | 說明 |
|------|------|
| `full-frame` | 1 整幀；0 處理 PGIE 物件 |
| `blur-objects` | 1 原地模糊物件 |
| `processing-width/height` | 處理解析度 |
| `unique-id` | 元件 ID |

## 三、實作流程

| 函式 | 作用 |
|------|------|
| `start` | 取得資源、配置記憶體、初始化範例函式庫 |
| `stop` | 反初始化、釋放資源 |
| `set_caps` | 取得輸入解析度 / 色彩格式 / 幀率，依此配置記憶體 |
| `transform_ip`（simple） | 找 PGIE meta → `get_converted_mat` 準備輸入 → 送入函式庫 → 取輸出 → 掛 meta 或模糊物件 |
| `submit_input_buffer` + `gst_dsexample_output_loop`（optimized） | 前者組批次並前處理、交給處理執行緒；後者等前處理完成、執行函式庫並掛輸出 |

輔助函式：`get_converted_mat`（縮放 / 轉換 / 裁切）、`attach_metadata_full_frame`、`attach_metadata_object`、`blur_objects`（OpenCV GaussianBlur；dGPU 輸入需 `NVBUF_MEM_CUDA_UNIFIED`）。

> Jetson 需 `export DS_NEW_BUFAPI=1`（見 `gst_dsexample_class_init()`）。

## 四、NvBufSurface → OpenCV

| 記憶體 | 方式 |
|--------|------|
| CUDA | 以 surface 的 `dataPtr`、`pitch` 包成 `cv::cuda::GpuMat`，再 `cv::cuda::swapChannels`（順序 `{2,0,1,3}`） |
| CPU | `cv::Mat` |
| Jetson `NVBUF_MEM_SURFACE_ARRAY` | CUDA-EGL interop：`NvBufSurfaceMapEglImage()` → `cuGraphicsEGLRegisterImage()` → `cuGraphicsResourceGetMappedEglFrame()` 取 CUDA 指標 |

```cpp
// CUDA 記憶體（RGBA）包成 GpuMat
NvBufSurfaceParams *p = &surface->surfaceList[i];
cv::cuda::GpuMat gpu_mat(p->height, p->width, CV_8UC4, p->dataPtr, p->pitch);
int order[] = {2, 0, 1, 3};
cv::cuda::swapChannels(gpu_mat, order);
```

參考實作：`gstnvinfer_allocator.cpp` 的 `gst_nvinfer_allocator_alloc`。

## 五、NVTX profiling

```cpp
#include <nvtx3/nvToolsExt.h>
nvtxRangePushA("dsexample_process");
/* 核心處理 */
nvtxRangePop();
```

以 Nsight Systems 觀察延遲。

## 六、範例管線

```bash
# 整幀模式（Tesla：nveglglessink；Jetson：nv3dsink）
gst-launch-1.0 filesrc location=<mp4> ! qtdemux ! h264parse ! nvv4l2decoder \
  ! m.sink_0 nvstreammux name=m batch-size=1 width=1280 height=720 \
  ! nvvideoconvert ! dsexample full-frame=1 ! nvdsosd ! nveglglessink

# 物件模式
... ! nvinfer config-file-path=<primary-detector-config> ! nvvideoconvert \
  ! dsexample full-frame=0 ! nvdsosd ! nveglglessink

# 模糊模式（Tesla 需 unified memory）
... ! nvinfer config-file-path=<cfg> \
  ! nvvideoconvert nvbuf-memory-type=3 ! "video/x-raw(memory:NVMM), format=RGBA" \
  ! dsexample full-frame=0 blur-objects=1 ! nvdsosd ! nveglglessink
```

## 相關筆記

- [[DS710-PG-Gst-nvdsvideotemplate]] — 不寫 GStreamer 插件的替代方案
- [[DS710-SA-01-C-Sample-Apps]]
