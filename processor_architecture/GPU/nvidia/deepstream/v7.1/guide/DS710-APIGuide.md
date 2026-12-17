---
title: DeepStream 7.1 API Guides
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_API_Guide.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 API 文件入口：C/C++ SDK API Reference 模組分類、Python API，以及與 8.0 筆記的對照。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide
tags:
  - DeepStream
  - deepstream-7.1
  - SDK-API
---

# DeepStream 7.1 API Guides

## 一、文件入口

| API | 位置 |
|-----|------|
| C/C++ SDK API Reference | `docs.nvidia.com/metropolis/deepstream/7.1/sdk-api/index.html`（Doxygen，「API Modules」頁籤） |
| Python API（pyds） | `NVIDIA-AI-IOT/deepstream_python_apps` 文件 |
| Service Maker | 見 [[DS710-SM-01-Intro]] |

## 二、SDK API 模組（7.1）

### Custom GStreamer APIs

| 子模組 | 說明 |
|--------|------|
| DeepStream Metadata Extension | GStreamer 中的 DeepStream metadata 管理 |
| DeepStream Yaml Parser API | NvDsYaml 插件設定解析 |
| NvDsPreProcess Plugin | 前處理插件介面 |
| NvInfer Plugin | nvinfer 插件介面 |
| Smart Record | 智慧錄影 API |
| server_appctx Yaml Parser API | REST Application Server context |

### 其他主要模組

| 模組 | 代表標頭 |
|------|---------|
| Metadata 結構 | `nvdsmeta.h`、`gstnvdsmeta.h`、`nvdsmeta_schema.h`、`nvds_analytics_meta.h`、`nvds_audio_meta.h`、`nvds_latency_meta.h` |
| Events / Messages / Query | `gst-nvevent.h`、`gst-nvmessage.h`、`gst-nvquery.h` |
| Buffer | `nvbufsurface.h`、`nvbufsurftransform.h`、`nvbufaudio.h` |
| 推論 | `nvdsinfer.h`、`nvdsinfer_custom_impl.h`、`infer_*`（nvinferserver） |
| 追蹤 | `nvdstracker.h`、`nvds_tracker_meta.h` |
| 訊息 | `nvmsgbroker.h`、`nvds_msgapi.h` |
| DS3D | `ds3d::` 命名空間（`abi_*.h`、`nvds3d_meta.h`） |
| Service Maker C++ | `deepstream::` 命名空間（`pipeline.hpp`、`buffer_probe.hpp`） |

### Stream EOS 訊息 API（`gst-nvmessage.h`）

```c
GstMessage *gst_nvmessage_new_stream_eos(GstObject *obj, guint eos_stream_id);
gboolean    gst_nvmessage_is_stream_eos(GstMessage *message);
gboolean    gst_nvmessage_parse_stream_eos(GstMessage *message, guint *eos_stream_id);
```

## 三、與 8.0 的差異

- Metadata 核心結構與函式（`NvDsBatchMeta`、`nvds_acquire_*_from_pool` 等）7.1 與 8.0 相同，詳見 [[DS800-APIGuide]]
- 7.1 的 Service Maker C++ 新增 tensor metadata 存取；Python Service Maker 為 Alpha

## 相關筆記

- [[DS710-PG-01-MetaData]]
- [[DS800-APIGuide]] — 完整函式與使用範例
