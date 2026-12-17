---
title: DeepStream 6.4 API Guides
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_API_Guide.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream 6.4 API文件入口：C/C++ SDK API Reference模組分類與Python API(pyds)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - SDK-API
---

# DeepStream 6.4 API Guides

## 一、文件入口

| API | 位置 |
|-----|------|
| C/C++ SDK API Reference | `docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/sdk-api/index.html`（Doxygen，「API Modules」頁籤） |
| Python API（pyds） | `NVIDIA-AI-IOT/deepstream_python_apps` 文件 |

> 6.4 尚無 Service Maker（為 DS 7.0+ 才新增的高階 C++/Python 管線建構 API），不適用本版本。

## 二、SDK API 模組

### Custom GStreamer APIs

| 子模組 | 說明 |
|--------|------|
| DeepStream Metadata Extension | GStreamer 中的 DeepStream metadata 管理 |
| DeepStream Yaml Parser API | NvDsYaml 插件設定解析 |
| NvDsPreProcess Plugin | 前處理插件介面 |
| NvInfer Plugin | nvinfer 插件介面 |
| Smart Record | 智慧錄影 API |

### 其他主要模組

| 模組 | 代表標頭 |
|------|---------|
| Metadata 結構 | `nvdsmeta.h`、`gstnvdsmeta.h`、`nvdsmeta_schema.h`、`nvds_analytics_meta.h`、`nvds_latency_meta.h` |
| Events / Messages / Query | `gst-nvevent.h`、`gst-nvmessage.h`、`gst-nvquery.h` |
| Buffer | `nvbufsurface.h`、`nvbufsurftransform.h` |
| 推論 | `nvdsinfer.h`、`nvdsinfer_custom_impl.h`、`infer_*`（nvinferserver） |
| 追蹤 | `nvdstracker.h`、`nvds_tracker_meta.h` |
| 訊息 | `nvmsgbroker.h`、`nvds_msgapi.h` |
| DS3D | `ds3d::` 命名空間（`abi_*.h`、`nvds3d_meta.h`） |

### Stream EOS 訊息 API（`gst-nvmessage.h`）

```c
GstMessage *gst_nvmessage_new_stream_eos(GstObject *obj, guint eos_stream_id);
gboolean    gst_nvmessage_is_stream_eos(GstMessage *message);
gboolean    gst_nvmessage_parse_stream_eos(GstMessage *message, guint *eos_stream_id);
```

## 相關筆記

- [[DS640-PG-01-MetaData]]
