---
title: DeepStream 7.1 Gst-nvinferserver 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvinferserver.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvinferserver Triton 推論插件：運作模式、支援 backend、protobuf 設定檔結構、gRPC 設定、IInferCustomProcessor 與 LSTM / ensemble。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvinferserver
  - Triton
  - 推論
---

# DeepStream 7.1 Gst-nvinferserver 插件

## 一、功能概述

- 使用 **NVIDIA Triton Inference Server**（Release 2.49.0 / NGC 容器 24.08）對批次幀進行推論
- 支援 Jetson 與 dGPU（x86）
- 接收上游批次 NV12/RGBA 緩衝區；底層函式庫 `libnvds_infer_server` 負責前處理與輸出解析

## 二、輸入 / 輸出

| 方向 | 內容 |
|------|------|
| 輸入 | 帶 NvDsBatchMeta 的 Gst Buffer；model repository 根目錄（`model_repo.root`）；gRPC 端點（`grpc.url`）；含 `config.pbtxt` 的模型目錄 |
| 輸出 | 原 Gst Buffer + 依設定附加 `NvDsObjectMeta` / `NvDsClassifierMeta` / `NvDsInferSegmentationMeta` / `NvDsInferTensorMeta` |

## 三、運作模式

| 模式 | 說明 |
|------|------|
| Primary | 整張幀推論 |
| Secondary | 處理上游 metadata 中的物件；上游有 tracker 且為 async 模式時，結果依物件 ID 快取，**物件為新出現或 BBox 面積增加 ≥ 20%** 時才重新推論 |
| 前處理 tensor 輸入 | 跳過內部前處理，直接將 nvdspreprocess 的 `GstNvDsPreProcessBatchMeta` tensor 送入 Triton；以 `input_tensor_from_meta` 啟用 |

支援網路：多類別偵測、多標籤分類、分割。

## 四、Triton 連線方式

| 模式 | 說明 |
|------|------|
| C-API（內嵌） | Triton 以函式庫形式在同一 process 內執行（`model_repo` 設定） |
| gRPC | Triton 為獨立 process，插件以 gRPC 溝通（DS 6.0 起）；DS 6.2 起可與本機 Triton 共用 CUDA buffer |

### gRPC 設定

| 欄位 | 說明 |
|------|------|
| `url` | 伺服器位址與埠，例 `localhost:8001` |
| `enable_cuda_buffer_sharing` | 與本機 Triton 共用輸入 CUDA buffer；預設 false；**僅 x86 dGPU**，且 Triton 必須在同一台機器 |

## 五、支援 Backend

| 平台 | Backend |
|------|---------|
| dGPU | TensorRT（plan）、TensorFlow（GraphDef/SavedModel）、TF-TRT、ONNX Runtime、ONNX-TRT、PyTorch |
| Jetson | TensorRT、TensorFlow、ONNX Runtime（不含 PyTorch） |

## 六、設定檔結構（protobuf 文字格式）

定義檔：`nvdsinferserver_plugin.proto`、`nvdsinferserver_config.proto`

```
PluginControl
├── infer_config      (InferenceConfig)
│   ├── unique_id / gpu_ids / max_batch_size
│   ├── backend       (BackendParams)
│   │   ├── inputs / outputs / output_mem_type
│   │   └── triton    (TritonParams)
│   │       ├── model_name / version
│   │       ├── model_repo { root, log_level, backend_dir, 記憶體池, backend_configs }
│   │       └── grpc { url, enable_cuda_buffer_sharing }
│   ├── preprocess    (PreProcessParams) 或 input_tensor_from_meta
│   ├── postprocess   (PostProcessParams)
│   ├── custom_lib / extra / lstm / clip_object_outside_roi
├── input_control     (InputControl)
└── output_control    (OutputControl)
```

### 主要訊息欄位

| 訊息 | 欄位 |
|------|------|
| `PreProcessParams` | `network_format`、`tensor_order`、`tensor_name`、`frame_scaling_hw`、`frame_scaling_filter`、`maintain_aspect_ratio`、`symmetric_padding`、`normalize { scale_factor, channel_offsets, mean_file }` |
| `PostProcessParams` | `labelfile_path` + 擇一 `process_type`：`detection` / `classification` / `segmentation` / `other` / `triton_classification` |
| `InputControl` | `process_mode`、`operate_on_gie_id`、`operate_on_class_ids`、`interval`、`async_mode`、`object_control`、`secondary_reinfer_interval` |
| `OutputControl` | `output_tensor_meta`、`detect_control`、`classifier_type` |
| `ExtraControl` | 例：`output_buffer_pool_size` |

前處理公式：`output = scale_factor × (pixel − mean)`，pixel 為 uint8 [0, 255]。

### 設定範例（骨架）

```protobuf
infer_config {
  unique_id: 1
  gpu_ids: [0]
  max_batch_size: 4
  backend {
    triton {
      model_name: "my_detector"
      version: -1
      model_repo { root: "../../triton_model_repo" log_level: 2 }
      # 或改用 gRPC：
      # grpc { url: "localhost:8001" }
    }
  }
  preprocess {
    network_format: IMAGE_FORMAT_RGB
    tensor_order: TENSOR_ORDER_LINEAR
    normalize { scale_factor: 0.0039215697906911373 }
  }
  postprocess {
    labelfile_path: "labels.txt"
    detection { num_detected_classes: 4 }
  }
}
input_control { process_mode: PROCESS_MODE_FULL_FRAME interval: 0 }
output_control { output_tensor_meta: false }
```

## 七、GObject 屬性

批次大小、process mode、unique ID、operate-on GIE ID 與 class IDs（僅 secondary）、推論 interval、原始輸出 callback。**GObject 屬性會覆蓋設定檔值**。

## 八、進階功能

| 功能 | 說明 |
|------|------|
| `IInferCustomProcessor` | 自訂處理介面：額外多輸入 tensor 前處理、多串流 LSTM 迴圈、自訂輸出解析並附加 metadata |
| 自訂解析 | 宣告於 `sources/includes/nvdsinfer_custom_impl.h` |
| LSTM（Beta） | 限 batch size 1、單一串流；`lstm { loops { input, output, init_const } }`；設定格式未來可能變動 |
| Ensemble | 可在 Triton custom backend 內做前/後處理；支援 CUDA GPU buffer 輸入與 RGB/BGR/Gray 格式 |

## 九、平台差異

| 項目 | dGPU | Jetson |
|------|------|--------|
| 主機原生執行（不用 Docker） | ❌ 不支援 | ✅ 支援 |
| Docker | ✅ | ✅（DS 6.0 起） |
| 預設 `min_compute_capacity` | 6.0 | 5.0 |
| 幀縮放預設硬體 | GPU | VIC |
| 預設 `backend_dir` | 依平台不同 | 依平台不同 |

參考範例：`deepstream-segmentation-test`、`deepstream-infer-tensor-meta-test`。

## 相關筆記

- [[DS710-PG-Gst-nvinfer]] — TensorRT 推論插件
- [[DS710-GS-Ch4-Quickstart]] — Triton 容器與 `triton_backend_setup.sh`
- [[DS800-PG-Gst-nvinferserver]] — DS 8.0 版本（可對照）
