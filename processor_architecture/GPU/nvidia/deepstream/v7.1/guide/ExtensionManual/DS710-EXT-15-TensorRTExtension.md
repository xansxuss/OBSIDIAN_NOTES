---
title: DeepStream 7.1 Extensions Manual - TensorRTExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/TensorrtExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF TensorRT 擴充：TensorRtInference codelet 從 ONNX 建立 / 載入 engine，DLA、FP16、batch、tensor 對應參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - TensorRT
---

# DeepStream 7.1 TensorRTExtension

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `d43f23e4-b9bf-11eb-9d18-2b7be630552b` |
| 版本 | 2.6.0 |
| 元件 | `nvidia::gxf::TensorRtInference`（Codelet） |

## TensorRtInference 參數

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `model_file_path` | STRING | — | ONNX 模型 |
| `engine_file_path` | STRING | — | engine 序列化 / 載入路徑 |
| `force_engine_update` | BOOL | false | 即使存在也重建（可能數分鐘） |
| `input_tensor_names` / `input_binding_names` | STRING 清單 | — | 輸入 tensor 名與模型 binding（順序對應） |
| `output_tensor_names` / `output_binding_names` | STRING 清單 | — | 輸出對應 |
| `pool` | Handle\<Allocator\> | — | 輸出 tensor 配置器 |
| `cuda_stream_pool` | Handle\<CudaStreamPool\> | — | CUDA stream 池 |
| `max_workspace_size` | INT64 | 67108864 | workspace（64 MB） |
| `dla_core` | INT64（選填） | GPU | DLA core，永遠啟用 GPU fallback |
| `max_batch_size` | INT32 | 1 | 第一維動態時的最大 batch |
| `enable_fp16` | BOOL | false | FP16（FP32 fallback） |
| `verbose` | BOOL | false | 詳細 log |
| `relaxed_dimension_check` | BOOL | true | 忽略大小為 1 的維度 |
| `clock` | Handle\<Clock\>（選填） | — | 發佈時間戳記 |
| `dev_id` | INT32（選填） | 0 | GPU 編號 |
| `rx` / `tx` | Handle | — | 輸入 / 輸出 |

```yaml
- name: trt
  type: nvidia::gxf::TensorRtInference
  parameters:
    model_file_path: /models/resnet18.onnx
    engine_file_path: /models/resnet18.engine
    input_tensor_names: [input]
    input_binding_names: [input_1]
    output_tensor_names: [output]
    output_binding_names: [predictions]
    pool: pool
    cuda_stream_pool: cuda_stream_pool
    enable_fp16: true
    rx: [rx]
    tx: tx
```

## 相關筆記

- [[DS710-EXT-01-CudaExtension]]
