---
title: "DeepStream 8.0 TensorRTExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/TensorrtExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF TensorRT extension：TensorRtInference codelet 的模型／engine 路徑、tensor 綁定與 FP16/DLA 參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - TensorRT
  - NVIDIA
---

把輸入 tensor 送進 TensorRT 做推論的 extension。支援矩陣請見 NVIDIA TensorRT 官方文件，概念見 [[tensorRT]]。

## TensorRtInference（Codelet）

| 參數 | 說明 | 預設 |
|---|---|---|
| `model_file_path` | 要載入的 ONNX 模型路徑 | — |
| `engine_file_path` | 序列化／載入的 engine 檔路徑 | — |
| `force_engine_update` | 不論是否已有 engine 檔都重新轉換（可能需數分鐘） | false |
| `input_tensor_names` | 依序餵入模型的輸入 tensor 名稱 | — |
| `input_binding_names` | 模型中的輸入 binding 名稱，順序同上 | — |
| `output_tensor_names` | 依序取回的輸出 tensor 名稱 | — |
| `output_binding_names` | 模型輸出 binding 名稱，順序同上 | — |
| `pool` | 輸出 tensor 的 Allocator | — |
| `cuda_stream_pool` | 配置 CUDA stream 的 `CudaStreamPool` | — |
| `max_workspace_size` | 工作空間大小（bytes） | 67108864（64MB） |
| `dla_core` | 使用的 DLA 核心，一律允許回退 GPU；預設僅用 GPU（選用） | — |
| `max_batch_size` | 第一維為動態且作為 batch 時的最大批次 | 1 |
| `enable_fp16` | 啟用 FP16 推論（FP32 回退） | false |
| `verbose` | 在主控台輸出詳細記錄 | false |
| `relaxed_dimension_check` | 檢查輸入 tensor 維度時忽略大小為 1 的維度 | true |
| `clock` | 發布時間用的 Clock（選用） | — |
| `dev_id` | 在哪個裝置建立 CUDA stream（選用） | 0 |
| `rx` | 接收輸入 tensor 的 Receiver 清單 | — |
| `tx` | 發布輸出 tensor 的 Transmitter | — |

相關：[[DS800-EXT-07-NvTriton]]（Triton 版本）。
