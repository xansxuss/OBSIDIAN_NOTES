---
title: "DeepStream 8.0 NvDsTritonExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsTritonExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream NvDsTriton（nvinferserver）元件與參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Triton
  - NVIDIA
---

DeepStream 的 Triton extension。Triton 推論伺服器元件本身見 [[DS800-EXT-07-NvTriton]]。

## NvDsTriton

DeepStream `nvinferserver` bin，內部管線 `queue→nvinferserver`。參數與 [[DS800-EXT-24-NvDsInference]] 的 `NvDsInferVideo` 對應：

| 參數 | 說明 | 預設 |
|---|---|---|
| `config-file-path` | 此 `nvinferserver` 實例的設定檔 | — |
| `model-engine-file` | 預先產生的序列化 engine 絕對路徑 | — |
| `batch-size` | 推論最大批次 | 1 |
| `gpu-id` | GPU ID | 0 |
| `process-mode` | 1 primary、2 secondary | 1 |
| `unique-id` | 元素唯一 ID | 15 |
| `interval` | 連續略過推論的批次數 | 0 |
| `infer-on-gie-id` | 只對此 GIE ID 產生的 metadata 推論（-1 全部） | -1 |
| `infer-on-class-ids` / `filter-out-class-ids` | 只處理／忽略指定 class ID，如 `0:2:3`、`0;2;3` | — |
| `input-tensor-meta` | 使用附在 metadata 的預處理 tensor | — |
| `output-tensor-meta` | 把輸出 tensor 附加為 buffer metadata | False |
| `output-instance-mask` | 網路輸出含 instance mask 並附加到 metadata | False |
| `raw-output-file-write` | 把原始推論輸出寫入檔案 | False |
| `video-in` / `video-out` | video（NV12、RGBA） | — |
