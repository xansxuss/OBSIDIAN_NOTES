---
title: DeepStream 6.4 Extensions Manual - NvTritonExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/NvTritonExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF Triton推論擴充(x86/dGPU對應Triton 23.08、Jetson 23.11)：TritonServer、InferencerImpl(Direct/RemoteGrpc)、Request/Response codelet。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Triton
---

# DeepStream 6.4 NvTritonExt

> 6.4 相較前一版 6.3（Triton 22.03 x86 / 23.01 Jetson）升級為 **Triton 23.08（x86/dGPU）、23.11（Jetson，JetPack 6.0 DP）**。

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `nvidia::triton::TritonServer` | Component | 以 Triton C API 建立 in-process server |
| `TritonInferencerInterface` | Component | 推論介面 |
| `TritonInferencerImpl` | TritonInferencerInterface | 實作（Direct / RemoteGrpc） |
| `TritonInferenceRequest` | Codelet | 送推論請求 |
| `TritonInferenceResponse` | Codelet | 取結果並發佈 |
| `TritonRequestReceptiveSchedulingTerm` | SchedulingTerm | inferencer 可接新請求時才執行 |

## 參數

### TritonServer

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `log_level` | UINT32 | 1 | 0 Error、1 Warn、2 Info、3+ Verbose |
| `enable_strict_model_config` | BOOL | true | false 時 TRT / TF saved-model / ONNX 可省略 config |
| `min_compute_capability` | FLOAT64 | 6.0 | 最低 GPU CC |
| `model_repository_paths` | 字串清單 | **必填** | 模型庫路徑 |
| `model_control_mode` | STRING | explicit | `none` 啟動全載入、`explicit` 依需載入 |
| `backend_configs` | 字串清單 | — | `backend,setting=value` |

### TritonInferencerImpl

| 參數 | 說明 |
|------|------|
| `server` | Direct 模式必填（TritonServer handle） |
| `model_name` / `model_version` | 模型名稱 / 版本 |
| `max_batch_size` | 需與模型庫一致 |
| `num_concurrent_requests` | 同時請求池大小（預設 1） |
| `inference_mode` | `Direct`（本機 server）或 `RemoteGrpc`（外部 server） |
| `server_endpoint` | RemoteGrpc 的 gRPC URL |

### Request / Response

| 元件 | 參數 |
|------|------|
| TritonInferenceRequest | `inferencer`、`rx`、`input_tensor_names`、`input_binding_names`（順序對應） |
| TritonInferenceResponse | `inferencer`、`output_tensor_names`、`output_binding_names`、`tx` |

## 相關筆記

- [[DS640-EXT-35-NvDsTritonExt]] — DeepStream 層 nvinferserver 包裝
- [[DS640-PG-Gst-nvinferserver]]
