---
title: DeepStream 7.1 Extensions Manual - NvTritonExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/NvTritonExt.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF Triton 推論擴充（Triton 2.49.0 x86 / 2.40.0 JetPack 6.1）：TritonServer、InferencerImpl（Direct / RemoteGrpc）、Request / Response codelet。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Triton
---

# DeepStream 7.1 NvTritonExt

> ⚠️ 7.1 本頁拒絕自動擷取，版本資訊取自 7.1 搜尋摘要，參數依通用版整理。

## 中繼資料

- 搭配 **Triton 2.49.0（x86_64）**、**2.40.0（JetPack 6.1）**
- UUID：`a3c95d1c-c06c-4a4e-a2f9-8d9078ab645c`

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `nvidia::triton::TritonServer` | Component | 以 Triton C API 建立 in-process server |
| `TritonInferencerInterface` | Component | 推論介面 |
| `TritonInferencerImpl` | TritonInferencerInterface | 實作（Direct / RemoteGrpc） |
| `TritonInferenceRequest` | Codelet | 送推論請求 |
| `TritonInferenceResponse` | Codelet | 取結果並發佈 |
| `TritonOptions` | — | 模型控制 / sequence 控制選項結構 |
| `TritonRequestReceptiveSchedulingTerm` | SchedulingTerm | inferencer 可接新請求時才執行 |

## 參數

### TritonServer

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `log_level` | UINT32 | 1 | 0 Error、1 Warn、2 Info、3+ Verbose |
| `enable_strict_model_config` | BOOL | true | false 時 TRT / TF saved-model / ONNX 可省略 config |
| `min_compute_capability` | FLOAT64 | 6.0 | 最低 GPU CC |
| `model_repository_paths` | 字串清單 | **必填** | 模型庫路徑 |
| `tf_gpu_memory_fraction` | FLOAT64 | 0.0 | TF 預留 GPU 記憶體比例 |
| `tf_disable_soft_placement` | BOOL | true | TF 無 GPU 實作時是否退回 CPU |
| `backend_directory_path` | STRING | "" | backend 目錄 |
| `model_control_mode` | STRING | explicit | `none` 啟動全載入、`explicit` 依需載入 |
| `backend_configs` | 字串清單 | — | `backend,setting=value` |

### TritonInferencerImpl

| 參數 | 說明 |
|------|------|
| `server` | Direct 模式必填（TritonServer handle） |
| `model_name` / `model_version` | 模型名稱 / 版本 |
| `max_batch_size` | 需與模型庫一致 |
| `num_concurrent_requests` | 同時請求池大小（預設 1） |
| `async_scheduling_term` | 結果就緒判斷 |
| `inference_mode` | `Direct`（本機 server）或 `RemoteGrpc`（外部 server） |
| `server_endpoint` | RemoteGrpc 的 gRPC URL |

### Request / Response

| 元件 | 參數 |
|------|------|
| TritonInferenceRequest | `inferencer`、`rx`、`input_tensor_names`、`input_binding_names`（順序對應） |
| TritonInferenceResponse | `inferencer`、`output_tensor_names`、`output_binding_names`、`tx` |
| TritonRequestReceptiveSchedulingTerm | `inferencer` |

> 參數表依通用版整理（通用版已對應較新 Triton 版本），7.1 頁面標示的版本為 2.49.0 / 2.40.0。

## 相關筆記

- [[DS710-EXT-35-NvDsTritonExt]] — DeepStream 層 nvinferserver 包裝
- [[DS710-PG-Gst-nvinferserver]]
