---
title: "DeepStream 8.0 NvTritonExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/NvTritonExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF Triton 推論 extension：TritonServer、TritonInferencerImpl 與 TritonInferenceRequest/Response codelet
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Triton
  - NVIDIA
---

NVIDIA Triton 推論元件，適用於 Triton 2.54.0（x86_64）與 2.60.0（Jetpack 7.0）。支援矩陣請見 NVIDIA Triton 官方文件。

## 元件總覽

| 元件 | 基底型別 | 用途 |
|---|---|---|
| `TritonServer` | Component | 以 Triton C API 嵌入的推論伺服器 |
| `TritonInferencerInterface` | Component | Triton 推論的介面（輔助元件） |
| `TritonInferencerImpl` | `TritonInferencerInterface` | 實作介面，向 `TritonServer` 或外部 Triton 取得推論 |
| `TritonInferenceRequest` | Codelet | 發出推論請求 |
| `TritonInferenceResponse` | Codelet | 取得推論回應並送出 |
| `TritonOptions` | — | 模型控制與序列控制選項的結構 |
| `TritonRequestReceptiveSchedulingTerm` | SchedulingTerm | inferencer 可接受新請求時才排程 Request codelet |

## TritonServer

使用 Triton C API 的推論伺服器元件。

| 參數 | 說明 | 型別 |
|---|---|---|
| `log_level` | Triton 記錄層級：0 Error、1 Warn、2 Info、3 以上 Verbose | UINT32 |
| `enable_strict_model_config` | 啟用嚴格模型設定、強制要求 config 存在；停用時 TensorRT、TensorFlow saved-model、ONNX 模型不需 config，Triton 可自行推導 | BOOL |
| `min_compute_capability` | GPU 最低 compute capability | FLOAT64 |
| `model_repository_paths` | Triton model repository 路徑清單 | STRING |
| `tf_gpu_memory_fraction` | 保留給 TensorFlow 模型的 GPU 記憶體比例 | FLOAT64 |
| `tf_disable_soft_placement_` | 控制 GPU 無對應實作時，TensorFlow 是否可改用 CPU 運算 | BOOL |
| `backend_directory_path` | Triton backend 目錄路徑 | STRING |
| `model_control_mode` | `none`：啟動時載入 repository 內所有模型；`explicit`：需要時才載入 | STRING |
| `backend_configs` | backend 設定，格式 `backend,setting=value`（選用） | STRING |

## TritonInferencerImpl

| 參數 | 說明 | 型別 |
|---|---|---|
| `server` | `TritonServer` handle；`inference_mode` 為 `Direct` 時必填（選用） | HANDLE |
| `model_name` | 執行推論的 Triton 模型名稱 | STRING |
| `model_version` | 模型版本 | INT64 |
| `max_batch_size` | 最大批次大小，需與 Triton model repository 中的值一致 | UINT32 |
| `num_concurrent_requests` | 此模型版本的最大並行請求數，用來建立請求池 | UINT32 |
| `async_scheduling_term` | 判斷回應何時就緒的 `AsynchronousSchedulingTerm` | HANDLE |
| `inference_mode` | `Direct`：需指定 `server`；`RemoteGrpc`：需以 `server_endpoint` 指向外部 Triton gRPC 伺服器 URL | STRING |
| `server_endpoint` | 外部 Triton 實例的 URL，遠端模式時必填（選用） | STRING |

## Request / Response codelet

| 元件 | 參數 |
|---|---|
| `TritonInferenceRequest` | `inferencer`（`TritonInferencerInterface` handle）、`rx`（輸入 tensor 的 receiver 清單）、`input_tensor_names`（`rx` 中依序的 tensor 名稱）、`input_binding_names`（對應 Triton config 輸入的 binding 名稱，順序同 `input_tensor_names`） |
| `TritonInferenceResponse` | `inferencer`、`output_tensor_names`（輸出 tensor 取回的順序名稱）、`output_binding_names`（模型輸出 binding，順序同前者）、`tx`（發布輸出 tensor 的單一 transmitter） |
| `TritonRequestReceptiveSchedulingTerm` | `inferencer`：用來檢查是否可接受新請求 |

## 使用要點

- 本機嵌入用 `Direct` 模式（需 `TritonServer`）；連外部伺服器用 `RemoteGrpc`。
- 典型流程：tensor 進 `TritonInferenceRequest` → inferencer 非同步推論 → `TritonInferenceResponse` 輸出 tensor。
- DeepStream 專用的 Triton 元件見 [[DS800-EXT-36-NvDsTriton]]。
