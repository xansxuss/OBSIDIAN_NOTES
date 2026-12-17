---
title: TensorRT 10.5.0 API - Python API 參考
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/python-api.html
author:
published:
created: 2026-11-20
description: TensorRT Python API 官方參考文件入口：解析模型、建立與執行 PLAN 推論引擎。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/API
tags:
  - TensorRT
  - PythonAPI
  - ONNX
  - 推論引擎
---

# TensorRT Python API 參考

## 概述

TensorRT Python API 適合以下使用情境：

| 使用情境 | 說明 |
|---------|------|
| Python 開發環境 | 完整對應 C++ API 功能，以 Python 語法呼叫 |
| 快速實驗 | 解析模型（如 ONNX）、調整設定、驗證精度 |
| PLAN 建立與執行 | Build Engine → 序列化 → 反序列化 → 推論 |

## 官方 API 文件連結

- **Python API Reference**：[Interface - TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/python-api.html)
- **Developer Guide**：含端對端 Python 範例 → 見相關 InferenceLibrary 系列筆記
- **遷移指南（8.x → 10.x）**：→ 見 [[TRT1050-AP-Ch04-TRT8to10PythonAPI]]
- **效能最佳化**：→ 見 [[TRT1050-PF-Ch05-OverheadLayerOptimization]]（Python 效能注意事項）
- **C++ 對應版本**：→ 見 [[TRT1050-AP-Ch01-CAPI]]

## Python API 與 C++ API 對應

| 功能 | C++ | Python（tensorrt 模組） |
|------|-----|------------------------|
| Builder | `IBuilder` | `trt.Builder` |
| Config | `IBuilderConfig` | `trt.BuilderConfig` |
| Network | `INetworkDefinition` | `trt.INetworkDefinition` |
| ONNX Parser | `nvonnxparser::IParser` | `trt.OnnxParser` |
| Engine | `ICudaEngine` | `trt.ICudaEngine` |
| Execution Context | `IExecutionContext` | `trt.IExecutionContext` |
| Runtime | `IRuntime` | `trt.Runtime` |
| Logger | `ILogger` | `trt.ILogger` |

## 效能注意事項

- Build 時間瓶頸在最佳化本身，API 呼叫開銷可忽略
- 推論延遲與 C++ API 幾乎相同
- 輸入 buffer 建議使用 `pycuda` 或 `cupy`（支援 Python Buffer Protocol）
- 追求最高效能：用 `pycuda.driver.pagelocked_empty()` 分配 Pinned Memory

## 相關筆記

- [[TRT1050-AP-Ch01-CAPI]] — C++ API 對應參考
- [[TRT1050-AP-Ch04-TRT8to10PythonAPI]] — Python API 8.x → 10.x 遷移
