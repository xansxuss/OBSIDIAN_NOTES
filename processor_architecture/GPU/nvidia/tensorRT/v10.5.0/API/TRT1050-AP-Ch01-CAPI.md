---
title: TensorRT 10.5.0 API - C++ API 參考
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/c-api.html
author:
published:
created: 2026-11-20
description: TensorRT C++ API 官方參考文件入口：匯入、校準、建立與部署網路，支援 ONNX 匯入與程式化建構。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/API
tags:
  - TensorRT
  - C++API
  - ONNX
  - 推論引擎
---

# TensorRT C++ API 參考

## 概述

TensorRT C++ API 提供以下核心能力：

| 功能 | 說明 |
|------|------|
| **匯入（Import）** | 直接從 ONNX 格式匯入網路 |
| **校準（Calibrate）** | INT8 量化校準 |
| **建立（Generate）** | 優化並序列化推論 Engine |
| **部署（Deploy）** | 反序列化 Engine 並執行推論 |

也可透過程式化方式逐層實例化（`addConvolutionNd`、`addMatrixMultiply` 等）並設定參數與權重來建構網路。

## 官方 API 文件連結

- **C++ API Reference**：[Interface - TensorRT C++ API](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/c-api.html)
- **Developer Guide**：含端對端範例（建立與執行 Engine）→ 見 [[TRT1050-DG]] 系列筆記
- **遷移指南（8.x → 10.x）**：→ 見 [[TRT1050-AP-Ch03-MigrationGuide]]、[[TRT1050-AP-Ch04-TRT8to10PythonAPI]]、[[TRT1050-AP-Ch05-TRT8to10CAPI]]
- **Troubleshooting**：常見錯誤、FAQ 與除錯指引
- **Python API**：→ 見 [[TRT1050-AP-Ch02-PythonAPI]]

## 主要介面類別（速查）

| 介面 | 用途 |
|------|------|
| `IBuilder` | 建立 TensorRT Engine |
| `IBuilderConfig` | Engine build 設定（精度、最佳化等級、timing cache） |
| `INetworkDefinition` | 定義網路拓撲 |
| `IParser`（ONNX） | 解析 ONNX 模型 |
| `ICudaEngine` | 已優化的推論 Engine |
| `IExecutionContext` | 執行推論（持有 activation 記憶體） |
| `IRuntime` | 反序列化 Engine |
| `ILogger` | 日誌介面（需自訂實作） |
| `IProfiler` | 逐層計時介面 |
| `IGpuAllocator` | 自訂 GPU 記憶體分配器 |
| `ITimingCache` | 戰術計時快取（可序列化） |

## 相關筆記

- [[TRT1050-AP-Ch02-PythonAPI]] — Python API 參考
- [[TRT1050-AP-Ch03-MigrationGuide]] — 遷移指南總覽
- [[TRT1050-PF-Ch07-BuilderPerformance]] — Builder 效能最佳化（Timing Cache 使用）
