---
title: TRT 8.5.3 QSG Ch3 — The TensorRT Ecosystem
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/quick-start-guide/index.html#ecosystem
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 轉換與部署路徑生態系說明：三種轉換方式 × 三種部署目標
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/QuickStartGuide
tags:
  - TensorRT
  - TensorRT-8.5.3
  - QuickStartGuide
  - nvidia
  - 轉換
  - 部署
  - ONNX
  - TF-TRT
---

# TRT 8.5.3 QSG Ch3 — The TensorRT Ecosystem

**導覽**：← [[TRT853-QSG-Ch2-InstallingTensorRT]] | → [[TRT853-QSG-Ch4-ExampleDeploymentUsingONNX]]

---

## 核心概念：Engine

所有 TensorRT 工作流程的終點都是將模型轉換成 **engine**（最佳化後的模型表示），再部署執行。

選擇工作流程的兩大關鍵：
1. 使用的訓練框架
2. 目標部署執行期（Runtime）

---

## 3.1 五個基本步驟

TensorRT 轉換與部署的通用流程（詳見 [[TRT853-QSG-Ch4-ExampleDeploymentUsingONNX]]）：

1. **匯出模型**（Export）
2. **選擇批次大小**（Batch Size）
3. **選擇精度**（Precision）
4. **轉換模型**（Convert → engine）
5. **部署模型**（Deploy）

---

## 3.2 轉換選項

| 方法 | 適用框架 | 特點 |
|---|---|---|
| **TF-TRT** | TensorFlow | 內建 fallback：不支援的 OP 自動回退 TF 執行 |
| **ONNX 自動轉換** | TF / PyTorch / 其他 | 框架無關，all-or-nothing（所有 OP 需支援或提供 plugin） |
| **TensorRT Network API** | 任何（手動建構） | 最高效能與彈性，逐層手動搭建；需載入框架權重 |

> **ONNX 路徑**效能優於 TF-TRT，產生單一 TensorRT engine，overhead 更小。

---

## 3.3 部署選項

| 部署目標 | 說明 |
|---|---|
| **TensorFlow 內部**（搭配 TF-TRT） | 以 TF 圖執行，Python 友好，子圖插入 TRT engine |
| **TensorRT Runtime API** | 最低 overhead，最高客製化，支援 C++ 與 Python |
| **NVIDIA Triton Inference Server** | 開源推論服務平台，支援 HTTP，適合雲端部署，支援多框架與並行模型執行 |

---

## 3.4 選擇依據流程

```
使用 TensorFlow？
  ├─ 是 → 有不支援的 OP？
  │         ├─ 是 → TF-TRT（自動 fallback）
  │         └─ 否 → TF-TRT 或 ONNX 路徑皆可
  └─ 否（PyTorch / 其他）→ ONNX 路徑

部署目標：
  ├─ 最高效能 → TensorRT Runtime API
  ├─ 留在 TF 生態 → TF-TRT
  └─ 需要 HTTP 服務 / 多模型 → Triton
```
