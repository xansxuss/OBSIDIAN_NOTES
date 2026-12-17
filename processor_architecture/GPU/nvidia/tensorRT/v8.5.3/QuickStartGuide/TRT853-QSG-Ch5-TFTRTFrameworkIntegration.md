---
title: TRT 8.5.3 QSG Ch5 — TF-TRT Framework Integration
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/quick-start-guide/index.html#framework-integration
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TF-TRT 整合說明：在 TensorFlow 內部嵌入 TensorRT 最佳化引擎
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/QuickStartGuide
tags:
  - TensorRT
  - TensorRT-8.5.3
  - QuickStartGuide
  - nvidia
  - TF-TRT
  - TensorFlow
  - 框架整合
---

# TRT 8.5.3 QSG Ch5 — TF-TRT Framework Integration

**導覽**：← [[TRT853-QSG-Ch4-ExampleDeploymentUsingONNX]] | → [[TRT853-QSG-Ch6-ONNXConversionAndDeployment]]

---

## TF-TRT 是什麼

**TF-TRT**（TensorFlow + TensorRT 整合）：在 TensorFlow 內部嵌入 TensorRT 最佳化的高階 Python 介面。

特點：
- 直接操作 TensorFlow SavedModel，不需要 ONNX 格式
- 分析模型後，將**支援的子圖**交給 TensorRT 轉為 engine
- **不支援的 OP 自動 fallback** 由 TensorFlow 執行
- 轉換後的模型仍可像一般 TF 模型一樣用 Python 執行

---

## 轉換流程（Notebook 示範）

以 Keras ResNet-50 為例（`keras.applications`）：

1. 載入 Keras ResNet-50 預訓練模型
2. 使用 TF-TRT 轉換（`TrtGraphConverterV2`）
3. 在 TF-TRT Python runtime 執行推論

---

## 適用場景

| 情況 | 建議 |
|---|---|
| 有不支援 TRT OP 的模型 | TF-TRT（fallback 自動處理） |
| 希望留在 TF 生態系 | TF-TRT |
| 追求最高效能 | ONNX 路徑或 TRT Runtime API |

---

> 詳細步驟參見官方 Jupyter Notebook（TF-TRT Integration Tutorial）
