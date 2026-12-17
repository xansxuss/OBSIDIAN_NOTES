---
title: TRT 8.5.3 QSG Ch8 — Additional Resources
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/quick-start-guide/index.html#resources
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 延伸資源清單與核心詞彙表（Batch / Builder / Engine / Plan / Runtime 等）
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/QuickStartGuide
tags:
  - TensorRT
  - TensorRT-8.5.3
  - QuickStartGuide
  - nvidia
  - 詞彙表
  - 延伸資源
---

# TRT 8.5.3 QSG Ch8 — Additional Resources

**導覽**：← [[TRT853-QSG-Ch7-UsingTheTensorRTRuntimeAPI]]

---

## 延伸資源

| 資源 | 說明 |
|---|---|
| Layer Builder API（C++ / Python） | 手動逐層建構 TRT engine，最高彈性 |
| ONNX-TensorRT GitHub | 高階 ONNX 轉換介面 + Python runtime，適合早期原型 |
| TF-TRT 產品文件 | TF-TRT 完整說明 |
| NVIDIA Nsight Systems / DLProf | TensorRT 效能分析工具 |
| TensorRT 產品文件 | ONNX / Layer Builder / C++ / Legacy API |
| TensorRT OSS GitHub | 開源元件、範例程式、plugin 範例 |
| TensorRT 開發者頁面 | 下載、文章、快速參考程式碼 |

---

## 8.1 核心詞彙表

| 術語 | 說明 |
|---|---|
| **Batch** | 一批形狀相同、可並行處理的輸入資料 |
| **Builder** | TensorRT 模型最佳化器，輸入 Network Definition，輸出 Engine |
| **Dynamic Batch** | 執行期才決定 batch size（TRT 6+ 支援） |
| **Engine** | Builder 最佳化後的模型表示，用於推論執行 |
| **Explicit Batch** | 在輸入維度中明確包含 batch size（ONNX parser 要求） |
| **Framework Integration** | TRT 整合至框架（如 TensorFlow）的機制 |
| **Network Definition** | TensorRT 的模型圖表示（tensor + operator 的 DAG） |
| **ONNX** | 框架無關的模型交換格式（Open Neural Network eXchange） |
| **ONNX Parser** | 將 ONNX 模型轉換為 TRT Network Definition 的解析器 |
| **Plan** | 序列化後的最佳化 engine 檔案，可儲存再載入 |
| **Precision** | 數值精度：FP32 / FP16 / INT8 / TF32（Ampere 預設） |
| **Runtime** | 執行推論的 TensorRT 元件，支援同步/非同步執行、效能分析 |
| **TF-TRT** | TensorFlow 整合 TensorRT，最佳化相容子圖並插入 TRT engine |
