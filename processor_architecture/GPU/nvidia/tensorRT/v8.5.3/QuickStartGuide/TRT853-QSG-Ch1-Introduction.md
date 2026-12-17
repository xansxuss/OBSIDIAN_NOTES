---
title: TRT 8.5.3 QSG Ch1 — Introduction
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/quick-start-guide/index.html#introduction
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 簡介：推論最佳化 SDK 核心概念與本指南章節概覽
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/QuickStartGuide
tags:
  - TensorRT
  - TensorRT-8.5.3
  - QuickStartGuide
  - nvidia
  - 推論最佳化
---

# TRT 8.5.3 QSG Ch1 — Introduction

**導覽**：← [[TRT853-QSG-Abstract]] | → [[TRT853-QSG-Ch2-InstallingTensorRT]]

---

## TensorRT 是什麼

NVIDIA TensorRT 是一款**深度學習推論最佳化 SDK**，包含：
- **推論最佳化器**：針對已訓練模型進行最佳化
- **執行期**（Runtime）：執行最佳化後的模型

在你的框架完成訓練後，透過 TensorRT 可獲得更高的吞吐量（throughput）與更低的延遲（latency）。

> 典型工作流程：訓練框架（TensorFlow/PyTorch/...）→ TensorRT 轉換 → 高效推論

## 本指南章節概覽

| 章節 | 主題 |
|---|---|
| Ch2 Installing TensorRT | 多種安裝方式（Container / Debian / pip） |
| Ch3 TensorRT Ecosystem | 轉換與部署路徑的選擇流程 |
| Ch4 Example Deployment Using ONNX | ONNX 轉換部署的五個基本步驟實作 |
| Ch5 TF-TRT Framework Integration | TensorFlow 與 TRT 整合（TF-TRT）簡介 |
| Ch6 ONNX Conversion and Deployment | TF/PyTorch 匯出 ONNX 與 trtexec 轉換 |
| Ch7 Using the TensorRT Runtime API | C++ 與 Python API 推論實作教學 |
| Ch8 Additional Resources | 詞彙表與延伸資源 |

## 相關連結

- NVIDIA Triton™ Inference Server Quick Start：高階應用部署工具
