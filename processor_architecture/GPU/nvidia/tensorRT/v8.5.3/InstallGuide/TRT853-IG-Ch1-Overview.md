---
title: TRT 8.5.3 安裝指南 Ch1 — 概述
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/install-guide/index.html#overview
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 核心架構概述：C++ 推論函式庫、網路定義 API、Graph 最佳化、混合精度支援
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/InstallGuide
tags:
  - TensorRT
  - TRT8.5.3
  - 安裝指南
  - 推論引擎
  - NVIDIA
---

# TRT 8.5.3 安裝指南 Ch1 — 概述

> 導覽：[[TRT853-IG-Abstract|← 摘要]] | [[TRT853-IG-Ch2-GettingStarted|Ch2 開始準備 →]]

## 1. TensorRT 概述

### 核心定位

TensorRT 是 NVIDIA 提供的 **C++ 推論函式庫**，專為 NVIDIA GPU 上的高效能深度學習推論而設計。

主要功能流程：

1. 接收已訓練的網路（網路定義 + 訓練好的參數）
2. 生成高度最佳化的 **Runtime Engine**
3. 在 GPU 上執行推論

### API 介面

| API | 說明 |
|-----|------|
| C++ API | 原生 C++ 介面，效能最佳 |
| Python API | Python 包裝，方便快速開發 |
| Network Definition API | 以程式碼定義網路結構 |
| Parsers（解析器） | 載入預建模型（ONNX、UFF、Caffe） |

### 最佳化技術

- **Graph 最佳化**：移除冗餘節點、化簡計算圖
- **層融合（Layer Fusion）**：合併相鄰層減少記憶體存取
- **Kernel 自動選擇**：針對目標 GPU 選擇最快的核心實作

### 支援架構

| GPU 架構 | 混合精度支援 |
|----------|------------|
| Kepler | 基本推論 |
| Pascal | FP16 混合精度 |
| Volta | FP16、INT8 |
| Turing | FP16、INT8、Tensor Core |
| Ampere | FP16、INT8、BF16、TF32 |
| Hopper | FP8、FP16、INT8、BF16、TF32 |

> 所有 Kepler 以上的 GPU 皆可使用 TensorRT 執行推論。
