---
title: TensorRT 10.5.0 Installation Guide Ch02 - Getting Started
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#gettingstarted
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Installation Guide 第 2 章：安裝前須知、CUDA 與 cuDNN 需求、full / lean / dispatch 三種安裝模式。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InstallGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - install-guide
---

# 2. Getting Started

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/install-guide/index.html#gettingstarted>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Installation-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]

## 安裝前須知

- 若要用 TensorRT Python API 搭配 CUDA-Python 而尚未安裝，請先參閱 NVIDIA CUDA-Python Installation Guide；並先看過 Release Notes。
- 需先安裝 **CUDA Toolkit**，支援版本：12.6 u1、12.5 u1、12.4 u1、12.3 u2、12.2 u2、12.1 u1、12.0 u1、11.8、11.7 u1、11.6 u2、11.5 u2、11.4 u4、11.3 u1、11.2 u2、11.1 u1、11.0 u3。
- **cuDNN 為選用相依**：只用來加速少數 layer；TensorRT 10.5.0 支援 cuDNN 8.9.7，lean / dispatch runtime 不使用 cuDNN。
- **cuBLAS 也是選用相依**，同樣只加速少數 layer。
- 部分 Python sample 需 TensorFlow 2.13.1（如 `efficientdet`、`efficientnet`）；PyTorch 範例測過 PyTorch ≥ 2.0；ONNX-TensorRT parser 測過 ONNX 1.16.0，支援 opset 20。
- 安裝說明預設同時裝 C++ 與 Python API；若不需要 Python，就不要安裝標示 Python 的 Debian / RPM 套件（C++ API 不依賴 Python）。

## 三種安裝模式

| 模式 | 說明 |
|------|------|
| 完整安裝（full） | 含建構 plan 檔的功能，等同 TensorRT 8.6.0 之前的 runtime。 |
| Lean runtime | 比完整安裝小很多；可載入並執行以 version-compatible 旗標建的 engine，但無法建構 plan 檔。 |
| Dispatch runtime | 記憶體用量最小，適合部署；可載入並執行以 version-compatible 旗標建、且內含 lean runtime 的 engine，同樣不能建構 plan 檔。 |

相關內容見 [[TRT1050-DG-Ch06-AdvancedTopics]]（版本相容）與 [[TRT1050-RN-Ch03-TensorRTRelease8XX]]（8.6 引入 lean / dispatch）。

---
上一篇：[[TRT1050-IG-Ch01-Overview]]｜索引：[[tensorRT/v10.5.0/InstallGuide/_index|索引]]｜下一篇：[[TRT1050-IG-Ch03-InstallingTensorRT]]
