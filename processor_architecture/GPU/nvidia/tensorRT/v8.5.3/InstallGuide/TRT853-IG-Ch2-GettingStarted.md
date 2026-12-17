---
title: TRT 8.5.3 安裝指南 Ch2 — 安裝前置需求
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/install-guide/index.html#gettingstarted
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 8.5.3 安裝前必知：CUDA 版本清單、cuDNN 8.6.0、Python/ONNX/PyTorch 相容性需求
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/InstallGuide
tags:
  - TensorRT
  - TRT8.5.3
  - 安裝指南
  - CUDA
  - cuDNN
  - 環境設定
---

# TRT 8.5.3 安裝指南 Ch2 — 安裝前置需求

> 導覽：[[TRT853-IG-Ch1-Overview|← Ch1 概述]] | [[TRT853-IG-Ch3-Installing|Ch3 安裝 →]]

## 2. 開始準備（Getting Started）

安裝前必須確認以下相依套件與版本相容性。

## 2.1 CUDA 版本需求

TensorRT 8.5.3 支援以下 CUDA 版本：

| CUDA 版本 |
|-----------|
| 11.8 |
| 11.7 update 1 |
| 11.6 update 2 |
| 11.5 update 2 |
| 11.4 update 4 |
| 11.3 update 1 |
| 11.2 update 2 |
| 11.1 update 1 |
| 11.0 update 1 |
| 10.2 |

> 安裝前請先確認 CUDA Toolkit 已正確安裝。

## 2.2 cuDNN 需求

- **必要版本**：cuDNN 8.6.0
- cuDNN 是 TensorRT 的 **執行時期必要相依**，安裝前務必確認已安裝。

## 2.3 框架與工具版本

| 套件 | 測試版本 |
|------|---------|
| TensorFlow（UFF 匯出用） | 1.15.5 |
| TensorFlow（部分 Python 範例） | 2.5.1 |
| PyTorch | 1.11.0（可能相容更早版本） |
| ONNX parser（opset 16） | 1.12.0 |

## 2.4 Python API 注意事項

- 使用 TensorRT Python API 時，若系統未安裝 PyCUDA，請參考 [[TRT853-IG-Ch6-InstallingPyCUDA|Ch6 安裝 PyCUDA]]
- **cuDNN 版本衝突**：若目標系統上同時有 TensorRT 與訓練框架，建議使用相同版本的 cuDNN；否則需小心管理並排安裝。

## 2.5 安裝範圍說明

- 預設安裝包含 **C++ API 與 Python API**
- 若只需 C++ API，可不安裝標記為 Python 的 Debian/RPM 套件或 `.whl` 檔案
- 要從 TensorFlow 匯出 UFF 格式，需額外安裝 `uff` whl 檔案
