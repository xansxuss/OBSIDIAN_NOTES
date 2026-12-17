---
title: TensorRT 8.5.3 Developer Guide Ch01 - Introduction
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第1章：定位、搭配工具、ONNX匯入、API版本規則、棄用政策、硬體支援期限。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - developer-guide
  - v8-5-3
  - nvidia
---

# Ch01 Introduction（簡介）

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3，2024年4月）；章號與官方一致。本篇為繁體中文濃縮重點版。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

TensorRT 是 NVIDIA 的高效能推論 SDK，專注於把**已訓練完成**的網路在 NVIDIA 硬體上跑得又快又省，與 TensorFlow、PyTorch、MXNet 等訓練框架互補。安裝見 Install Guide；想快速寫出能跑 engine 的應用程式，見 Quick Start Guide。

## 1.1 本指南架構

| 章節 | 內容 |
|------|------|
| 第 1 章 | TensorRT 的發行方式、支援政策、生態系定位 |
| 第 2 章 | 功能總覽 |
| 第 3、4 章 | C++ 與 Python API 入門 |
| 第 5 章 | 內部運作（生命週期、記憶體、執行緒） |
| 第 6~12 章 | 進階功能：Advanced Topics、INT8、動態形狀、自訂層、Loop、Conditional、DLA |
| 第 13、14 章 | 效能最佳化、疑難排解 |
| 附錄 | Layer 參考 |

- Sample Support Guide 提供許多對應範例；另有針對嵌入式應用的額外範例。

## 1.2 搭配的 GPU 功能：MIG

- MIG（Multi-Instance GPU）適用 Ampere 以後的 GPU，可把一張 GPU 切成多個獨立的小 GPU。
- TensorRT 應用若 GPU 使用率不高，用 MIG 可提高整體吞吐量，對延遲影響很小。

## 1.3 搭配的軟體

| 工具 | 用途 |
|------|------|
| Triton Inference Server | 更高層的推論服務，管理多模型，提供 REST/gRPC |
| DALI | 影像/音訊/影片前處理，可整合成 TensorRT 的自訂運算子 |
| Torch-TensorRT | 把 PyTorch 模組轉成 TensorRT engine，挑出可加速子圖 |
| TensorFlow-Quantization Toolkit | 訓練與部署降精度 TF2 Keras 模型 |
| Nsight Systems | 效能分析工具 |

- TensorRT 有受限子集經 NVIDIA DRIVE 產品認證，部分 API 標註僅限 DRIVE 使用。

## 1.4 ONNX

- 匯入已訓練模型的主要方式是 ONNX 格式，隨附 ONNX parser。
- parser 向下相容到 opset 9；部署建議匯出最新可用的 opset。
- 建議流程：先用 Polygraphy 做常數摺疊解決轉換問題；必要時用 ONNX-GraphSurgeon 修改子圖（例如換成 plugin）。

## 1.5 程式碼分析工具

- 搭配 Valgrind、Clang sanitizer 的作法見 Troubleshooting 章節（[[TRT853-DG-Ch14-Troubleshooting]]）。

## 1.6 API 版本規則

- 版本號 MAJOR.MINOR.PATCH 對公開 API 與 ABI 遵循語意化版本：MAJOR 不相容變更、MINOR 向下相容新功能、PATCH 錯誤修正。
- ⚠️ 語意化版本**不涵蓋序列化物件**：重用 plan 檔與 timing cache 時，major/minor/patch/build 版本都必須一致。
- calibration cache 通常可在同一 major 版本內重用，但不保證相容。

## 1.7 棄用政策（8.0 起）

- 棄用公告寫在 Release Notes；C++ 標記 `TRT_DEPRECATED_API`/`TRT_DEPRECATED_ENUM`/`TRT_DEPRECATED`，Python 執行時發出棄用警告。
- 棄用後有 **12 個月**遷移期，期滿依語意化版本規則移除。

## 1.8 硬體支援期限

- **TensorRT 8.5.3 是最後支援 Kepler（SM 3.x）與 Maxwell（SM 5.x）的版本**，8.6 起不再支援。
- Pascal（SM 6.x）自 8.6 起列為棄用。

## 1.9 支援與回報問題

- 官方資源：<https://developer.nvidia.com/tensorrt>；另有 NVIDIA DevTalk TensorRT 論壇。
- 遇到問題依 Reporting TensorRT Issues 說明回報。

## 相關筆記

- [[TRT853-DG-Ch02-TensorRTCapabilities]]
