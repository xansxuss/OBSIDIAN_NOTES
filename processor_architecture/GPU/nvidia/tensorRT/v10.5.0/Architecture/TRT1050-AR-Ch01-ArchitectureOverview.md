---
title: TRT1050 Architecture Ch01 - Architecture Overview
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/architecture-overview.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT 架構概觀：MIG、周邊工具生態系、ONNX 整合、API 版本策略與硬體支援期限。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Architecture
tags:
  - TensorRT
  - tensorRT
  - architecture
  - nvidia
  - GPU
  - v10-5-0
  - ONNX
  - MIG
---

# TRT 10.x.x Architecture Ch01 — Architecture Overview

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/architecture-overview.html>
- 相關：[[TRT1050-AR-Ch02-Capabilities]]、[[TRT1050-AR-Ch03-HowTRTWorks]]

---

## 互補 GPU 功能

### MIG（Multi-Instance GPU）
- 適用 Ampere 架構以上 GPU
- 可將單顆 GPU 切割成多個小型 GPU，各自擁有獨立運算與記憶體資源
- 低 GPU 利用率的 TensorRT 應用可透過 MIG 提高吞吐量，幾乎不影響延遲
- 最佳切割方案視應用而定

---

## 互補軟體工具

| 工具 | 用途 |
|------|------|
| **NVIDIA Triton Inference Server** | 高階推論服務庫，支援 CPU/GPU，提供 REST/gRPC 端點與模型管理 |
| **NVIDIA DALI** | 高效能影像/音訊/影片前處理，可作為自訂算子整合至 DALI pipeline |
| **Torch-TensorRT** | PyTorch → TensorRT 編譯器，子圖加速，其餘由 Torch 原生執行 |
| **Model Optimizer** | 量化、剪枝、蒸餾統一庫，取代舊版 PyTorch/TF Quantization Toolkits |
| **NVIDIA Nsight Systems** | 效能分析工具，整合 TensorRT |
| **Nsight Deep Learning Designer** | ONNX 模型視覺化編輯、效能分析、TensorRT engine 建置 IDE |
| **NVIDIA DRIVE** | DRIVE 產品使用受限子集 TensorRT，部分 API 限 DRIVE 使用 |

---

## ONNX 整合

- TensorRT 主要透過 **ONNX 格式**匯入訓練好的模型
- 內建 ONNX parser 函式庫，向下相容至 opset 9（建議匯出至最新 opset）
- GitHub 版本支援更新的 opset，詳見 [ONNX-TensorRT operator support matrix](https://github.com/onnx/onnx-tensorrt)
- PyTorch 原生支援 ONNX export；TensorFlow 使用 `tf2onnx`
- 匯出後建議先用 **Polygraphy** 執行 constant folding，可解決許多 parser 轉換問題
- 若需修改 ONNX 模型（替換子圖、重實作不支援的 op），使用 **ONNX-GraphSurgeon**

---

## Code Analysis 工具

- Valgrind 與 Clang sanitizer 的使用方式，參見官方文件 Troubleshooting 章節

---

## API 版本規則

TensorRT 版本號遵循 **Semantic Versioning 2.0.0**（MAJOR.MINOR.PATCH）：

| 版本號 | 變更條件 |
|--------|---------|
| MAJOR | 不相容的 API 或 ABI 變更 |
| MINOR | 向下相容的新增功能 |
| PATCH | 向下相容的 bug 修正 |

> ⚠️ Semantic Versioning **不適用於序列化物件**（plan 檔案、timing cache）：
> - 重用 plan 與 timing cache 需 major.minor.patch.build 完全一致
> - Calibration cache 通常可在同 major version 內重用，但不保證跨 patch 版本

---

## 棄用政策（Deprecation Policy）

- 自 TensorRT 8.0 起實施，棄用通知刊於 Release Notes
- **C++ API**：以 `TRT_DEPRECATED_API`、`TRT_DEPRECATED_ENUM`、`TRT_DEPRECATED` macro 標示
- **Python API**：執行時會發出 deprecation warning
- 棄用後提供 **12 個月遷移期**，期間 API 仍可使用；期滿後依 semantic versioning 移除
- TensorRT 7.x 中棄用的 API，遷移期從 TensorRT 8.0 GA 發布日起算

---

## 硬體支援期限

| 架構 | 狀態 |
|------|------|
| Kepler (SM 3.x) | TRT 8.5.3 為最後支援版本，8.6 起移除 |
| Maxwell (SM 5.x) | TRT 8.5.3 為最後支援版本，8.6 起移除 |
| Pascal (SM 6.x) | TRT 8.6 起棄用 |
| Volta (SM 7.0) | TRT 10.4 為最後支援版本 |
| Turing (SM 7.5) 以上 | 目前支援 |

詳見 [[TRT1050-SM-Ch01-FeaturesForPlatformsAndSoftware]]（Support Matrix）。

---

## 支援資源

- 開發者頁面：<https://developer.nvidia.com/tensorrt>
- 社群論壇：<https://devtalk.nvidia.com/default/board/304/tensorrt/>
