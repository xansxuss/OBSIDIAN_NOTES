---
title: TensorRT 10.5.0 Developer Guide Ch01 - Introduction
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#overview
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 1 章：TensorRT 的定位、搭配工具、ONNX 匯入、API 版本與棄用政策、硬體支援期限。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/DeveloperGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - developer-guide
---

# 1. Introduction（簡介）

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#overview>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致。本篇為繁體中文濃縮重點版，完整內容請見官方頁面；官方 PDF 未能取得，故此資料夾無 PDF。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

- TensorRT 是 NVIDIA 的高效能推論（inference）SDK，專注於把「已訓練完成」的網路在 NVIDIA 硬體上跑得又快又省，與 TensorFlow、PyTorch、MXNet 等訓練框架互補。
- 安裝請看 Install Guide；想快速寫出能跑 engine 的應用程式，請看 Quick Start Guide。

## 1.1 本指南架構

| 章節 | 內容 |
|------|------|
| 第 1 章 | TensorRT 的發行方式、支援政策，以及在開發生態系中的位置 |
| 第 2 章 | 功能總覽 |
| 第 3、4 章 | C++ 與 Python API 入門 |
| 後續章節 | 進階功能 |
| 附錄 | 各 layer 參考與常見問題（FAQ） |

## 1.2 範例程式

- Sample Support Guide 提供許多與本指南對應的範例；另有針對嵌入式應用的額外範例。

## 1.3 搭配的 GPU 功能：MIG

- MIG（Multi-Instance GPU）適用於 Ampere 以後的 GPU，可把一張 GPU 切成多個較小的 GPU，各有專屬的運算與記憶體切片，彼此獨立執行。
- 若 TensorRT 應用的 GPU 使用率不高，用 MIG 可提高整體吞吐量（throughput），對延遲幾乎沒有影響；最佳切法取決於應用本身。

## 1.4 搭配的軟體

| 工具 | 用途 |
|------|------|
| Triton Inference Server | 更高層的推論服務，可管理多個模型，提供 REST / gRPC 端點 |
| DALI | 影像、音訊、影片的高效能前處理；TensorRT 推論可整合成 DALI pipeline 的自訂運算子 |
| Torch-TensorRT | 把 PyTorch 模組轉成 TensorRT engine：挑出可加速的子圖交給 TensorRT，其餘仍由 Torch 執行，結果仍是一般的 PyTorch 模組 |
| TensorFlow-Quantization Toolkit | 訓練與部署降精度的 TF2 Keras 模型，可轉成 ONNX 與 TensorRT engine |
| PyTorch Quantization Toolkit | 訓練降精度的 PyTorch 模型，再匯出給 TensorRT 最佳化 |
| Nsight Systems、DLProf | 與 TensorRT 整合的效能分析工具 |

- TensorRT 有一個受限的子集經 NVIDIA DRIVE 產品認證；部分 API 標註為「僅限 DRIVE 使用」，一般情況不支援。

## 1.5 ONNX

- TensorRT 匯入訓練好模型的主要方式是 ONNX 交換格式，並隨附 ONNX parser。
- parser 盡可能向下相容到 opset 9；GitHub 上的版本可能支援更新的 opset，部署時建議匯出為最新可用的 ONNX opset。
- PyTorch 原生支援匯出 ONNX；TensorFlow 建議用 tf2onnx。
- 匯出後的建議流程：
  1. 先用 Polygraphy 做常數摺疊（constant folding），常能解決 parser 的轉換問題。
  2. 必要時再修改 ONNX 模型，例如把子圖換成 plugin，或用其他運算重寫不支援的運算；可用 ONNX-GraphSurgeon 協助。

## 1.6 程式碼分析工具

- 搭配 Valgrind、Clang sanitizer 的作法，請看 Troubleshooting 章節。

## 1.7 API 版本規則

- 版本號 MAJOR.MINOR.PATCH 對公開 API 與函式庫 ABI 遵循 Semantic Versioning 2.0.0：
  1. MAJOR：不相容的 API / ABI 變更
  2. MINOR：向下相容的新功能
  3. PATCH：向下相容的錯誤修正
- 注意：語意化版本**不涵蓋序列化物件**。重複使用 plan 檔與 timing cache 時，major、minor、patch、build 版本都必須一致（安全執行環境有少數例外）。
- calibration cache 通常可在同一個 major 版本內重用，但不保證相容。

## 1.8 棄用政策（8.0 起）

- 棄用公告會寫在 Release Notes。
- C++ API 的標記：函式用 `TRT_DEPRECATED_API`，enum 用 `TRT_DEPRECATED_ENUM`，其他位置用 `TRT_DEPRECATED`，並附註棄用時間。
- Python API 的棄用方法與類別，執行時會發出棄用警告。
- 棄用後有 12 個月的遷移期，期間 API 與工具仍可使用；期滿後依語意化版本規則移除。
- TensorRT 7.x 時期棄用的項目，12 個月從 8.0 GA 發行日開始算。

## 1.9 硬體支援期限

- TensorRT 8.5.3 是最後支援 Kepler（SM 3.x）與 Maxwell（SM 5.x）的版本，8.6 起不再支援。
- Pascal（SM 6.x）自 8.6 起列為棄用。

## 1.10 支援與 1.11 回報問題

- 官方資源：<https://developer.nvidia.com/tensorrt>（部落格、範例等），另有 NVIDIA DevTalk 的 TensorRT 論壇。
- 遇到問題請依 Reporting TensorRT Issues 的說明回報。

---
上一篇：[[TRT1050-DG-Intro]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch02-TensorRTSCapabilities]]
