---
title: TensorRT 10.5.0 Quick Start Guide Ch03 - The TensorRT Ecosystem
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#ecosystem
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Quick Start Guide 第 3 章：基本工作流程、轉換與部署選項及選擇方式。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/QuickStartGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - quick-start-guide
---

# 3. The TensorRT Ecosystem

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#ecosystem>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Quick-Start-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 重點

TensorRT 可處理多種轉換與部署流程，哪一種最適合取決於你的使用情境；所有流程都要先把模型轉成最佳化的表示，也就是 **engine**。建構工作流程，就是選對部署選項與建 engine 的參數組合。

## 3.1 基本工作流程

轉換並部署模型的基本步驟（官方文字寫「五個步驟」，但只列出四項）：

1. 匯出模型（Export）
2. 選擇精度（Select a precision）
3. 轉換模型（Convert）
4. 部署模型（Deploy）

下一章（[[TRT1050-QS-Ch04-ExampleDeploymentUsingONNX]]）以 ResNet-50 走一遍：用 ONNX 轉換加上 TensorRT 獨立 runtime。

> 語言修正：官方此處的 "five basic steps" 與實際列出的四項不符，應為 "four basic steps"（可視為原文小疏漏；重點是這四個步驟）。

## 3.2 轉換與部署選項

TensorRT 生態分兩部分：(1) 把模型轉成最佳化 TensorRT engine 的各種路徑；(2) 部署最佳化 engine 時可選的 runtime。

### 3.2.1 轉換

| 方式 | 特性 |
|------|------|
| Torch-TensorRT | PyTorch 整合：提供轉換與高階 runtime API；TensorRT 不支援的運算子可退回 PyTorch 實作 |
| 自動 ONNX 轉換（`.onnx`） | 效能較好；與框架無關（TensorFlow、PyTorch 等）；透過 TensorRT API 或 `trtexec` 轉換；**全有或全無**——模型所有運算都須被 TensorRT 支援（或以 plugin 提供） |
| 以 TensorRT API 手動建網路（C++ / Python） | 效能與客製化程度最高：用 TensorRT 運算逐一重建與目標模型相同的網路，再從框架匯出權重載入（見 [[TRT1050-DG-Ch03-TheCppAPI]]、[[TRT1050-DG-Ch04-ThePythonAPI]]） |

### 3.2.2 部署

| 方式 | 特性 |
|------|------|
| 在 PyTorch 內部署 | Torch-TensorRT 轉換結果是插入 TensorRT 運算的 PyTorch 圖，可像一般 PyTorch 模型以 Python 執行 |
| TensorRT 獨立 runtime API | 額外負擔最低、控制最細；不原生支援的運算子要用 plugin 實作（有預寫 plugin 函式庫）；最常見路徑是由框架匯出 ONNX |
| NVIDIA Triton Inference Server | 開源推論服務軟體，可部署各框架（TensorFlow、TensorRT、PyTorch、ONNX Runtime、自訂）的模型，來源可為本機或雲端儲存，執行於 GPU / CPU 基礎設施（雲端、資料中心、邊緣）；有並行模型執行等特色 |

你的部署選擇會決定轉換所需的步驟。

## 3.3 選擇適合的工作流程

兩個最重要的因素：(1) 使用的框架；(2) 偏好的 TensorRT runtime。各 runtime 的比較請看隨本指南附的 Jupyter notebook「Understanding TensorRT Runtimes」。

---
上一篇：[[TRT1050-QS-Ch02-InstallingTensorRT]]｜索引：[[tensorRT/v10.5.0/QuickStartGuide/_index|索引]]｜下一篇：[[TRT1050-QS-Ch04-ExampleDeploymentUsingONNX]]
