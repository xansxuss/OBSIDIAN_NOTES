---
title: TensorRT 8.5.3 Release Notes Ch1 - TensorRT Release 8.x.x
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/release-notes/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-12-15
description: TRT 8.5.3 Release Notes 第一章（官方僅此單一章節）：新功能、修復問題、棄用項目、相容版本矩陣，8.5.3為Kepler/Maxwell最後支援版。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/ReleaseNotes
tags:
  - TensorRT
  - ReleaseNotes
  - v8.5.3
---

# TRT 8.5.3 Release Notes — Ch1 TensorRT Release 8.x.x

> 官方文件（DI/RN-08624-001_v8.5.3）本身只有單一章節「Chapter 1. TensorRT Release 8.x.x」，底下以「1.1 TensorRT Release 8.5.3」等小節記錄各個 8.x 點版本的異動，故本筆記不另外拆分章節。適用平台：x86 Linux、Windows、JetPack（此版本開始納入 Arm 架構的 CPU 核心以支援 SBSA，Server Base System Architecture）。

相關筆記：[[TRT853-DG-Ch01-Introduction]]、[[TRT853-IG-Ch1-Overview]]

## 一、1.1 TensorRT Release 8.5.3 重點摘要

### 新功能與強化

- `IBuilderConfig` 新增 **`setRuntimePlatform`** API，用於強化跨平台（cross-platform）編譯引擎的支援——可在建置階段就指定引擎將部署的目標執行平台，而不必在同一台機器上編譯。

### 修復問題

- INT8 融合多頭注意力（Fused MHA）外掛新增對序列長度 64 與 96 的支援。
- 修正內部 slot 初始化不正確的問題（`properly initialize the slots used internally`）。
- 修正 Matrix Multiply 水平融合（horizontal fusion）階段處理含 bias 的兩層融合時，bias 融合邏輯錯誤導致的精度問題。

### 棄用與移除項目

- **TensorRT 8.5.3 是最後一個支援 NVIDIA Kepler（SM 3.x）與 NVIDIA Maxwell（SM 5.x）架構 GPU 的版本**——這兩個架構將於 TensorRT 8.6 起不再支援；NVIDIA Pascal（SM 6.x）架構則從 TensorRT 8.6 起列為棄用（deprecated，尚可用但官方已預告未來移除）。
- 下一個 TensorRT 版本（8.6）將停止支援 CUDA Toolkit 10.2。

### 相容性（Compatibility）

TensorRT 8.5.3 經過測試，相容以下軟體版本：

| 組件 | 版本 |
|------|------|
| cuDNN | 8.6.0 |
| TensorFlow | 1.15.5 |
| PyTorch | 1.11.0 |
| ONNX | 1.12.0 |
| CUDA | 11.4 / 11.6 / 11.7 / 11.8 |

## 二、與其他版本 Release Notes 的對照脈絡

- **TensorRT 8.5.2**（前一版）：當時的棄用公告是「8.5 是 Kepler 最後支援版，Maxwell 支援將於 TensorRT 9.0 移除」；8.5.3 的公告已經**提前**把 Maxwell 也一併劃入最後支援版（即棄用時程較原計畫提前），這點在比對兩版 Release Notes 內容時特別值得留意版本間政策變動。
- 本篇經確認**不含**任何 TensorRT 8.5.3 的「Known Issues（已知問題）」章節內容對應的具體條目，若使用者在實際部署時遇到問題，建議對照官方頁面上的 Functional/Performance 已知問題清單（本次整理時官方頁面內容已被導向至更新版本文件，無法逐條取得最新保留的 8.5.3 已知問題原文）。

## 相關筆記

- [[TRT853-DG-Ch01-Introduction]]（Developer Guide 第一章，同樣提及 Kepler/Maxwell 支援政策與語意化版本規則）
- [[TRT853-IG-Ch1-Overview]]（Install Guide，CUDA/cuDNN 版本需求對照）
