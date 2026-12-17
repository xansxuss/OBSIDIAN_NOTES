---
title: TensorRT 10.5.0 Support Matrix Ch01 - Features for Platforms and Software
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#platform-matrix
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Support Matrix 第 1 章：各平台支援的 CUDA、cuDNN 與功能，以及 engine 可攜性注意事項。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/SupportMatrix
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - support-matrix
---

# 1. Features for Platforms and Software

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#platform-matrix>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Support-Matrix-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[TensorRT_reference]]

## 重點

列出各平台與軟體組合下 TensorRT 10.5.0 支援的功能（表 1）。

### 表 1：各平台支援的功能

| 項目 | Linux x86-64 | Windows x64 | Linux ppc64le | Linux SBSA | JetPack |
|------|--------------|-------------|---------------|------------|---------|
| TensorRT 版本 | 10.5.x | 10.5.x | 8.5.x | 10.5.x | 10.5.x |
| 支援的 CUDA 版本 | 12.6 u1、12.5 u1、12.4 u1、12.3 u2、12.2 u2、12.1 u1、12.0 u1、11.8、11.7 u1、11.6 u2、11.5 u2、11.4 u4、11.3 u1、11.2 u2、11.1 u1、11.0 u3 | 同 Linux x86-64 | 11.8 | 12.6 u1 | 12.6 u1 |
| cuDNN（選用） | 8.9.7 | 8.9.7 | 8.6.0 | 8.9.7 | 8.9.6 |
| TensorRT Python API | 支援 | 支援 | 支援 | 支援 | 支援 |
| NvOnnxParser | 支援 | 支援 | 支援 | 支援 | 支援 |
| Loops | 支援 | 支援 | 支援 | 支援 | 支援 |

> 說明：官方原表的 CUDA 版本旁有上標腳註編號（1～28），封存頁面未保留腳註內容，故此處省略；原表欄位標頭為 10.5.x / 10.5.x / 8.5.x / 10.5.x / 10.5.x，其中 Linux ppc64le 為 **8.5.x**（該平台沒有 10.5.x）。

### 注意事項

- 序列化的 engine **不能跨平台移植**。
- 若序列化 engine 時使用了 version-compatible 旗標，它可在同一主版本內較新的 TensorRT 上執行（見 [[TRT1050-DG-Ch06-AdvancedTopics]]）。
- 若啟用 hardware compatibility 模式，engine 可在多種 GPU 架構上執行（細節取決於所用的相容層級）；否則序列化 engine 不能跨裝置移植。
- 各 NVIDIA 驅動的最低相容版本，請見 NVIDIA CUDA Release Notes。

---
上一篇：[[TRT1050-SM-Intro]]｜索引：[[tensorRT/v10.5.0/SupportMatrix/_index|索引]]｜下一篇：[[TRT1050-SM-Ch02-HardwareAndPrecision]]
