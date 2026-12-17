---
title: TensorRT 10.5.0 Support Matrix Ch05 - ONNX Operator Support
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#supported-ops
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Support Matrix 第 5 章：ONNX 運算子支援清單的出處。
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

# 5. ONNX Operator Support

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#supported-ops>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Support-Matrix-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[TensorRT_reference]]

## 重點

TensorRT 支援的 ONNX 運算子清單，請見官方的 ONNX operator support 頁面（GitHub 上的 onnx-tensorrt 專案維護）；ONNX-TensorRT parser 測試過 ONNX 1.16.0、支援 opset 20（見 [[TRT1050-IG-Ch02-GettingStarted]]）。不支援的運算子可用 plugin 補上（見 [[TRT1050-DG-Ch10-ExtendingTensorRTWithCustomLayers]]）。

---
上一篇：[[TRT1050-SM-Ch04-SoftwareVersionsPerPlatform]]｜索引：[[tensorRT/v10.5.0/SupportMatrix/_index|索引]]｜下一篇：[[TRT1050-SM-Notices]]
