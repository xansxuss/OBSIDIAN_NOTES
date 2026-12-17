---
title: TensorRT 10.5.0 Sample Support Guide Ch08 - Other Features
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#other-features
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Sample Support Guide 第 8 章：其他功能 sample（具名維度、Progress Monitor、Python plugin、weight-stripping、NonZero、aliased I/O）。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/SampleSupportGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - sample-support-guide
---

# 8. Other Features

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#other-features>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Sample-Support-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[trtexec_help]]

## 重點

示範其他特定功能的 sample：具名輸入維度、Progress Monitor、Python plugin、weight-stripping、資料相依輸出形狀的 plugin、aliased I/O。

## 8.1 具名輸入維度的 ONNX 模型（sampleNamedDimensions）

產生一個簡單的單層 ONNX 模型（輸入含具名維度參數），交給 TensorRT 解析並建 engine，示範「具名輸入維度」功能（見 [[TRT1050-DG-Ch09-WorkingWithDynamicShapes]]）。

## 8.2 建 engine 時使用 Progress Monitor

- `sampleProgressMonitor`（C++）：示範用 `IProgressMonitor` 回報 TensorRT 建構 engine 各階段的進度。
- `simple_progress_reporter`（Python）：用 TensorRT 與 ONNX parser 對 ONNX 格式的 ResNet-50 做推論，並在建 engine 時顯示動態進度條。
- 位置：`samples/sampleProgressMonitor`、`samples/python/simple_progress_reporter`。

## 8.3 以 Python 定義的 TensorRT plugin（python_plugin）

展示在 TensorRT 中以 Python 定義 plugin；為了實現此功能沒有更動既有 TensorRT API，所以使用更新後的 binding 不應破壞既有程式。`circ_pad_plugin_multi_tactic.py` 示範 `IPluginV3` 提供的自訂 tactic 與 timing caching 功能（見 [[TRT1050-DG-Ch10-ExtendingTensorRTWithCustomLayers]]）。

## 8.4 建構與 refit weight-stripping engine（sample_weight_stripping）

Python sample，示範由 ONNX 模型在 TensorRT 中建構並 refit weight-stripping engine（背景見 [[TRT1050-RN-Ch01-TensorRTRelease10XX]] 10.0 的 `kSTRIP_PLAN`、`REFIT_IDENTICAL`）。

## 8.5 資料相依輸出形狀的 plugin：NonZero（sampleNonZeroPlugin）

C++ sample，以 NonZero 運算子為例，示範如何用 `IPluginV3` 介面實作**輸出形狀取決於資料**的 TensorRT plugin。

## 8.6 同上的 Python 版（non_zero_plugin）

`sampleNonZeroPlugin` 的 Python 版。

## 8.7 以 aliased I/O 做原地更新的 plugin（aliased_io_plugin）

Python sample，以「原地 scatter-add」運算的 plugin 為例，示範如何在 TensorRT plugin 使用 aliased I/O（輸出與輸入共用記憶體，達成 in-place 更新；10.3 引入）。

---
上一篇：[[TRT1050-SS-Ch07-ObjectDetection]]｜索引：[[tensorRT/v10.5.0/SampleSupportGuide/_index|索引]]｜下一篇：[[TRT1050-SS-Notices]]
