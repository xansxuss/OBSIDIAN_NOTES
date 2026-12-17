---
title: TensorRT 10.5.0 Sample Support Guide Ch04 - Machine Comprehension
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#machine-translation
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Sample Support Guide 第 4 章：機器理解類 sample（CharRNN、Refit、自訂 plugin）。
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

# 4. Machine Comprehension

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#machine-translation>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Sample-Support-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[trtexec_help]]

## 重點

機器理解（machine comprehension）系統用於把文字從一種語言翻成另一種語言，或根據特定語境做預測、回答問題；遞迴神經網路（RNN）是最常見的深度學習解法之一。本章的 sample：逐層建 RNN、Refit ONNX 模型 engine、以 plugin 提供 ONNX 自訂 layer。

## 4.1 逐層建構 RNN 網路層（sampleCharRNN）

- 用 TensorRT API 逐層建 RNN、設定權重與輸入 / 輸出後推論。
- 具體做法：建立一個以 Tiny Shakespeare 資料集訓練的 CharRNN 網路（字元層級模型，學習所有可能字元序列的機率分布；與字詞層級模型不同，需對 TensorFlow 的 RNN 教學稍作修改來訓練）。
- 位置：`samples/sampleCharRNN`（Debian / RPM：`/usr/src/tensorrt/samples/sampleCharRNN`；tar / zip：`<extracted_path>/samples/sampleCharRNN`）。入門見 [[TRT1050-SS-Ch01-Introduction]]。

## 4.2 在 Python 中 Refit 由 ONNX 模型建構的 engine（engine_refit_onnx_bidaf）

- 由 ONNX BiDAF 模型建 engine，並以模型的權重 refit 該 engine；新的 refit API 可用 **ONNX 模型中的權重名稱**定位權重，不必再用 layer 名稱與權重角色。
- 流程：第一次以空值 refit 權重 `Parameter576_B_0`，使推論結果錯誤；第二次以真實權重 refit 後再推論，結果就應正確。
- 預設以 GPU 上的權重 refit，可用 `--weights-location CPU` 改變。
- 位置：`samples/python/engine_refit_onnx_bidaf`。Refit 的觀念見 [[TRT1050-DG-Ch06-AdvancedTopics]]。

## 4.3 以 plugin 在 ONNX 模型中使用自訂 layer（onnx_custom_plugin）

- 示範如何用 C++ 寫的 plugin，讓 TensorRT 執行含自訂或不支援 layer 的 ONNX 模型；實作 Hardmax layer，並以 TensorRT ONNX parser 與 Python API 執行 BiDAF 問答模型。
- 位置：`samples/python/onnx_custom_plugin`。自訂 layer 的背景見 [[TRT1050-DG-Ch10-ExtendingTensorRTWithCustomLayers]]。

---
上一篇：[[TRT1050-SS-Ch03-BuildingSamplesUsingStaticLibraries]]｜索引：[[tensorRT/v10.5.0/SampleSupportGuide/_index|索引]]｜下一篇：[[TRT1050-SS-Ch05-CharacterRecognition]]
