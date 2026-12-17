---
title: TensorRT 10.5.0 Sample Support Guide Ch06 - Image Classification
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#image-classification
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Sample Support Guide 第 6 章：影像分類類 sample（INT8、ONNX 匯入、PackNet、EfficientNet）。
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

# 6. Image Classification

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#image-classification>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Sample-Support-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[trtexec_help]]

## 重點

影像分類是辨識影像中一個或多個物件的問題，卷積神經網路（CNN；通常由卷積與池化層組成）是常見解法。本章 sample：sampleINT8API、introductory_parser_samples、onnx_packnet、efficientnet。

## 6.1 INT8 精度推論（sampleINT8API）

- **不使用 INT8 校正器（calibrator）**，改用使用者提供的「每個 activation tensor 的動態範圍」做 INT8 推論；僅適用於 compute capability 6.1 或 7.x 的 GPU，支援 ResNet-50、VGG19、MobileNet 等影像分類 ONNX 模型。
- 示範：用 `nvinfer1::ITensor::setDynamicRange` 設定 tensor 動態範圍；用 `nvinfer1::ILayer::setPrecison` 設定 layer 的運算精度（官方 API 名稱此處拼寫為 `setPrecison`，實際 API 為 `setPrecision`）；用 `nvinfer1::ILayer::setOutputType` 設定輸出 tensor 的資料型別。
- 位置：`samples/sampleINT8API`。量化觀念見 [[TRT1050-DG-Ch07-WorkingWithQuantizedTypes]]（隱式量化 API 已於 10.x 棄用，見 [[TRT1050-RN-Ch01-TensorRTRelease10XX]]）。

## 6.2 以 Python 匯入 ONNX 模型入門（introductory_parser_samples）

用 TensorRT 與內含的 ONNX parser，對以不同框架訓練的 ResNet-50 模型做推論。位置：`samples/python/introductory_parser_samples`。

## 6.3 以 Python 推論含自訂 layer 的 ONNX 模型（onnx_packnet）

PackNet 是自駕車用的自監督單眼深度估計網路。此 sample 把 PyTorch 圖轉成 ONNX，用 TensorRT 內含的 ONNX parser 解析，並示範：

- 在 ONNX 圖中使用自訂 layer（plugin），可用 `REGISTER_TENSORRT_PLUGIN` API 自動註冊到 TensorRT。
- 用 ONNX GraphSurgeon（ONNX-GS）API 修改 ONNX 圖中的 layer 或子圖；此網路中對 Group Normalization、upsample、pad 等 layer 做轉換，移除推論時不需要的節點。

## 6.4 以 Python 使用 EfficientNet 做高效影像分類（efficientnet）

示範轉換並執行 Google EfficientNet；支援原版 EfficientNet 與較新的 EfficientNet V2。流程是把 TensorFlow saved model 轉成 ONNX，再建 TensorRT engine，並附輔助腳本做推論與準確度驗證。

---
上一篇：[[TRT1050-SS-Ch05-CharacterRecognition]]｜索引：[[tensorRT/v10.5.0/SampleSupportGuide/_index|索引]]｜下一篇：[[TRT1050-SS-Ch07-ObjectDetection]]
