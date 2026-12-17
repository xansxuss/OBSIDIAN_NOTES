---
title: TensorRT 10.5.0 Sample Support Guide Ch05 - Character Recognition
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#character-recognition
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Sample Support Guide 第 5 章：字元辨識類 sample（MNIST 系列）。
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

# 5. Character Recognition

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#character-recognition>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Sample-Support-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[trtexec_help]]

## 重點

字元辨識（尤其是 MNIST 資料集）是經典的機器學習問題：辨識手寫數字影像中的數字。本章 sample：sampleOnnxMNIST、sampleDynamicReshape、sampleIOFormats、network_api_pytorch_mnist、sampleAlgorithmSelector、sampleOnnxMnistCoordConvAC。

## 5.1 Hello World：從 ONNX 開始（sampleOnnxMNIST）

把以 MNIST 訓練的 ONNX 模型轉成 TensorRT 網路並推論（ONNX 是讓模型能在框架間轉移的標準）。位置：`samples/sampleOnnxMNIST`；也是安裝驗證常用的 sample（見 [[TRT1050-IG-Ch03-InstallingTensorRT]]）。

## 5.2 動態形狀的數字辨識（sampleDynamicReshape）

示範如何用動態輸入維度：建立一個 engine，把動態形狀的輸入縮放成 ONNX MNIST 模型所需的大小。流程：

1. 建立含動態輸入維度的網路，作為模型的前處理器。
2. 解析 ONNX MNIST 模型，建立第二個網路。
3. 為兩個網路建 engine（INT8 時並啟動校正）。
4. 用兩個 engine 依序推論。

動態形狀的觀念見 [[TRT1050-DG-Ch09-WorkingWithDynamicShapes]]。

## 5.3 指定 I/O 格式（sampleIOFormats）

以 MNIST 的 ONNX 模型建 engine 與推論，並與標準答案比對正確性；示範如何對 Float16 與 INT8 精度明確指定 `TensorFormat::kLINEAR`、`kCHW2`、`kHWC8` 的 I/O 格式，做法是呼叫 `ITensor::setAllowedFormats` 指定允許的格式。

## 5.4 Hello World：PyTorch 與 Python（network_api_pytorch_mnist）

在 PyTorch 以 MNIST 訓練卷積模型，再於 TensorRT 重建網路、匯入訓練權重，並以 TensorRT engine 推論。位置：`samples/python/network_api_pytorch_mnist`（官方寫 Debian / RPM 位置為 `.../python/network_api_pytorch`，與 GitHub 目錄名略有出入）。

## 5.5 以 MNIST 示範演算法選擇 API（sampleAlgorithmSelector）

- 示範用 `IAlgorithmSelector` 做**可重現（deterministic）**的 engine 建構，並用 `IAlgorithmSelector::selectAlgorithms` 定義選擇演算法的啟發式規則。
- 驗證方式：隨機挑一張 28×28 的數字影像，用建好的 engine 推論，輸出為數字的機率分布。
- 注意：官方文字說此 sample 使用 Caffe 訓練的 MNIST 模型，但 TensorRT 9.0 已移除 Caffe parser（見 [[TRT1050-RN-Ch02-TensorRTRelease9XX]]）；其「入門」段落也誤指向 `uff_custom_plugin`，屬原文殘留。

## 5.6 以自訂 plugin 實作 CoordConv（sampleOnnxMnistCoordConvAC）

把以 PyTorch 訓練、含自訂 CoordConv layer（取代一般卷積層）的 MNIST ONNX 模型轉成 TensorRT 網路並推論，示範 TensorRT 如何解析、匯入 ONNX 模型，以及用 plugin 執行網路中的自訂 layer。位置：`samples/sampleOnnxMnistCoordConvAC`。

---
上一篇：[[TRT1050-SS-Ch04-MachineComprehension]]｜索引：[[tensorRT/v10.5.0/SampleSupportGuide/_index|索引]]｜下一篇：[[TRT1050-SS-Ch06-ImageClassification]]
