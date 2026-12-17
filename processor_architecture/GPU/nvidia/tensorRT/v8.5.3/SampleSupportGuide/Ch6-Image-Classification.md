---
title: TensorRT 8.5.3 Sample Support Guide Ch6 - Image Classification
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/sample-support-guide/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 Sample Support Guide 第六章：圖像分類範例（GoogleNet、AlexNet），含 Caffe 模型轉換與 FP16/INT8 推論。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - 圖像分類
  - GoogleNet
  - FP16
  - Sample-Guide
  - v8.5.3
---

# Ch6 Image Classification

## 6.1 範例說明

- **sampleGoogleNet**：GoogleNet 圖像分類（來自 Caffe 模型）
- **sampleAlexNet**：AlexNet 推論示範

## 6.2 sampleGoogleNet 執行步驟

```bash
# 1. 下載 GoogleNet Caffe 模型
./download_model.sh

# 2. 建立 FP16 Engine
./sample_googlenet --fp16

# 3. 建立 INT8 Engine（需校正資料）
./sample_googlenet --int8 --calib=/path/to/imagenet_val/
```

## 6.3 技術重點

- Caffe → TRT：使用 `ICaffeParser`（Legacy Parser，TRT 8.x 仍支援但逐步棄用）
- 展示 FP32 / FP16 / INT8 三種精度的速度與精度比較
- `softmax` 後輸出 Top-5 預測結果

## 相關筆記

- [[TensorRT 8.5.3 Developer Guide Ch8 - Working with INT8]]
- [[TensorRT 8.5.3 Sample Support Guide Ch7 - Object Detection]]
