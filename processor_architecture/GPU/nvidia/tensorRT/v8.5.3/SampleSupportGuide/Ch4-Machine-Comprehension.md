---
title: TensorRT 8.5.3 Sample Support Guide Ch4 - Machine Comprehension
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/sample-support-guide/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 Sample Support Guide 第四章：機器閱讀理解（BERT QA）範例，含 RNN 層建立與 INT8 量化。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - BERT
  - NLP
  - INT8
  - Sample-Guide
  - v8.5.3
---

# Ch4 Machine Comprehension

## 4.1 範例說明

- **sampleBERT / sampleINT8**：BERT 問答（Question Answering）模型推論
- 展示如何建立含 RNN 結構的 TRT 網路（Layer-by-Layer API）
- 包含 INT8 量化校正流程示範

## 4.2 sampleBERT 重點

```bash
# 下載 BERT ONNX 模型
# 執行推論
./sample_bert --engine=bert_large.engine --batch=1
```

## 4.3 Layer-by-Layer 建立 RNN

- 不使用 ONNX Parser，直接用 TRT C++ API 加入層
- 示範 `addRNNv2()`、`addFullyConnected()` 等低階 API

## 4.4 INT8 Calibration 示範

- 使用 `IInt8EntropyCalibrator2`
- 以實際 NLP 資料集（如 SQuAD）作為校正資料

## 相關筆記

- [[TensorRT 8.5.3 Developer Guide Ch8 - Working with INT8]]
