---
title: TensorRT 8.5.3 Sample Support Guide Ch5 - Natural Language Processing
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/sample-support-guide/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 Sample Support Guide 第五章：自然語言處理範例，含 BERT 與其他 NLP 模型的 TRT 推論說明。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - NLP
  - BERT
  - Sample-Guide
  - v8.5.3
---

# Ch5 Natural Language Processing

## 5.1 範例說明

- **sampleNMT**：Neural Machine Translation（神經機器翻譯）
- **sampleBERT**（OSS 範例）：BERT Transformer 推論，支援 INT8 量化

## 5.2 BERT 推論特點

- 輸入為可變長度序列（需 Dynamic Shapes 支援）
- 使用 `IInt8MinMaxCalibrator`（NLP 分佈較寬，MinMax 比 Entropy 更適合）
- Batch Size 通常為 1（即時推論）或 32+（批次處理）

## 5.3 執行 sampleBERT

```bash
# OSS 範例目錄
cd TensorRT/demo/BERT

# 下載模型並建立 Engine
python3 builder.py -m bert_base_squad.onnx \
                   -o bert_base.engine \
                   --fp16 --int8

# 推論
python3 inference.py -e bert_base.engine \
                     -q "What is TensorRT?" \
                     -c "TensorRT is a high-performance deep learning inference SDK."
```

## 相關筆記

- [[TensorRT 8.5.3 Developer Guide Ch8 - Working with INT8]]
- [[TensorRT 8.5.3 Developer Guide Ch9 - Working with Dynamic Shapes]]
