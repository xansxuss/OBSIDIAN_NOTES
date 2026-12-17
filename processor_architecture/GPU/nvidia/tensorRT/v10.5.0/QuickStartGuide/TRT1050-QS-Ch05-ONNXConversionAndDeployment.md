---
title: TensorRT 10.5.0 Quick Start Guide Ch05 - ONNX Conversion and Deployment
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#onnx-export
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Quick Start Guide 第 5 章：PyTorch 匯出 ONNX、trtexec 轉換與 Python runtime 部署。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/QuickStartGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - quick-start-guide
---

# 5. ONNX Conversion and Deployment

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#onnx-export>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Quick-Start-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 重點

ONNX 是交換格式，可從 PyTorch、TensorFlow、TensorFlow 2 等框架匯出給 TensorRT runtime 使用；以 ONNX 匯入要求模型運算子被 ONNX 支援，且 TensorRT 不支援的運算子需另外提供 plugin 實作。

## 5.1 以 ONNX 匯出

PyTorch 模型可輕鬆用 PyTorch export 產生 ONNX；官方附 notebook 示範從 PyTorch ResNet-50 產生 ONNX、以 `trtexec` 轉成 engine，並用 TensorRT runtime 餵入輸入做推論。

### 5.1.1 從 PyTorch 匯出 ONNX

流程：匯入 torchvision 的預訓練 ResNet-50 → 準備一個假資料 batch（匯出需要 batch 資料）→ 存成 ONNX：

```python
import torchvision.models as models
resnet50 = models.resnet50(pretrained=True, progress=False).eval()   # 載入預訓練權重並切到 eval 模式

import torch
BATCH_SIZE = 32
dummy_input = torch.randn(BATCH_SIZE, 3, 224, 224)                   # 匯出用的假輸入

import torch.onnx
torch.onnx.export(resnet50, dummy_input, "resnet50_pytorch.onnx", verbose=False)
```

## 5.2 把 ONNX 轉成 TensorRT engine

兩種主要方式：`trtexec`、TensorRT API；本指南聚焦 `trtexec`：

```bash
trtexec --onnx=resnet50_pytorch.onnx --saveEngine=resnet_engine_pytorch.trt
```

## 5.3 部署到 Python runtime API

要求效能時，TensorRT API 是執行 ONNX 模型的好方法；更複雜 ONNX 模型的 C++ / Python 部署見 [[TRT1050-QS-Ch06-UsingTheTensorRTRuntimeAPI]]。上述模型的 Python runtime 部署可看 notebook「Using PyTorch through ONNX」，或用隨附的 `ONNXClassifierWrapper`（見 [[TRT1050-QS-Ch04-ExampleDeploymentUsingONNX]]）。

> 注意：官方在 5.2 節說明文字提到的檔名（`resnet50_onnx_model.onnx`、`resnet_engine.trt`）與指令中的檔名不一致，以指令為準。

---
上一篇：[[TRT1050-QS-Ch04-ExampleDeploymentUsingONNX]]｜索引：[[tensorRT/v10.5.0/QuickStartGuide/_index|索引]]｜下一篇：[[TRT1050-QS-Ch06-UsingTheTensorRTRuntimeAPI]]
