---
title: TensorRT 10.5.0 Quick Start Guide Ch04 - Example Deployment Using ONNX
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#ex-deploy-onnx
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Quick Start Guide 第 4 章：以 ResNet-50 走完 ONNX 匯出、選精度、trtexec 轉換與部署。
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

# 4. Example Deployment Using ONNX

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#ex-deploy-onnx>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Quick-Start-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 重點

ONNX 是與框架無關的模型格式，多數主流框架（TensorFlow、PyTorch）都能匯出；TensorRT 透過 ONNX-TRT parser 直接把 ONNX 轉成 engine。本章以 ONNX model zoo 的預訓練 **ResNet-50** 走完轉換流程；進一步可看 Torch-TensorRT 或 ONNX 的 Jupyter notebook。

## 4.1 匯出模型

ONNX 路徑要求模型存成 ONNX 格式。以 `wget` 下載 ONNX model zoo 的 ResNet-50 並解壓縮，會得到 `resnet50/model.onnx`：

```bash
wget https://download.onnxruntime.ai/onnx/models/resnet50.tar.gz
tar xzf resnet50.tar.gz
```

自己的 PyTorch 模型如何匯出，見 [[TRT1050-QS-Ch05-ONNXConversionAndDeployment]]。

## 4.2 選擇精度

- 推論通常不需要像訓練那麼高的數值精度；小心使用時，低精度可更快、更省記憶體，且不必犧牲有意義的準確度。TensorRT 支援 FP32、FP16、FP8、BF16、INT64、INT32、INT8、INT4。
- 兩種型別系統：**弱型別（weak typing）** 讓最佳化器自由降低精度以提升效能；**強型別（strong typing）** 要求 TensorRT 依輸入型別靜態推斷每個 tensor 的型別並嚴格遵守，適用於匯出前已降低精度、希望 TensorRT 照做的情況（見 [[TRT1050-DG-Ch02-TensorRTSCapabilities]]）。
- 本指南使用弱型別網路；FP32 是多數框架的預設訓練精度，所以先用 FP32：

```python
import numpy as np
PRECISION = np.float32
```

實際的 engine 執行精度是在下一步設定。

## 4.3 轉換模型

ONNX 轉換是最通用且高效能的自動轉換路徑之一。常用工具是 `trtexec`（TensorRT 隨附的命令列工具，可轉換 ONNX 並做 profiling，見 [[trtexec_help]]）：

```bash
trtexec --onnx=resnet50/model.onnx --saveEngine=resnet_engine_intro.engine
```

- `--onnx` 指定輸入的 ONNX 模型；`--saveEngine` 指定輸出的最佳化 engine 檔名。

## 4.4 部署模型

TensorRT runtime 有兩類：具 C++ / Python binding 的獨立 runtime，以及 PyTorch 內的原生整合。這裡用簡化封裝 `ONNXClassifierWrapper`（內部呼叫獨立 runtime）：

```python
from onnx_helper import ONNXClassifierWrapper
trt_model = ONNXClassifierWrapper("resnet_engine.trt", target_dtype = PRECISION)

input_shape = (1, 3, 224, 224)
dummy_input_batch = np.zeros(input_shape, dtype = PRECISION)
predictions = trt_model.predict(dummy_input_batch)
```

1. 以 4.2 決定的精度建立 wrapper，載入 engine 檔。
2. 產生全零的假資料 batch（形狀 `1×3×224×224`）。
3. 把 batch 丟進 engine 取得預測。

wrapper 會等到第一個 batch 才載入並初始化 engine，所以第一次推論通常較慢；batching 的細節見 [[TRT1050-DG-Ch14-PerformanceBestPractices]]。

> 注意：範例中存檔名為 `resnet_engine_intro.engine`，載入時卻寫 `resnet_engine.trt`，實際使用時要讓兩者一致。

---
上一篇：[[TRT1050-QS-Ch03-TheTensorRTEcosystem]]｜索引：[[tensorRT/v10.5.0/QuickStartGuide/_index|索引]]｜下一篇：[[TRT1050-QS-Ch05-ONNXConversionAndDeployment]]
