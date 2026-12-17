---
title: TRT 8.5.3 QSG Ch4 — Example Deployment Using ONNX
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/quick-start-guide/index.html#ex-deploy-onnx
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: 以 ResNet-50 ONNX 模型示範 TensorRT 部署的五個基本步驟實作
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/QuickStartGuide
tags:
  - TensorRT
  - TensorRT-8.5.3
  - QuickStartGuide
  - nvidia
  - ONNX
  - ResNet50
  - trtexec
  - 部署實作
---

# TRT 8.5.3 QSG Ch4 — Example Deployment Using ONNX

**導覽**：← [[TRT853-QSG-Ch3-TensorRTEcosystem]] | → [[TRT853-QSG-Ch5-TFTRTFrameworkIntegration]]

---

## 範例說明

以 ONNX model zoo 的 **ResNet-50 預訓練模型**為例，走完 TensorRT ONNX 部署的完整五個步驟。  
ONNX 是框架無關的模型格式，可從 TensorFlow 與 PyTorch 匯出。

---

## 步驟 4.1：匯出模型

下載並解壓縮 ResNet-50 ONNX 模型：

```bash
wget https://s3.amazonaws.com/download.onnx/models/opset_8/resnet50.tar.gz
tar xzf resnet50.tar.gz
# 解壓後路徑：resnet50/model.onnx
```

> 自行匯出方式詳見 [[TRT853-QSG-Ch6-ONNXConversionAndDeployment]]

---

## 步驟 4.2：選擇批次大小

- **小 batch** → 優先降低延遲（latency）
- **大 batch** → 優先提高吞吐量（throughput）
- 範例固定使用 `BATCH_SIZE=64`

```text
BATCH_SIZE=64
```

> 若執行期才知道 batch size，可用動態 shape（詳見 TRT Developer Guide）

---

## 步驟 4.3：選擇精度

| 精度 | 說明 |
|---|---|
| FP32 | 預設訓練精度，本範例使用 |
| FP16 | 降低記憶體與加速計算 |
| INT8 | 最高效能，需校準 |
| TF32 | Ampere 架構預設，FP32 儲存 + 低精度運算 |

```python
import numpy as np
PRECISION = np.float32
```

---

## 步驟 4.4：轉換模型（trtexec）

```bash
trtexec --onnx=resnet50/model.onnx --saveEngine=resnet_engine.trt
```

| 參數 | 說明 |
|---|---|
| `--onnx` | 輸入 ONNX 模型路徑 |
| `--saveEngine` | 輸出 TRT engine 路徑 |

---

## 步驟 4.5：部署模型（ONNXClassifierWrapper）

使用 `ONNXClassifierWrapper`（呼叫 standalone runtime）執行推論：

```python
from onnx_helper import ONNXClassifierWrapper
N_CLASSES = 1000  # ResNet-50 ImageNet 1000 類
trt_model = ONNXClassifierWrapper("resnet_engine.trt",
                                   [BATCH_SIZE, N_CLASSES],
                                   target_dtype=PRECISION)

# 生成測試輸入
dummy_input_batch = np.zeros((BATCH_SIZE, 224, 224, 3))

# 執行推論
predictions = trt_model.predict(dummy_input_batch)
```

> 注意：第一次推論會較慢（engine 初始化），後續批次才是實際效能表現。
