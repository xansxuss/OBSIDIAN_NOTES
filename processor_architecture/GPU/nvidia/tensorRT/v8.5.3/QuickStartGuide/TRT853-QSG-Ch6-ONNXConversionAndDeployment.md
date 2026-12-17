---
title: TRT 8.5.3 QSG Ch6 — ONNX Conversion and Deployment
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/quick-start-guide/index.html#onnx-export
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: 從 TensorFlow 與 PyTorch 匯出 ONNX 模型，再以 trtexec 轉換為 TRT engine 的完整流程
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/QuickStartGuide
tags:
  - TensorRT
  - TensorRT-8.5.3
  - QuickStartGuide
  - nvidia
  - ONNX
  - PyTorch
  - TensorFlow
  - trtexec
  - 模型轉換
---

# TRT 8.5.3 QSG Ch6 — ONNX Conversion and Deployment

**導覽**：← [[TRT853-QSG-Ch5-TFTRTFrameworkIntegration]] | → [[TRT853-QSG-Ch7-UsingTheTensorRTRuntimeAPI]]

---

## 6.1 從 TensorFlow 匯出 ONNX

使用 `tf2onnx` 工具：

```python
from tensorflow.keras.applications import ResNet50
model = ResNet50(weights='imagenet')
model.save('my_model')
```

```bash
python -m tf2onnx.convert --saved-model my_model --output temp.onnx
```

**設定固定 batch size**（TF 預設不設定）：

```python
import onnx
BATCH_SIZE = 64
onnx_model = onnx.load_model('temp.onnx')
for input in onnx_model.graph.input:
    input.type.tensor_type.shape.dim[0].dim_value = BATCH_SIZE
onnx.save_model(onnx_model, "resnet50_onnx_model.onnx")
```

---

## 6.2 從 PyTorch 匯出 ONNX

```python
import torchvision.models as models
import torch

resnext50 = models.resnext50_32x4d(pretrained=True)
BATCH_SIZE = 64
dummy_input = torch.randn(BATCH_SIZE, 3, 224, 224)
torch.onnx.export(resnext50, dummy_input, "resnet50_onnx_model.onnx", verbose=False)
```

---

## 6.3 ONNX → TRT Engine（trtexec）

```bash
trtexec --onnx=resnet50_onnx_model.onnx --saveEngine=resnet_engine.trt
```

> 也可使用 TensorRT API（Python/C++）進行轉換，彈性更高。

---

## 6.4 部署至 Python Runtime API

轉換完成後使用 TensorRT Runtime API（Python）執行：
- 詳見 [[TRT853-QSG-Ch7-UsingTheTensorRTRuntimeAPI]]
- 也可使用 `ONNXClassifierWrapper`（見 [[TRT853-QSG-Ch4-ExampleDeploymentUsingONNX]]）

---

## 注意事項

| 項目 | 說明 |
|---|---|
| OP 支援 | ONNX 路徑 all-or-nothing：所有 OP 需 TRT 支援或提供 plugin |
| Plugin 庫 | TensorRT 提供預建 plugin 庫 |
| 轉換工具 | `trtexec`（命令列）或 TRT API（程式整合） |
