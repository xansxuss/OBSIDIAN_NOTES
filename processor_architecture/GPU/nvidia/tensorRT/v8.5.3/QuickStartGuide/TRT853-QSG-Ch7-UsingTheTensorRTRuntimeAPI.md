---
title: TRT 8.5.3 QSG Ch7 — Using the TensorRT Runtime API
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/quick-start-guide/index.html#runtime
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: 以語意分割（FCN-ResNet101）示範 TensorRT C++ 與 Python Runtime API 推論實作
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/QuickStartGuide
tags:
  - TensorRT
  - TensorRT-8.5.3
  - QuickStartGuide
  - nvidia
  - RuntimeAPI
  - CPP
  - Python
  - 推論實作
  - 語意分割
---

# TRT 8.5.3 QSG Ch7 — Using the TensorRT Runtime API

**導覽**：← [[TRT853-QSG-Ch6-ONNXConversionAndDeployment]] | → [[TRT853-QSG-Ch8-AdditionalResources]]

---

## 範例說明

用 **FCN-ResNet101**（全卷積語意分割模型）示範 TensorRT Runtime API：
- 動態輸入 shape：`[batch, 3, height, width]`
- 輸出：`[batch, 21, height, width]` per-pixel 類別預測
- 目標：用 C++ 與 Python 兩種 API 執行推論

---

## 7.1 環境設定與建立 Engine

**Step 1：取得原始碼**

```bash
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/quickstart
```

**Step 2：在 PyTorch container 內匯出 ONNX**

```bash
docker run --rm -it --gpus all -p 8888:8888 \
  -v `pwd`:/workspace -w /workspace/SemanticSegmentation \
  nvcr.io/nvidia/pytorch:20.12-py3 bash

python export.py
# 產生 fcn-resnet101.onnx 及測試圖 input.ppm
```

**Step 3：用 trtexec 建立 engine（支援動態 shape）**

```bash
trtexec --onnx=fcn-resnet101.onnx --fp16 --workspace=64 \
  --minShapes=input:1x3x256x256 \
  --optShapes=input:1x3x1026x1282 \
  --maxShapes=input:1x3x1440x2560 \
  --buildOnly --saveEngine=fcn-resnet101.engine
```

**Step 4：驗證 engine**

```bash
trtexec --shapes=input:1x3x1026x1282 --loadEngine=fcn-resnet101.engine
# 預期：PASSED TensorRT.trtexec
```

---

## 7.2 C++ API 推論流程

```bash
make
./bin/segmentation_tutorial
```

### 關鍵步驟

**1. 反序列化 Engine**

```cpp
util::UniquePtr<nvinfer1::IRuntime> runtime{
    nvinfer1::createInferRuntime(sample::gLogger.getTRTLogger())};
util::UniquePtr<nvinfer1::ICudaEngine> mEngine(
    runtime->deserializeCudaEngine(engineData.data(), fsize, nullptr));
```

> TensorRT 物件使用 `destroy()` 釋放，建議搭配 smart pointer（`UniquePtr`）

**2. 設定動態 Shape 並配置記憶體**

```cpp
auto input_idx = mEngine->getBindingIndex("input");
auto input_dims = nvinfer1::Dims4{1, 3, height, width};
context->setBindingDimensions(input_idx, input_dims);

cudaMalloc(&input_mem, input_size);
cudaMalloc(&output_mem, output_size);
```

**3. 預處理與執行推論**

```cpp
// 正規化：mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
cudaMemcpyAsync(input_mem, input_buffer.get(), input_size,
                cudaMemcpyHostToDevice, stream);

void* bindings[] = {input_mem, output_mem};
context->enqueueV2(bindings, stream, nullptr);

cudaMemcpyAsync(output_buffer.get(), output_mem, output_size,
                cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
```

---

## 7.3 Python API 推論流程

```bash
pip install pycuda
jupyter notebook --port=8888 --no-browser --ip=0.0.0.0 --allow-root
# 開啟 tutorial-runtime.ipynb
```

Python API 與 C++ API 的概念完全對應，適合快速原型開發與除錯。

---

## Runtime API 比較

| | C++ API | Python API |
|---|---|---|
| 效能 | 最高，overhead 最低 | 略低 |
| 適用 | 生產環境 | 原型開發、除錯 |
| 整合 | 低階控制 | NumPy、SciPy 友好 |
