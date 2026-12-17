---
title: TensorRT 8.5.3 Developer Guide Ch04 - The Python API
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第4章：以ONNX模型為例的Python API流程，含Logger/Builder/network/engine建置與execute_async_v2推論。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - developer-guide
  - v8-5-3
  - python
  - nvidia
---

# Ch04 The Python API

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 本章重點

以 ONNX 模型為起點，示範 Python API 的 **Build → 還原 plan → 推論** 流程，對應範例 `onnx_resnet50.py`。

```python
import tensorrt as trt
```

## 4.1 Build 階段

### Logger 與 Builder

```python
logger = trt.Logger(trt.Logger.WARNING)   # 內建 logger
builder = trt.Builder(logger)
```

### 4.1.1 建立 network definition

```python
EXPLICIT_BATCH = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
network = builder.create_network(EXPLICIT_BATCH)
```

### 4.1.2 用 ONNX parser 匯入模型

```python
parser = trt.OnnxParser(network, logger)
success = parser.parse_from_file(model_path)
for idx in range(parser.num_errors):
    print(parser.get_error(idx))
if not success:
    pass  # 在這裡處理錯誤
```

### 4.1.3 建立 engine

```python
config = builder.create_builder_config()
config.max_workspace_size = 1 << 20   # 1 MiB（8.5 用 max_workspace_size；10.x 起改用 set_memory_pool_limit）

serialized_engine = builder.build_serialized_network(network, config)

with open("sample.engine", "wb") as f:
    f.write(serialized_engine)
```

- ⚠️ 序列化 engine 不能跨平台，且綁定建置時的 GPU 型號。

## 4.2 還原 plan

```python
runtime = trt.Runtime(logger)

with open("sample.engine", "rb") as f:
    serialized_engine = f.read()
engine = runtime.deserialize_cuda_engine(serialized_engine)
```

## 4.3 執行推論

```python
context = engine.create_execution_context()
```

- TRT 8.5 用 **binding index** 為基礎的 API（`set_tensor_address`/`execute_async_v3` 是較新版本才有）：

```python
input_idx = engine.get_binding_index(INPUT_NAME)
output_idx = engine.get_binding_index(OUTPUT_NAME)

context.set_binding_shape(input_idx, inputShape)   # 僅動態形狀需要
context.execute_async_v2(bindings=[int(d_input), int(d_output)], stream_handle=stream.handle)
```

- GPU 記憶體可用官方 CUDA Python 綁定、PyCUDA、PyTorch、cuPy、Numba 等配置。
- 可能造成同步行為的情況與 C++ 相同：資料相依形狀、DLA、loop、同步 plugin。
- 完成確認：PyCUDA 的 stream 用 `stream.synchronize()`；CUDA Python 綁定建的 stream 用 `cudaStreamSynchronize(stream)`。

## 相關筆記

- [[TRT853-DG-Ch03-TheCppAPI]]
- [[TRT853-DG-Ch05-HowTensorRTWorks]]
