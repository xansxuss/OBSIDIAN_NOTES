---
title: TensorRT Python API 使用指南
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT Python API 完整使用流程：建立 Builder、解析 ONNX、建構 Engine、推論執行。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - PythonAPI
  - ONNX
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT Python API 使用指南

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/python-api-docs.html>
- 匯入模組：`import tensorrt as trt`
- 適合 Python 開發環境與快速實驗

## Build Phase（建構階段）

### 1. 建立 Logger

```python
# 簡易版：直接設定最低告警等級
logger = trt.Logger(trt.Logger.WARNING)

# 進階版：自訂 Logger
class MyLogger(trt.ILogger):
    def __init__(self):
        trt.ILogger.__init__(self)
    def log(self, severity, msg):
        pass  # 自訂輸出邏輯
logger = MyLogger()
```

### 2. 建立 Builder 與 Network

```python
builder = trt.Builder(logger)
# 強型別：加入 STRONGLY_TYPED flag
network = builder.create_network(flag)
```

### 3a. 從 ONNX 匯入模型（推薦）

```python
parser = trt.OnnxParser(network, logger)
success = parser.parse_from_file(model_path)
for idx in range(parser.num_errors):
    print(parser.get_error(idx))
```

### 3b. 從 ONNX 匯入並覆蓋自訂權重

```python
parser = trt.OnnxParser(network, logger)
parser.load_model_proto(model)
parser.load_initializer(name, data, dataSize)  # 可多次呼叫
parser.parse_model_proto()
```

### 3c. 程式化手動建構網路（進階）

以 PyTorch MNIST 權重為例：

```python
weights = mnist_model.get_weights()
network  = builder.create_network(0)

input_tensor = network.add_input(name="data", dtype=trt.float32, shape=(1,1,28,28))

# Conv → Pool → Conv → Pool → Shuffle → MM → Bias → ReLU → FC
conv1 = network.add_convolution_nd(input_tensor, 20, (5,5), conv1_w, conv1_b)
conv1.stride_nd = (1,1)
pool1 = network.add_pooling_nd(conv1.get_output(0), trt.PoolingType.MAX, (2,2))
# ... (省略中間層)
network.mark_output(tensor=fc2.get_output(0))
```

### 4. 建立 BuilderConfig 並生成 Engine

```python
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20)  # 1 MiB

serialized_engine = builder.build_serialized_network(network, config)

# 儲存至檔案
with open("sample.engine", "wb") as f:
    f.write(serialized_engine)
```

> ⚠️ 序列化 engine 不可跨平台、跨 GPU 型號移植。

## Runtime Phase（推論階段）

### 1. 反序列化 Engine

**方法 A：直接讀入記憶體（小模型適用）**

```python
runtime = trt.Runtime(logger)

with open("model.plan", "rb") as f:
    model_data = f.read()
engine = runtime.deserialize_cuda_engine(model_data)

# 或直接從序列化結果反序列化
engine = runtime.deserialize_cuda_engine(serialized_engine)
```

**方法 B：IStreamReaderV2（大模型 / Weight Streaming 適用）**

```python
class MyStreamReaderV2(trt.IStreamReaderV2):
    def __init__(self, bytes):
        trt.IStreamReaderV2.__init__(self)
        self.bytes = bytes; self.len = len(bytes); self.index = 0

    def read(self, size, cudaStreamPtr):
        data = self.bytes[self.index:self.index + size]
        self.index += size
        return data

    def seek(self, offset, where):
        # SET / CUR / END
        ...

with open("model.plan", "rb") as f:
    plan_data = f.read()
engine = runtime.deserialize_cuda_engine(MyStreamReaderV2(plan_data))
```

> `IStreamReader`（舊版）已棄用，請改用 `IStreamReaderV2`。

### 2. 建立 ExecutionContext 並執行推論

```python
context = engine.create_execution_context()

# 設定 I/O 緩衝區
context.set_tensor_address(name, ptr)
# ptr 可來自：PyTorch CUDA tensor、cuPy、Numba、CUDA Python binding

# 取得 CUDA stream pointer（以 PyTorch 為例）
stream = torch.cuda.Stream()
stream_ptr = stream.cuda_stream

# 執行推論
context.execute_async_v3(stream_ptr)

# 同步（選擇其一）
stream.synchronize()           # PyTorch
cudaStreamSynchronize(stream)  # CUDA Python binding
```

> 導致同步執行的特性：Data-dependent shapes、DLA、loops、同步 plugin。

## C++ vs Python API 對照

| 步驟 | C++ | Python |
|------|-----|--------|
| 建立 Logger | `ILogger` 子類別 | `trt.Logger` 或 `trt.ILogger` 子類別 |
| 建立 Builder | `createInferBuilder(logger)` | `trt.Builder(logger)` |
| 建立 Network | `createNetworkV2(flag)` | `create_network(flag)` |
| 解析 ONNX | `IParser::parseFromFile` | `OnnxParser.parse_from_file` |
| 建構 Engine | `buildSerializedNetwork` | `build_serialized_network` |
| 反序列化 | `deserializeCudaEngine` | `deserialize_cuda_engine` |
| 推論 | `enqueueV3(stream)` | `execute_async_v3(stream_ptr)` |

## 相關參考

- [[TRT1050-IL-Ch01-CAPIDocs]] — C++ API 完整說明
- [[TRT1050-IL-Ch03-AdvancedFeatures]] — 強型別、精度控制、DLA、自訂 Plugin
- [[TRT1050-IL-Ch10-WeightStreaming]] — Weight Streaming 詳細說明
