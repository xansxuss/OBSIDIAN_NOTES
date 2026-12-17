---
title: TensorRT 10.5.0 Developer Guide Ch04 - The Python API
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#python_topics
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 4 章：以 ONNX 模型為例的 Python API 流程（Build、還原 plan、推論）。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/DeveloperGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - developer-guide
---

# 4. The Python API

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#python_topics>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

以 ONNX 模型為起點，示範 Python API 的 **Build → 還原 plan → 推論** 流程，對應範例 `onnx_resnet50.py`。

```python
import tensorrt as trt   # Python API 都從 tensorrt 模組存取
```

## 4.1 Build 階段

### Logger 與 Builder

- Python 綁定附帶簡單的 logger，會把指定嚴重程度以前的訊息輸出到 `stdout`；也可繼承 `ILogger` 自訂。

```python
logger = trt.Logger(trt.Logger.WARNING)     # 內建 logger

class MyLogger(trt.ILogger):                # 自訂 logger
    def __init__(self):
        trt.ILogger.__init__(self)
    def log(self, severity, msg):
        pass                                # 在這裡寫自己的記錄邏輯

builder = trt.Builder(logger)
```

- 建 engine 是離線流程，可能耗時；加速技巧請看 Optimizing Builder Performance。

### 4.1.1 建立 network definition

- 選項用旗標組合；用 ONNX parser 匯入必須有 `EXPLICIT_BATCH`；要強型別則加 `NetworkDefinitionCreationFlag.STRONGLY_TYPED`。

```python
network = builder.create_network(flag)
```

### 4.1.2 用 ONNX parser 匯入模型

```python
parser = trt.OnnxParser(network, logger)
success = parser.parse_from_file(model_path)
for idx in range(parser.num_errors):          # 列出解析錯誤
    print(parser.get_error(idx))
if not success:
    pass  # 在這裡處理錯誤
```

### 4.1.3 建立 engine

- `config` 控制最佳化方式；workspace 上限限制單一 layer 可用的暫存空間，太小可能找不到某層實作，預設為裝置全部 global memory，需要時再限制。

```python
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20)   # 1 MiB

serialized_engine = builder.build_serialized_network(network, config)

with open("sample.engine", "wb") as f:      # 存檔備用
    f.write(serialized_engine)
```

- 注意：序列化 engine 不能跨平台，且綁定建置時的 GPU 型號。

## 4.2 還原 plan

```python
runtime = trt.Runtime(logger)

with open("sample.engine", "rb") as f:      # 先從檔案讀入（若已在記憶體則略過）
    serialized_engine = f.read()
engine = runtime.deserialize_cuda_engine(serialized_engine)
```

## 4.3 執行推論

```python
context = engine.create_execution_context()   # 保存中間 activation 等狀態
```

- 一個 engine 可建立多個 context；動態形狀時每個 optimization profile 只能有一個 context，除非啟用 `PROFILE_SHARING_0806`。
- 輸入輸出 buffer 用 `context.set_tensor_address(name, ptr)` 綁定；GPU 記憶體可用官方 CUDA Python 綁定、PyTorch、cuPy、Numba 等配置。
- 填好輸入後，用 `execute_async_v3` 在 CUDA stream 上啟動推論：

```python
context.execute_async_v3(buffers, stream_ptr)
```

- 取得 stream 的方式：已有 stream 就用它的指標（PyTorch 的 `torch.cuda.Stream()` 用 `cuda_stream` 屬性；Polygraphy 用 `ptr` 屬性），或用 CUDA Python 綁定呼叫 `cudaStreamCreate()` 自行建立。
- 可能造成同步行為的情況與 C++ 相同：資料相依形狀、DLA、loop、同步 plugin。
- 通常會在 kernel 前後排入 `cudaMemcpyAsync()` 搬移資料；要等完成，用 CUDA event 或等待 stream（PyTorch / Polygraphy 的 stream 用 `stream.synchronize()`；CUDA Python 建的 stream 用 `cudaStreamSynchronize(stream)`）。

---
上一篇：[[TRT1050-DG-Ch03-TheCppAPI]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch05-HowTensorRTWorks]]
