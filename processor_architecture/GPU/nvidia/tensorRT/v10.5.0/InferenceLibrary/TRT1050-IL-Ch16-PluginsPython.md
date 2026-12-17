---
title: TensorRT 10.5.0 – Adding Custom Layers using the Python API
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/plugins-python.html
author: 
published: 
created: 2026-11-20
description: TensorRT Python Plugin 實作：TRT>=10.6 裝飾器方式（推薦）與 TRT<=10.5 類別方式的差異、enqueue 緩衝區轉換（CuPy/PyTorch）、動態注冊流程與 Python 範例。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - plugin
  - custom-layer
  - python
  - IPluginV3
  - CuPy
  - nvidia
---

# Adding Custom Layers using the Python API

## 兩種 Python Plugin 方式比較

| 方式 | 適用版本 | 說明 |
|------|---------|------|
| **裝飾器（Decorator-based）** | TRT ≥ 10.6（推薦） | 簡潔，支援將 Plugin 嵌入 Engine（獨立於 Python 執行） |
| **類別（Class-based）** | TRT ≤ 10.5（進階） | 有狀態，支援 Shape Tensor 輸入、自訂 Creator、手動序列化 |

> 本頁面（TRT 10.5.0）主要涵蓋 **類別方式**（Class-based）。

---

## Class-based Python Plugin（TRT ≤ 10.5）

與 C++ 相似，需實作 `IPluginV3` 與 `IPluginCreatorV3One`。

### Python vs C++ API 差異

Python API 以**屬性（attribute）** 取代部分方法：

| 類別 | C++ 方法 | Python 屬性 |
|------|---------|------------|
| `IPluginV3OneCore` | `getPluginName()` | `plugin_name` (str) |
| `IPluginV3OneCore` | `getPluginNamespace()` | `plugin_namespace` (str) |
| `IPluginV3OneCore` | `getPluginVersion()` | `plugin_version` (str) |
| `IPluginV3OneBuild` | `getNbOutputs()` | `num_outputs` (int) |
| `IPluginV3OneBuild` | `getTimingCacheID()` | `timing_cache_id` (str) |
| `IPluginCreatorV3One` | `getFieldNames()` | `field_names` (PluginFieldCollection) |
| `IPluginCreatorV3One` | `getPluginName()` | `name` (str) |

### 預設實作（可不覆寫）

```python
class trt.IPluginV3:
    def destroy(self):
        pass  # C++ 析構函式的對應

class trt.IPluginV3OneBuild:
    def get_valid_tactics(self):
        return []

    def get_workspace_size(self, input_desc, output_desc):
        return 0
```

### 錯誤處理

Python 以**拋出例外**取代 C++ 的整數狀態碼回傳：
```python
def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
    if some_error_condition:
        raise ValueError("非法輸入值")
```

---

## 注冊 Python Plugin

Python Plugin **只能動態注冊**（無 `REGISTER_TENSORRT_PLUGIN` 的靜態版本）：
```python
trt.get_plugin_registry().register_creator(my_creator, "my_namespace")
```

> ⚠️ 使用 Python Plugin 建構的 Engine **無法在 Python 環境外執行**（如無法直接用 `trtexec`），因為反序列化時需要 Plugin 程式碼在作用域內。

---

## 實作 enqueue（Python）

Python 中，`inputs`、`outputs`、`workspace` 與 `stream` 均以 `intptr_t` 傳入（設備指標的整數轉型）。

### 使用 CuPy 操作緩衝區

```python
import cupy as cp

def enqueue(self, input_desc, output_desc, inputs, outputs, workspace, stream):
    inp_dtype = trt.nptype(input_desc[0].type)
    
    # 建立 UnownedMemory（不擁有記憶體所有權）
    inp_mem = cp.cuda.UnownedMemory(
        inputs[0], volume(input_desc[0].dims) * cp.dtype(inp_dtype).itemsize, self)
    out_mem = cp.cuda.UnownedMemory(
        outputs[0], volume(output_desc[0].dims) * cp.dtype(inp_dtype).itemsize, self)
    
    inp_ptr = cp.cuda.MemoryPointer(inp_mem, 0)
    out_ptr = cp.cuda.MemoryPointer(out_mem, 0)
    
    inp = cp.ndarray((volume(input_desc[0].dims)), dtype=inp_dtype, memptr=inp_ptr)
    out = cp.ndarray((volume(output_desc[0].dims)), dtype=inp_dtype, memptr=out_ptr)
    
    # CuPy stream
    cuda_stream = cp.cuda.ExternalStream(stream)
```

### 轉換為 PyTorch Tensor

```python
# CuPy 陣列 → PyTorch Tensor（零拷貝）
inp_t = torch.as_tensor(inp, device='cuda')
```

---

## 自動向下轉型（Automatic Downcasting）

TensorRT Python bindings 會自動向下轉型：
```python
# get_creator 的返回型別宣告為 IPluginCreatorInterface
# 若實際注冊的是 MyPluginCreator（繼承 IPluginCreatorV3One），會自動轉型為 MyPluginCreator
creator = trt.get_plugin_registry().get_creator(name, version, namespace)
# creator 實際型別為 MyPluginCreator，不需手動 cast
```

---

## Python Plugin 完整範例

```python
import tensorrt as trt
import numpy as np

TRT_LOGGER = trt.Logger()
trt.init_libnvinfer_plugins(TRT_LOGGER, '')

def get_trt_plugin(plugin_name, plugin_version, plugin_namespace):
    plugin_creator = trt.get_plugin_registry().get_creator(
        plugin_name, plugin_version, plugin_namespace)
    if plugin_creator is not None:
        field = trt.PluginField("epsilon",
            np.array([1e-8], dtype=np.float32), trt.PluginFieldType.FLOAT32)
        field_collection = trt.PluginFieldCollection([field])
        return plugin_creator.create_plugin(
            name=plugin_name,
            field_collection=field_collection,
            phase=trt.TensorRTPhase.BUILD)
    return None

builder = trt.Builder(TRT_LOGGER)
network = builder.create_network()
input_layer = network.add_input(name="input_layer", dtype=trt.float32, shape=(1, 1))
plugin_layer = network.add_plugin_v3(
    inputs=[input_layer],
    shape_inputs=[],
    plugin=get_trt_plugin("MY_PLUGIN", "1", ""))
plugin_layer.get_output(0).name = "outputs"
network.mark_output(plugin_layer.get_output(0))
```

---

## Class-based 優點（vs 裝飾器）

| 功能 | Decorator | Class-based |
|------|-----------|-------------|
| 有狀態（configured/非configured）| ✗ | ✓ |
| Shape tensor 輸入 | ✗ | ✓ |
| 自訂 Creator（精細控制反序列化）| ✗ | ✓ |
| 手動序列化/反序列化 | ✗ | ✓ |
| 預請求工作記憶體（workspace）| ✗ | ✓ |
| 實作複雜度 | 低 | 高 |

---

## 相關參考

- [[TRT1050-IL-Ch15-PluginsCpp]] — C++ Plugin 實作（IPluginV3 完整介紹）
- [[TRT1050-IL-Ch17-PluginsAdvanced]] — Plugin 進階主題
