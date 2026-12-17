---
title: TensorRT 10.5.0 API - Python 程式碼從 8.x 遷移至 10.x
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/tensorrt-8x-to-10x-python-api.html
author:
published:
created: 2026-11-20
description: TensorRT Python API 8.x 升級至 10.x 的三大遷移重點：named tensor API、enqueueV3、build_serialized_network；以及新增與移除的 API 清單。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/API
tags:
  - TensorRT
  - Python遷移
  - TRT8to10
  - enqueueV3
  - API升級
---

# Python 程式碼從 TensorRT 8.x 遷移至 10.x

> Python API **不支援 QNX** 平台。

---

## 1. I/O Buffer 分配：Binding → Named Tensor API

### 核心變更

| 項目 | TRT 8.x（舊） | TRT 10.x（新） |
|------|-------------|--------------|
| 迭代方式 | `for binding in engine:` | `for i in range(engine.num_io_tensors):` |
| 取得名稱 | 直接迭代得到名稱 | `engine.get_tensor_name(i)` |
| 取得形狀 | `engine.get_binding_shape(binding)` | `engine.get_tensor_shape(tensor_name)` |
| 取得資料型別 | `engine.get_binding_dtype(binding)` | `engine.get_tensor_dtype(tensor_name)` |
| 判斷輸入/輸出 | `engine.binding_is_input(binding)` | `engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT` |

```python
# TRT 10.x 新寫法
for i in range(engine.num_io_tensors):
    tensor_name = engine.get_tensor_name(i)
    size = trt.volume(engine.get_tensor_shape(tensor_name))
    dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
    host_mem = cuda.pagelocked_empty(size, dtype)
    device_mem = cuda.mem_alloc(host_mem.nbytes)
    if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
        inputs.append(HostDeviceMem(host_mem, device_mem))
    else:
        outputs.append(HostDeviceMem(host_mem, device_mem))
```

---

## 2. 推論執行：enqueueV2 → enqueueV3

| 項目 | TRT 8.x（舊） | TRT 10.x（新） |
|------|-------------|--------------|
| 執行 API | `execute_async_v2(bindings=[...], stream_handle=...)` | `execute_async_v3(stream_handle=...)` |
| Bindings 傳遞方式 | 直接傳入 `bindings` 參數 | **不再支援**；改用 `set_tensor_address()` 預先設定 |

```python
# TRT 10.x：先 set_tensor_address，再執行
for i in range(engine.num_io_tensors):
    context.set_tensor_address(engine.get_tensor_name(i), bindings[i])

context.execute_async_v3(stream_handle=stream.handle)
stream.synchronize()
```

---

## 3. Engine Build：build_serialized_network

| 項目 | TRT 8.x（舊） | TRT 10.x（新） |
|------|-------------|--------------|
| 標準路徑 | `build_serialized_network()` 若無則 fallback `build_engine()` + `serialize()` | `build_serialized_network()` **永遠可用** |
| 錯誤處理 | `except AttributeError` | 檢查回傳值是否為 `None` |

```python
# TRT 10.x 寫法
engine_bytes = builder.build_serialized_network(network, config)
if engine_bytes is None:
    log.error("Failed to create engine")
    sys.exit(1)
```

---

## 4. 新增的 Python API（10.x）

### 新增型別

- `ExecutionContextAllocationStrategy`
- `IGpuAsyncAllocator`
- `InterfaceInfo`
- `IPluginResource`
- `IPluginV3`（→ 見 [[TRT1050-IL-Ch18-PluginsAPIMigration]]）
- `IStreamReader`
- `IVersionedInterface`

### 新增方法/屬性（重要摘錄）

| 類別 | 新增 API | 用途 |
|------|---------|------|
| `ICudaEngine` | `minimum_weight_streaming_budget`、`streamable_weights_size`、`weight_streaming_budget` | Weight Streaming 控制 |
| `ICudaEngine` | `is_debug_tensor()` | Debug tensor 查詢 |
| `IExecutionContext` | `set_debug_listener()`、`set_tensor_debug_state()` | Debug 設定 |
| `IExecutionContext` | `update_device_memory_size_for_shapes()` | 動態 shape 記憶體更新 |
| `IGpuAllocator` | `allocate_async()`、`deallocate_async()` | 非同步記憶體分配 |
| `INetworkDefinition` | `add_plugin_v3()` | 加入 IPluginV3 層 |
| `INetworkDefinition` | `mark_debug()`、`unmark_debug()`、`is_debug_tensor()` | Debug tensor 標記 |

---

## 5. 已移除的 Python API（重要清單）

| 移除的 API | 替代方案 |
|-----------|---------|
| `BuilderFlag.ENABLE_TACTIC_HEURISTIC` | Builder optimization level 2 |
| `BuilderFlag.STRICT_TYPES` | `DIRECT_IO` + `PREFER_PRECISION_CONSTRAINTS` + `REJECT_EMPTY_ALGORITHMS` |
| `EngineCapability.DEFAULT` | `EngineCapability.STANDARD` |
| `EngineCapability.kSAFE_DLA` | `EngineCapability.DLA_STANDALONE` |
| `EngineCapability.SAFE_GPU` | `EngineCapability.SAFETY` |
| `IBuilder.max_batch_size` | 隱式 batch 已移除 |
| `IBuilderConfig.max_workspace_size` | `set_memory_pool_limit(MemoryPoolType.WORKSPACE)` |
| `ICudaEngine.binding_is_input()` | `get_tensor_mode()` |
| `ICudaEngine.get_binding_shape()` | `get_tensor_shape()` |
| `ICudaEngine.get_binding_dtype()` | `get_tensor_dtype()` |
| `ICudaEngine.num_bindings()` | `num_io_tensors()` |
| `IExecutionContext.set_binding_shape()` | `set_input_shape()` |
| `IFullyConnectedLayer` | `IMatrixMultiplyLayer` |
| `INetworkDefinition.add_fully_connected()` | `add_matrix_multiply()` |
| `INetworkDefinition.add_rnn_v2()` | `add_loop()`（見 [[TRT1050-IL-Ch19-WorkWithLoops]]） |
| `INetworkDefinition.add_convolution()` | `add_convolution_nd()` |
| `NetworkDefinitionCreationFlag.EXPLICIT_BATCH` | TRT 10.0 移除（預設行為） |
| `ProfilingVerbosity.VERBOSE` | `ProfilingVerbosity.DETAILED` |
| `ResizeMode` | `InterpolationMode` |
| `SliceMode` | `SampleMode` |
| `SampleMode.DEFAULT` | `SampleMode.STRICT_BOUNDS` |

---

## 相關筆記

- [[TRT1050-AP-Ch03-MigrationGuide]] — 遷移指南總覽
- [[TRT1050-AP-Ch05-TRT8to10CAPI]] — C++ 遷移對應
- [[TRT1050-IL-Ch18-PluginsAPIMigration]] — Plugin V2 → V3 遷移
