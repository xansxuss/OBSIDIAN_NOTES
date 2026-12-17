---
title: "DeepStream 8.0 GXF App Python API"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GXF_App_Python_APIs.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF App Python API：Graph/Entity/Component/EntityGroup 階層、ComputeEntity/PyComputeEntity 與支援 DLPack 的 Tensor
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - Python
  - NVIDIA
---

GXF 的 Python App API，用 Python 程式組建圖並執行。階層：`Graph` →（`Entity`／`EntityGroup`／子 `Graph`）→ `Component`。

## Node（抽象基底）

`Graph`、`Entity`、`EntityGroup` 的抽象基底類別，需實作 `activate()`（啟用節點與其元件）與 `set_params()`（設定參數）。

## Graph（包裝 `nvidia::gxf::Graph`）

| 成員 | 說明 |
|---|---|
| `__init__(name='')` | 建立 Graph |
| `context` / `name` / `qualified_name` | context（子圖回傳父圖的 context）、名稱、含父圖名稱的完整名稱 |
| `set_name(value)` / `parent` / `set_parent(value)` / `as_subgraph_of(parent)` / `is_subgraph` | 名稱、父圖與子圖關係 |
| `aliases` / `update_alias(alias, value)` | 元件別名字典；更新未設定的別名會 raise `ValueError` |
| `get(alias)` | 取別名對應的值；別名未標為 visible 會 raise `ValueError` |
| `make_visible(alias, component)` | 把元件以別名標為可見；別名已存在會 raise `RuntimeError` |
| `add(node)` | 加入 Entity、EntityGroup 或 Graph；型別不支援會 raise `RuntimeError` |
| `load_extensions(extension_filenames=None, manifest_files=None, workspace='')` | 載入 GXF extension；以環境變數 `GXF_WORKSPACE` 為 workspace；若沒給檔案清單，會依圖中使用的 extension 自動產生 |
| `set_severity(log_level=logging.INFO)` | 設定 GXF 日誌等級：`NOTSET`(0)＝無、`ERROR`(40)、`WARN`(30)、`INFO`(20)、`DEBUG`(10)、`"VERBOSE"`(5)；等級錯誤會 raise `RuntimeError` |
| `activate()` / `set_params()` | 啟用圖與元件／設定參數 |
| `run()` / `run_async()` / `interrupt()` / `wait()` | 阻塞執行／非同步執行／中斷／等待完成 |
| `destroy()` | 銷毀圖與其 context |
| `save(filename)` | 把圖存成檔案 |

## Entity（包裝 `nvidia::gxf::Entity`）

| 成員 | 說明 |
|---|---|
| `__init__(name='', is_system_entity=False)` | 建立 entity |
| `context` / `eid` / `name` / `qualified_name` | context、唯一 ID、名稱、含圖名的完整名稱 |
| `components` / `named_components` | 元件清單／具名元件字典 |
| `set_graph(value)` | 設定所屬的圖 |
| `is_system_entity` / `set_system_entity_flag(flag)` | 是否為 system entity |
| `add(component, visible_as=None)` | 加入元件，可用 `visible_as` 別名讓它在圖中可見；非 Component 物件會 raise `Exception` |
| `activate()` / `set_params()` | 啟用／設定元件參數 |

## Component

各 extension 的元件都繼承此基底類別，並覆寫：

- `gxf_native_type`：完整 C++ 型別名稱（字串）。
- `_validation_info_parameters`：參數資訊（dict）。

| 成員 | 說明 |
|---|---|
| `__init__(type, name, **params)` | 建立元件 |
| `get_gxf_type()`（classmethod） | 取得原生 GXF 型別 |
| `name` / `type` / `entity` / `params` / `tid` / `cid` / `context` | 名稱、型別、所屬 entity、參數、型別 ID、元件 ID、context |
| `add_to(entity)` / `set_entity(entity)` | 加入 entity／設定所屬 entity（已屬於某 entity 會 raise `RuntimeError`） |
| `validate_params(params)` | 驗證參數，回傳 bool |
| `set_param(param, value)` / `get_param(param)` | 設定／取得單一參數；找不到會 raise `ValueError` |
| `set_params()` | 設定元件所有參數 |

## EntityGroup

把多個 entity 分組（包裝 `nvidia::gxf::Entity`）。成員：`__init__(name='')`、`graph` / `set_graph(value)`、`context`、`name`、`qualified_name`、`add(entities)`（單一或多個 Entity）、`activate()`、`set_params()`。

## ComputeEntity 與 PyComputeEntity

在圖中加入帶有基本 scheduling term 的 entity，可再加入 codelet 放自訂程式碼。

- `ComputeEntity(name='', count=-1, recess_period=0, **kwargs)`：`count >= 0` 就加 `CountSchedulingTerm`（`-1` 表示可無限執行）；`recess_period > 0`（ns）就加 `PeriodicSchedulingTerm`。
- `PyComputeEntity(name='', count=100, recess_period=0, **kwargs)`：容納以 **Python** 實作的 codelet，其他同上（`count` 預設 100）。

`add_codelet(codelet, min_message_available=1, min_message_reception=1, rx_capacity=1, tx_capacity=1)`（`PyComputeEntity` 版本多一個 `name` 與 `**params`）會自動處理佇列：

| 條件 | 自動加入 |
|---|---|
| codelet 參數含 `nvidia::gxf::Transmitter` | `DoubleBufferTransmitter` ＋ `DownstreamReceptiveSchedulingTerm`（用 `min_message_reception`、`tx_capacity`） |
| codelet 參數含 `nvidia::gxf::Receiver` | `DoubleBufferReceiver` ＋ `MessageAvailableSchedulingTerm`（用 `min_message_available`、`rx_capacity`） |

## standard_methods（模組 `gxf.std.standard_methods`）

| 函式 | 說明 |
|---|---|
| `connect(src, target, graph=None)` | 連接圖內兩個佇列元件 |
| `enable_job_statistics(g, name='__job_stats', **kwargs)` | 在圖中加入 `JobStatistics` |
| `set_scheduler(g, sch)` | 為圖設定排程器元件 |
| `set_clock(g, clock)` | 為圖設定 clock，需要 clock 的元件可共用 |
| `_generate_name(base_name, extra_length=GXF_NAME_EXTRA_LENGTH)` | 產生 `{base_name}_*` 的隨機名稱（`GXF_NAME_EXTRA_LENGTH = 7`） |

## Tensor（`gxf.std`）

多維、同資料型別元素的陣列。實作 **DLPack**、**array_interface** 與 **cuda_array_interface** 協定，可與其他深度學習框架零拷貝交換資料。

```python
import numpy as np
from gxf.std import Tensor
arr = np.random.rand(3, 4)
tensor = Tensor.as_tensor(arr)       # 零拷貝（物件需支援 DLPack／array interface／CUDA array interface）
tensor2 = Tensor.from_dlpack(arr)    # 由支援 DLPack 的物件建立，零拷貝
```

| 成員 | 說明 |
|---|---|
| `Tensor()` | 建立空 Tensor |
| `as_tensor(obj)` / `from_dlpack(obj)`（static） | 由其他框架物件建立（零拷貝） |
| `__dlpack__(stream=None)` / `__dlpack_device__()` | 回傳包裝 DLPack 表示／裝置的 PyCapsule |
| `get_tensor_info()` | 回傳 tuple：指標、大小、資料型別、rank、維度、strides |
| `shape()` / `element_type()` / `storage_type()` | 形狀、元素型別（`PrimitiveType`）、儲存型別（`kHost`／`kDevice`／`kSystem`） |
| `reshape(tensor_description, allocator)` | 依 `TensorDescription` 重塑 |
| `reshape_custom(shape, element_type, bytes_per_element, strides, storage_type, allocator)` | 以自訂參數重塑 |
| `get_tensor_description()` | 取得目前的 `TensorDescription` |
| `add_to_entity(entity, tensor=None, name=None)`（static） | 把 Tensor 加到 entity（未給則建空 Tensor） |
| `get_from_entity(entity, name=None)`（static） | 從 entity 取得 Tensor |
| `find_all_from_entity(entity)` | 找出 entity 內所有 Tensor |

C++ 對應 API：[[DS800-GC-13-App-Cpp-APIs]]；核心 Python API：[[DS800-GC-17-Core-Python-APIs]]。
