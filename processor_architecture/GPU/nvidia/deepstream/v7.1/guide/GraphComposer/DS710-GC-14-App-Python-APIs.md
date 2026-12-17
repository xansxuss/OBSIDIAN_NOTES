---
title: DeepStream 7.1 GXF App Python APIs
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GXF_App_Python_APIs.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 應用層 Python API：Graph / Entity / EntityGroup / Component / ComputeEntity / PyComputeEntity / Tensor 類別與 connect、set_scheduler 等標準方法。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - API
  - Python
---

# DeepStream 7.1 GXF App Python APIs

## 一、類別

| 類別 | 主要成員 |
|------|---------|
| `Node`（ABC） | Graph / Entity / EntityGroup 的基底；抽象 `activate()`、`set_params()` |
| `Graph(Node)` | `__init__(name='')`、`add(node)`、`load_extensions(...)`、`set_severity(log_level)`、`run()`、`run_async()`、`interrupt()`、`wait()`、`destroy()`、`save(filename)`、別名 / 子圖輔助 `get`、`make_visible`、`as_subgraph_of` |
| `Entity(Node)` | `__init__(name='', is_system_entity=False)`、`add(component, visible_as=None)`、`set_graph(value)` |
| `EntityGroup(Node)` | `__init__(name='')`、`add(entities)` |
| `Component` | extension 元件基底；子類別設 `gxf_native_type`、`_validation_info_parameters`；`__init__(type, name, **params)`、`add_to(entity)`、`set_param`、`get_param` |
| `ComputeEntity(Entity)` | `__init__(name='', count=-1, recess_period=0, **kwargs)`；`add_codelet(codelet, min_message_available=1, min_message_reception=1, rx_capacity=1, tx_capacity=1)` |
| `PyComputeEntity(Entity)` | 同上但預設 `count=100`；`add_codelet(name, codelet, ..., **params)` 加 Python codelet |
| `Tensor` | `as_tensor(obj)`、`from_dlpack(obj)`、`shape()`、`element_type()`、`storage_type()`、`reshape(...)`、`reshape_custom(...)`、`add_to_entity(...)`、`get_from_entity(...)`、`find_all_from_entity(entity)` |

- `ComputeEntity` 的 `count` / `recess_period` 會自動加上 Count / Periodic scheduling term；`-1` 表示不限次數
- `add_codelet` 依參數自動建立 rx/tx queue 與 MessageAvailable term

## 二、標準方法（`gxf.std.standard_methods`）

```python
connect(src: Component, target: Component, graph: Graph = None)
enable_job_statistics(g: Graph, name: str = '__job_stats', **kwargs) -> Component
set_scheduler(g: Graph, sch: Component) -> Component
set_clock(g: Graph, clock: Component) -> Component
```

## 三、流程範例（官方未附，依簽章組合，未測試）

```python
from gxf.core import Graph                        # 匯入路徑官方未列，依 workspace 結構推測
from gxf.std import ComputeEntity, GreedyScheduler, RealtimeClock
from gxf.std.standard_methods import connect, set_scheduler, set_clock
from gxf.sample import PingTx, PingRx

g = Graph(name="ping_graph")
g.load_extensions()                               # 依 GXF_WORKSPACE / 預設 workspace

tx = ComputeEntity(name="tx", count=5)
ping_tx = tx.add_codelet(PingTx(name="ping_tx"))
rx = ComputeEntity(name="rx")
ping_rx = rx.add_codelet(PingRx(name="ping_rx"))

g.add(tx); g.add(rx)
connect(ping_tx.signal, ping_rx.signal, g)       # 連接 queue

clock = set_clock(g, RealtimeClock(name="clock"))
set_scheduler(g, GreedyScheduler(name="sched", clock=clock, stop_on_deadlock=True))

g.activate()
g.run()            # 或 g.run_async(); g.wait()
g.destroy()
```

> Python 環境設定（PYTHONPATH / gxf.pth）見 [[DS710-GC-03-App-Dev-Workflow]]。

## 相關筆記

- [[DS710-GC-13-App-Cpp-APIs]]
- [[DS710-GC-17-Core-Python-APIs]]
