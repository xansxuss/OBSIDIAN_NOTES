---
title: DeepStream 6.4 GXF App Python APIs
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GXF_App_Python_APIs.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF應用層Python API：Graph/Entity/EntityGroup/Component/ComputeEntity/PyComputeEntity/Tensor類別與connect、set_scheduler等標準方法。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GXF
  - API
  - Python
---

# DeepStream 6.4 GXF App Python APIs

## 一、類別

| 類別 | 主要成員 |
|------|---------|
| `Node`（ABC） | Graph / Entity / EntityGroup 的基底 |
| `Graph(Node)` | `__init__(name='')`、`add(node)`、`load_extensions(...)`、`run()`、`run_async()`、`wait()`、`destroy()`、`save(filename)` |
| `Entity(Node)` | `__init__(name='', is_system_entity=False)`、`add(component, visible_as=None)` |
| `EntityGroup(Node)` | `__init__(name='')`、`add(entities)` |
| `Component` | extension 元件基底；`__init__(type, name, **params)`、`add_to(entity)`、`set_param`、`get_param` |
| `ComputeEntity(Entity)` | `__init__(name='', count=-1, recess_period=0, **kwargs)`；`add_codelet(...)` |
| `PyComputeEntity(Entity)` | 同上但預設 `count=100` |
| `Tensor` | `as_tensor(obj)`、`from_dlpack(obj)`、`shape()`、`element_type()` |

- `ComputeEntity` 的 `count` / `recess_period` 會自動加上 Count / Periodic scheduling term；`-1` 表示不限次數

## 二、標準方法（`gxf.std.standard_methods`）

```python
connect(src: Component, target: Component, graph: Graph = None)
enable_job_statistics(g: Graph, name: str = '__job_stats', **kwargs) -> Component
set_scheduler(g: Graph, sch: Component) -> Component
set_clock(g: Graph, clock: Component) -> Component
```

## 三、流程範例

```python
from gxf.core import Graph
from gxf.std import ComputeEntity, GreedyScheduler, RealtimeClock
from gxf.std.standard_methods import connect, set_scheduler, set_clock
from gxf.sample import PingTx, PingRx

g = Graph(name="ping_graph")
g.load_extensions()

tx = ComputeEntity(name="tx", count=5)
ping_tx = tx.add_codelet(PingTx(name="ping_tx"))
rx = ComputeEntity(name="rx")
ping_rx = rx.add_codelet(PingRx(name="ping_rx"))

g.add(tx); g.add(rx)
connect(ping_tx.signal, ping_rx.signal, g)

clock = set_clock(g, RealtimeClock(name="clock"))
set_scheduler(g, GreedyScheduler(name="sched", clock=clock, stop_on_deadlock=True))

g.activate()
g.run()
g.destroy()
```

> Python 環境設定（PYTHONPATH / gxf.pth）見 [[DS640-GC-03-App-Dev-Workflow]]。

## 相關筆記

- [[DS640-GC-13-App-Cpp-APIs]]
- [[DS640-GC-17-Core-Python-APIs]]
