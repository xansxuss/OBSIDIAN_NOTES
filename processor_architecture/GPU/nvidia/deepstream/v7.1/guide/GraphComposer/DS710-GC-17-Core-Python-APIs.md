---
title: DeepStream 7.1 GXF Core Python APIs
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/GXF_Core_Python_APIs.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 核心 Python API：context、extension、圖執行、entity / entity group、component 查詢、純量與向量參數存取，以及狀態碼對照。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-7.1
  - GXF
  - API
  - Python
---

# DeepStream 7.1 GXF Core Python APIs

C API 的 Python 綁定，失敗多數拋 `ValueError`。官方頁面無範例。

## 一、Context / Extension / Graph

| 函式 | 說明 |
|------|------|
| `context_create() -> int` | 建 context |
| `context_destroy(context)` | 銷毀 |
| `load_extensions(context, extension_filenames=[], manifest_filenames=[], base_directory='')` | 載入（每 context 最多 1024） |
| `get_extension_list(context) -> list` | 已載入 extension UUID |
| `get_extension_info(context, uuid) -> dict` | name、display_name、category、brief、description、version、author、license |
| `graph_load_file(context, filename)` | 載入 YAML |
| `set_root_filepath(context, filename)` | 圖根路徑 |
| `graph_activate` / `graph_run`（阻塞）/ `graph_run_async` / `graph_interrupt` / `graph_wait` / `graph_save(context, filename)` / `graph_deactivate` | 圖控制 |
| `gxf_set_severity(context, severity)` | 0 NONE、1 ERROR、2 WARNING、3 INFO、4 DEBUG、5 VERBOSE |

## 二、Entity

| 函式 | 說明 |
|------|------|
| `gxf_entity_create_info` | 類別：`entity_name`、`flags`（1 = system entity） |
| `entity_create(context, info) -> int` | 建立 |
| `entity_activate` / `entity_deactivate` / `entity_destroy` | 生命週期 |
| `entity_find(context, name) -> int` / `entity_find_all(context) -> list` | 查詢 |
| `entity_ref_count_inc` / `entity_ref_count_dec` | 參照計數 |
| `entity_get_state(context, eid) -> int` | 0 INIT、1 SUCCESS、2 RUNNING、3 FAILURE、4 UNKNOWN（行為樹） |
| `entity_get_status(context, eid) -> int` | 0 NOT_STARTED、1 START_PENDING、2 STARTED、3 TICK_PENDING、4 TICKING、5 IDLE、6 STOP_PENDING、7 MAX |
| `entity_event_notify(context, eid)` | 通知事件 |
| `entity_group_create(context, name) -> int` / `entity_group_add(context, gid, eid)` | EntityGroup |

## 三、Component（每 entity / extension 最多 1024）

| 函式 | 說明 |
|------|------|
| `get_component_list(context, uuid) -> list` | extension 內元件型別 UUID |
| `get_component_info(context, uuid) -> dict` | typename、display_name、brief、description、base_typename、is_abstract |
| `get_param_list(context, uuid) -> list` | 參數 key |
| `get_param_info(context, uuid, key) -> dict` | key、headline、description、gxf_parameter_type、rank、shape、flags、handle_type、default、max/min/step_value |
| `component_add(context, eid, tid, name) -> int` | 加元件 |
| `component_find(context, eid, tid, name) -> list` | 找元件（找不到拋錯） |
| `component_type_id(context, name) -> gxf_tid_t` | C++ 型別名 → tid |
| `component_type_name(context, tid) -> str` | tid → 型別名 |
| `component_add_to_interface(context, eid, cid, name)` | 加到 entity 別名表 |

## 四、參數

- 純量：`parameter_set_<type>(context, eid, key, value)` / `parameter_get_<type>(context, eid, key)`，type ∈ `float64`、`float32`、`int64`、`uint64`、`int32`、`str`、`handle`、`bool`
- `parameter_set_path(...)`、`parameter_set_from_yaml_node(context, eid, key, yaml_str)`
- 向量（`float64`、`int64`、`uint64`、`int32`）：
  - `parameter_set_1d_<type>_vector(context, eid, key, value, length)`
  - `parameter_set_2d_<type>_vector(context, eid, key, value, height, width)`
  - `parameter_get_1d_<type>_vector(context, eid, key, length)`（length 小於實際大小會拋錯）
  - `parameter_get_2d_<type>_vector(context, eid, key, height, width)`

## 五、使用範例（依 API 組合）

```python
import gxf.core as core          # 模組路徑依 /opt/nvidia/graph-composer/core 結構

ctx = core.context_create()
core.load_extensions(ctx, manifest_filenames=["manifest.yaml"])
core.graph_load_file(ctx, "app.yaml")

eid = core.entity_find(ctx, "Entity1")
tid = core.component_type_id(ctx, "nvidia::gxf::CountSchedulingTerm")
cid = core.component_find(ctx, eid, tid, "")[0]
core.parameter_set_int64(ctx, cid, "count", 20)  # 執行前改參數

core.graph_activate(ctx)
core.graph_run(ctx)
core.graph_deactivate(ctx)
core.context_destroy(ctx)
```

## 相關筆記

- [[DS710-GC-16-Core-C-APIs]]
- [[DS710-GC-14-App-Python-APIs]]
