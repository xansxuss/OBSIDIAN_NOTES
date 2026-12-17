---
title: "DeepStream 8.0 GXF 核心 Python API"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GXF_Core_Python_APIs.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 核心 Python API：context、extension、graph、entity、EntityGroup、component 與參數函式（C API 的 Python 綁定）
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - Python
  - NVIDIA
---

GXF 核心 Python API，是 C API（見 [[DS800-GC-16-Core-C-APIs]]）的 Python 綁定。context、entity、component 等識別碼在 Python 中多為整數（`int`）。函式在失敗時會 raise 例外；多數 `set_*` 函式沒有回傳值。

## Context

| 函式 | 說明 |
|---|---|
| `context_create()` | 建立 GXF context，回傳代表該 context 的整數 |
| `context_destroy(context)` | 銷毀 context |

## Extension

| 函式 | 說明 |
|---|---|
| `load_extensions(context, extension_filenames=[], manifest_filenames=[], base_directory='')` | 載入 extension 共享函式庫或 manifest；`base_directory` 會加在檔名前 |
| `get_extension_list(context)` | 取得已載入 extension 的清單 |
| `get_extension_info(context, uuid)` | 取得指定 extension 的資訊 |

## Graph

| 函式 | 說明 |
|---|---|
| `graph_load_file(context, filename)` | 載入圖檔（YAML） |
| `set_root_filepath(context, filename)` | 設定圖的根檔案路徑 |
| `_subgraph_load_file(context, filename, entity_prefix, parent_eid, prerequisites)` | 內部使用：載入 subgraph 檔並指定 entity 前綴、父 entity 與前置條件 |
| `graph_activate(context)` / `graph_deactivate(context)` | 啟用／停用圖 |
| `graph_run(context)` | 阻塞執行 |
| `graph_run_async(context)` | 非同步執行 |
| `graph_interrupt(context)` | 中斷 |
| `graph_wait(context)` | 等待完成 |
| `graph_save(context, filename)` | 把 context 內的圖存成檔案 |
| `gxf_set_severity(context, severity)` | 設定日誌等級 |

```python
# 以核心 API 載入並執行一個圖（概念示意）
ctx = context_create()
load_extensions(ctx, extension_filenames=["gxf/std/libgxf_std.so"])
graph_load_file(ctx, "app.yaml")
graph_activate(ctx)
graph_run(ctx)           # 阻塞到執行結束
graph_deactivate(ctx)
context_destroy(ctx)
```

## Entity

| 項目 | 說明 |
|---|---|
| `gxf_entity_create_info` | 類別：欄位 `entity_name`（str）、`flags`（int） |
| `entity_create(context, info)` | 建立 entity，回傳其 eid |
| `entity_activate` / `entity_deactivate` / `entity_destroy`（`context, eid`） | 啟用／停用／銷毀 |
| `entity_find(context, entity_name)` | 依名稱找 eid |
| `entity_find_all(context)` | 取得所有 entity 的 eid |
| `entity_ref_count_inc` / `entity_ref_count_dec`（`context, eid`） | 引用計數加／減 |
| `entity_get_state(context, eid)` / `entity_get_status(context, eid)` | 取得 entity 的狀態／執行狀態 |
| `entity_event_notify(context, eid)` / `entity_notify_event_type(context, eid)` | 通知 entity 有事件（後者含事件類型） |

## EntityGroup

| 函式 | 說明 |
|---|---|
| `entity_group_create(context, name)` | 建立 entity group，回傳 gid |
| `entity_group_add(context, gid, eid)` | 把 entity 加入群組 |

## Component

| 項目 | 說明 |
|---|---|
| `gxf_tid_t` | 型別 ID 類別，由兩個整數 `hash1`、`hash2` 組成 |
| `gxf_uid_t` | UID 類別（整數） |
| `get_component_list(context, uuid)` | 取得某 extension 的元件清單 |
| `get_component_info(context, uuid)` | 取得元件資訊 |
| `get_param_list(context, uuid)` | 取得元件的參數清單 |
| `get_param_info(context, uuid, key)` | 取得單一參數資訊 |
| `component_add(context, eid, tid, name)` | 在 entity 新增元件，回傳 cid |
| `component_find(context, eid, tid, component_name)` | 在 entity 內找元件 |
| `component_type_id(context, component_name)` / `component_type_name(context, tid)` | 型別名稱 ↔ 型別 ID |
| `component_add_to_interface(context, eid, cid, name)` | 把元件加入 entity 介面 |

## 參數

### 基本型別

每種型別都有成對的 `parameter_set_xxx(context, eid, key, value)` 與 `parameter_get_xxx(context, eid, key)`：

| 型別 | 後綴 |
|---|---|
| 浮點 | `float64`、`float32` |
| 整數 | `int64`、`uint64`、`int32` |
| 字串、布林 | `str`、`bool` |
| Handle（指向另一元件） | `handle` |

另有 `parameter_set_path(context, eid, key, value)`（檔案路徑）與 `parameter_set_from_yaml_node(context, eid, key, input)`（由 YAML 設定）。

### 向量參數

`<data_type>` 代表資料型別（如 float64、int32）：

- `parameter_set_1d_<data_type>_vector(context, eid, key, value, length)`
- `parameter_set_2d_<data_type>_vector(context, eid, key, value, height, width)`
- `parameter_get_1d_<data_type>_vector(context, eid, key, length)`
- `parameter_get_2d_<data_type>_vector(context, eid, key, height, width)`

相關：[[DS800-GC-14-App-Python-APIs]]（較高層的 App API）。
