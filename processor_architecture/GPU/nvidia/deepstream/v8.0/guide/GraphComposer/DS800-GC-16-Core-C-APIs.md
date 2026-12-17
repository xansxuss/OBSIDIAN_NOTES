---
title: "DeepStream 8.0 GXF 核心 C API"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/GXF_Core_C_APIs.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 核心 C API（gxf/core/gxf.h）：context、extension、圖執行、entity、component、參數與 EntityGroup 函式
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GraphComposer
tags:
  - DeepStream
  - GraphComposer
  - GXF
  - NVIDIA
---

GXF 核心 C API（標頭 `gxf/core/gxf.h`）。所有函式回傳 `gxf_result_t`，以 `GXF_SUCCESS` 表示成功；多數函式第一個參數為 `gxf_context_t context`。

## Context（執行環境）

| 項目 | 說明 |
|---|---|
| `gxf_context_t` / `kNullContext` / `kGxfCoreVersion` | context 型別、空值、核心版本 |
| `GxfContextCreate(&context)` | 建立 context |
| `GxfContextCreateShared(shared, &context)` | 由共享 context 建立新 context |
| `GxfGetSharedContext(context, &shared)` | 取得 context 的共享 context |
| `GxfContextDestroy(context)` | 銷毀 context |

### `gxf_result_t` 結果碼（依類別）

| 類別 | 代表值 |
|---|---|
| 一般 | `GXF_SUCCESS`、`GXF_FAILURE`、`GXF_NOT_IMPLEMENTED`、`GXF_FILE_NOT_FOUND`、`GXF_INVALID_ENUM`、`GXF_NULL_POINTER`、`GXF_UNINITIALIZED_VALUE` |
| 引數 | `GXF_ARGUMENT_NULL`、`GXF_ARGUMENT_OUT_OF_RANGE`、`GXF_ARGUMENT_INVALID` |
| 記憶體／Context | `GXF_OUT_OF_MEMORY`、`GXF_MEMORY_INVALID_STORAGE_MODE`、`GXF_CONTEXT_INVALID` |
| Extension／Factory | `GXF_EXTENSION_NOT_FOUND`、`…_FILE_NOT_FOUND`、`…_NO_FACTORY`、`GXF_FACTORY_TOO_MANY_COMPONENTS`、`…_DUPLICATE_TID`、`…_UNKNOWN_TID`、`…_ABSTRACT_CLASS`、`…_UNKNOWN_CLASS_NAME`、`…_INVALID_INFO`、`…_INCOMPATIBLE` |
| Entity | `GXF_ENTITY_NOT_FOUND`、`…_NAME_EXCEEDS_LIMIT`、`…_COMPONENT_NOT_FOUND`、`…_CAN_NOT_ADD/REMOVE_COMPONENT_AFTER_INITIALIZATION`、`…_MAX_COMPONENTS_LIMIT_EXCEEDED` |
| 參數 | `GXF_PARAMETER_NOT_FOUND`、`…_ALREADY_REGISTERED`、`…_INVALID_TYPE`、`…_OUT_OF_RANGE`、`…_NOT_INITIALIZED`、`…_CAN_NOT_MODIFY_CONSTANT`、`…_PARSER_ERROR`、`…_NOT_NUMERIC`、`…_MANDATORY_NOT_SET` |
| Contract／生命週期 | `GXF_CONTRACT_INVALID_SEQUENCE`、`…_PARAMETER_NOT_SET`、`GXF_CONTRACT_MESSAGE_NOT_AVAILABLE`、`GXF_INVALID_LIFECYCLE_STAGE`、`GXF_INVALID_EXECUTION_SEQUENCE`、`GXF_REF_COUNT_NEGATIVE` |
| 查詢／資料 | `GXF_RESULT_ARRAY_TOO_SMALL`、`GXF_INVALID_DATA_FORMAT`、`GXF_EXCEEDING_PREALLOCATED_SIZE`、`GXF_QUERY_NOT_ENOUGH_CAPACITY`、`…_NOT_APPLICABLE`、`…_NOT_FOUND`、`GXF_NOT_FINISHED` |
| 網路／IPC／資源 | `GXF_HTTP_GET_FAILURE`、`GXF_HTTP_POST_FAILURE`、`GXF_ENTITY_GROUP_NOT_FOUND`、`GXF_RESOURCE_NOT_INITIALIZED`、`GXF_RESOURCE_NOT_FOUND`、`GXF_CONNECTION_BROKEN`、`GXF_CONNECTION_ATTEMPTS_EXCEEDED`、`GXF_IPC_CONNECTION_FAILURE`、`GXF_IPC_CALL_FAILURE`、`GXF_IPC_SERVICE_NOT_FOUND` |

## Extension

| 函式 | 說明 |
|---|---|
| `GxfLoadExtensions(context, info)` | 直接以檔名，或間接以 manifest 檔載入一或多個 extension。元件加入 entity 之前，必須先載入對應 extension |
| `GxfLoadExtensionFromPointer(context, extension_ptr)` | 從指標載入 extension |
| `GxfLoadExtensionMetadataFiles(context, filenames, count)` | 載入中繼資料檔 |
| `GxfRegisterComponent(context, tid, name, base_name)` | 登錄元件 |
| `GxfRegisterComponentInExtension(context, component_tid, extension_tid)` | 在執行時把元件登錄到某 extension |

`GxfLoadExtensionsInfo`：`extension_filenames`＋`extension_filenames_count`、`manifest_filenames`＋`manifest_filenames_count`（選用）、以及一個選用的基底目錄（會加在所有 extension 檔名前，含 manifest 中的）。`kMaxExtensions` 是 extension 數量上限。

**Manifest 檔**是只有單一頂層項目 `extensions` 的 YAML，其下列出 GXF extension 共享函式庫的檔名，方便一次載入多個：

```yaml
extensions:
- gxf/std/libgxf_std.so
- gxf/cuda/libgxf_cuda.so
```

## 圖執行（Graph Execution）

| 函式 | 說明 |
|---|---|
| `GxfGraphLoadFile(context, filename, parameters_override[], num_overrides)` | 從 YAML 檔載入 entity 清單，可帶參數覆寫字串 |
| `GxfGraphSetRootPath(context, path)` | 設定載入時搜尋 YAML 檔的根資料夾 |
| `GxfGraphParseString(context, text, parameters_override[], num_overrides)` | 從 YAML 文字載入 entity 清單 |
| `GxfGraphActivate(context)` / `GxfGraphDeactivate(context)` | 啟用／停用所有 System 元件 |
| `GxfGraphRunAsync(context)` | 非同步開始執行圖 |
| `GxfGraphInterrupt(context)` | 中斷執行 |
| `GxfGraphWait(context)` | 等待圖執行結束 |
| `GxfGraphRun(context)` | 執行所有 System 元件並等待完成 |

典型流程：`GxfContextCreate` → `GxfLoadExtensions` → `GxfGraphLoadFile` → `GxfGraphActivate` → `GxfGraphRun` → `GxfGraphDeactivate` → `GxfContextDestroy`。

```c
gxf_context_t ctx;
GxfContextCreate(&ctx);                                  // 建立 context
const char* exts[] = {"gxf/std/libgxf_std.so"};
GxfLoadExtensionsInfo info = {exts, 1};                  // 簡化示意：實務請用完整欄位初始化
GxfLoadExtensions(ctx, &info);                           // 先載入 extension
GxfGraphLoadFile(ctx, "app.yaml", NULL, 0);             // 載入圖
GxfGraphActivate(ctx);                                   // 啟用
GxfGraphRun(ctx);                                        // 執行並等待結束
GxfGraphDeactivate(ctx);
GxfContextDestroy(ctx);                                  // 釋放
```

## Entity

| 項目 | 說明 |
|---|---|
| `gxf_uid_t` / `kNullUid` / `kUnspecifiedUid` / `gxf_tid_t` / `kMaxEntities` | UID 型別、空值、未指定值、型別 ID 型別、entity 數量上限 |
| `GxfEntityCreateInfo`（含 `GxfEntityCreateFlags`） | 建立 entity 的參數 |
| `GxfCreateEntity(context, info, &eid)` / `GxfCreateEntityAndGetItem(..., &item_ptr)` | 建立 entity（後者同時回傳 entity item 指標） |
| `GxfEntityActivate` / `GxfEntityDeactivate` / `GxfEntityDestroy` | 啟用／停用／銷毀 |
| `GxfEntityFind(context, name, &eid)` | 依名稱找 entity |
| `GxfEntityFindAll(context, &num_entities, entities)` | 找出所有 entity：`num_entities` 為 In/Out（緩衝區容量／實際數量），緩衝區由呼叫者配置 |
| `GxfEntityRefCountInc` / `GxfEntityRefCountDec` / `GxfEntityGetRefCount` | 引用計數加／減／查詢 |
| `GxfEntityGetStatus` / `GxfEntityStatusStr` | 取得（與轉字串）`gxf_entity_status_t` |
| `GxfEntityGetName` | 取得名稱 |
| `GxfEntityGetState` | 取得 `entity_state_t`（行為樹狀態：`GXF_BEHAVIOR_INIT`、`SUCCESS`、`RUNNING`、`FAILURE`、`UNKNOWN`） |
| `GxfEntityEventNotify` / `GxfEntityNotifyEventType` / `GxfEventStr` | 通知 entity 有事件（可含事件類型） |
| `GxfEntityIsValid` | entity 是否有效 |

`gxf_entity_status_t`：`NOT_STARTED`、`START_PENDING`、`STARTED`、`TICK_PENDING`、`TICKING`、`IDLE`、`STOP_PENDING`（皆以 `GXF_ENTITY_STATUS_` 為前綴）。`gxf_event_t`：`GXF_EVENT_CUSTOM`、`EXTERNAL`、`MEMORY_FREE`、`MESSAGE_SYNC`、`TIME_UPDATE`、`STATE_UPDATE`。

## Component

常數：`kMaxComponents`、`kMaxEntityNameSize`、`kMaxComponentNameSize`。

| 函式 | 說明 |
|---|---|
| `GxfComponentTypeId(context, name, &tid)` / `GxfComponentTypeName(context, tid, &name)` | 型別名稱 ↔ 型別 ID |
| `GxfComponentTypeNameFromUID(context, cid, &name)` | 由元件 UID 取型別名稱 |
| `GxfComponentName(context, cid, &name)` | 元件名稱 |
| `GxfComponentEntity(context, cid, &eid)` | 元件所屬 entity 的 UID |
| `GxfEntityGetItemPtr(context, eid, &ptr)` | 取得 entity item 指標 |
| `GxfComponentAdd(context, eid, tid, name, &cid)` / `GxfComponentAddAndGetPtr(...)` | 新增元件（後者並回傳元件指標） |
| `GxfComponentRemoveWithUID(context, cid)` / `GxfComponentRemove(context, eid, tid, name)` | 移除元件 |
| `GxfComponentAddToInterface(context, eid, cid, name)` | 把元件加入 entity 介面 |
| `GxfComponentFind(context, eid, tid, name, &offset, &cid)` / `GxfComponentFindAndGetPtr(...)` | 在 entity 內找元件（後者回傳指標） |
| `GxfComponentFindAll(context, eid, &num_cids, cids)` | 找出所有元件；超過容量時回傳 `GXF_QUERY_NOT_ENOUGH_CAPACITY` 並更新 `num_cids` 為實際數量 |
| `GxfComponentType(context, cid, &tid)` / `GxfComponentPointer(context, uid, tid, &ptr)` | 取型別 ID／元件指標 |
| `GxfComponentIsBase(context, derived, base, &result)` | 判斷某型別是否衍生自另一型別 |

## 參數（Parameter）

`kMaxParameters`；旗標 `gxf_parameter_flags_t`：`GXF_PARAMETER_FLAGS_NONE`、`OPTIONAL`、`DYNAMIC`。

每種型別都有成對的 `GxfParameterSetXxx(context, uid, key, value)` 與 `GxfParameterGetXxx(context, uid, key, &value)`：

| 型別 | 函式後綴 |
|---|---|
| 64 位元浮點／有號／無號整數 | `Float64`、`Int64`、`UInt64` |
| 32 位元有號／無號整數 | `Int32`、`UInt32` |
| 16 位元有號／無號整數 | `Int16`、`UInt16` |
| 8 位元有號／無號整數 | `Int8`、`UInt8` |
| 字串、布林 | `Str`、`Bool` |
| Handle（以元件 `cid` 設定） | `Handle` |

另有：

- **向量參數**：`GxfParameterSet1DDataTypeVector(..., value, length)`、`GxfParameterSet2DDataTypeVector(..., value, height, width)`，以及對應的 1D／2D Get。
- **YAML**：`GxfParameterSetFromYamlNode(context, uid, key, yaml_node, prefix)`。
- **檔案路徑**：`GxfParameterSetPath(context, uid, key, value)`。

## EntityGroup

| 函式 | 說明 |
|---|---|
| `kDefaultEntityGroupName` | 預設群組名稱 |
| `GxfCreateEntityGroup(context, name, &gid)` | 建立 entity group |
| `GxfUpdateEntityGroup(context, gid, eid)` | 更新 entity 所屬群組 |
| `GxfEntityGroupFindResources(context, eid, &num, cids)` | 找出 entity 所屬群組的所有資源（In/Out 容量規則同上） |
| `GxfEntityGroupId(context, eid, &gid)` / `GxfEntityGroupName(context, eid, &name)` | entity 所屬群組的 ID／名稱 |
| `GxfEntityResourceGetHandle(context, eid, type, resource_key, &res_cid)` | 取得資源元件 ID |

## 資訊查詢

| 函式／型別 | 說明 |
|---|---|
| `GxfRuntimeInfo(context, &gxf_runtime_info)` | GXF runtime 的版本與已載入 extension 清單（含 `num_extensions`） |
| `GxfExtensionInfo(context, tid, &gxf_extension_info_t)` | extension 的描述與元件清單（`num_components`） |
| `GxfComponentInfo(context, tid, &gxf_component_info_t)` | 元件的描述與參數清單（`num_parameters`） |
| `GxfGetParameterInfo(context, cid, key, &gxf_parameter_info_t)` | 單一參數的描述 |
| `GxfParameterTypeStr` / `GxfParameterFlagTypeStr` | 參數型別／旗標轉字串 |
| `GxfRedirectLog(context, FILE*)` | 把日誌導向檔案 |

`gxf_parameter_type_t`：`CUSTOM`、`HANDLE`、`STRING`、`INT64`、`UINT64`、`FLOAT64`、`BOOL`、`INT32`、`FILE`、`INT8`、`INT16`、`UINT8`、`UINT16`、`UINT32`、`FLOAT32`、`COMPLEX64`、`COMPLEX128`。

## 其他

| 函式 | 說明 |
|---|---|
| `GxfResultStr(result)` | 結果碼轉字串描述 |
| `isSuccessful(result)` | 判斷結果是否成功 |
| `GxfSetSeverity(context, severity)` / `GxfGetSeverity(...)` | 設定／取得日誌等級（`gxf_severity_t`） |

相關：[[DS800-GC-15-Core-Cpp-APIs]]（C++ 封裝）、[[DS800-GC-17-Core-Python-APIs]]（Python 綁定）。
