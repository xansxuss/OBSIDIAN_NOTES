---
title: DeepStream 6.4 GXF Core C APIs
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/GXF_Core_C_APIs.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF核心C API：context、extension載入、圖執行、entity、component、純量與向量參數、資訊查詢與錯誤碼。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/GraphComposer
tags:
  - DeepStream
  - deepstream-6.4
  - GXF
  - API
  - C
---

# DeepStream 6.4 GXF Core C APIs

> 所有函式回傳 `gxf_result_t`（`GXF_SUCCESS` 或錯誤碼）。

## 一、型別

| 型別 | 說明 |
|------|------|
| `gxf_context_t` | context handle（`void*`），`kNullContext` = nullptr |
| `gxf_uid_t` | entity / component ID |
| `gxf_tid_t` | 型別 ID（兩個 64-bit：`hash1`、`hash2`） |
| `gxf_result_t` | 結果碼 |

常見錯誤碼：`GXF_SUCCESS`、`GXF_FAILURE`、`GXF_NOT_IMPLEMENTED`、`GXF_FILE_NOT_FOUND`、`GXF_INVALID_ENUM`、`GXF_ENTITY_NOT_FOUND`、`GXF_ENTITY_COMPONENT_NOT_FOUND`、`GXF_PARAMETER_NOT_FOUND`、`GXF_PARAMETER_ALREADY_REGISTERED`、`GXF_PARAMETER_INVALID_TYPE`、`GXF_PARAMETER_OUT_OF_RANGE`…

## 二、Context

```c
gxf_result_t GxfContextCreate(gxf_context_t* context);
gxf_result_t GxfContextCreate1(gxf_context_t shared, gxf_context_t* context);  // 與既有 context 共享 entity
gxf_result_t GxfContextDestroy(gxf_context_t context);                         // 一併銷毀所有 entity/component
```

## 三、Extensions（每 context 最多 1024）

```c
gxf_result_t GxfLoadExtensions(gxf_context_t context, const GxfLoadExtensionsInfo* info);
gxf_result_t GxfLoadExtensionMetadataFiles(gxf_context_t context, const char* const* filenames, uint32_t count);
gxf_result_t GxfRegisterComponent(gxf_context_t context, gxf_tid_t tid, const char* name, const char* base_name);
```

`GxfLoadExtensionsInfo`：extension 檔名陣列、manifest 檔名陣列、選填 base directory。

## 四、圖執行

```c
gxf_result_t GxfGraphLoadFile(gxf_context_t context, const char* filename,
                              const char* parameters_override[], const uint32_t num_overrides);
gxf_result_t GxfGraphSetRootPath(gxf_context_t context, const char* path);
gxf_result_t GxfGraphActivate(gxf_context_t context);
gxf_result_t GxfGraphDeactivate(gxf_context_t context);
gxf_result_t GxfGraphRunAsync(gxf_context_t context);
gxf_result_t GxfGraphInterrupt(gxf_context_t context);
gxf_result_t GxfGraphWait(gxf_context_t context);
gxf_result_t GxfGraphRun(gxf_context_t context);      // 阻塞到全部 System 完成
```

### 最小執行範例

```c
#include "gxf/core/gxf.h"

int main(void) {
  gxf_context_t ctx;
  GxfContextCreate(&ctx);                                   // 1. 建 context

  const char *manifests[] = { "manifest.yaml" };
  GxfLoadExtensionsInfo info = {0};
  info.manifest_filenames = manifests;
  info.manifest_filenames_count = 1;
  GxfLoadExtensions(ctx, &info);                            // 2. 載入 extension

  GxfGraphLoadFile(ctx, "app.yaml", NULL, 0);               // 3. 載入圖
  GxfGraphActivate(ctx);                                    // 4. 啟用
  GxfGraphRunAsync(ctx);
  GxfGraphWait(ctx);                                        // 5. 等待完成
  GxfGraphDeactivate(ctx);
  GxfContextDestroy(ctx);                                   // 6. 銷毀
  return 0;
}
```

## 五、Entities

```c
gxf_result_t GxfCreateEntity(gxf_context_t context, const GxfEntityCreateInfo* info, gxf_uid_t* eid);
gxf_result_t GxfEntityActivate(gxf_context_t context, gxf_uid_t eid);
gxf_result_t GxfEntityDeactivate(gxf_context_t context, gxf_uid_t eid);   // 等待執行中工作完成
gxf_result_t GxfEntityDestroy(gxf_context_t context, gxf_uid_t eid);
gxf_result_t GxfEntityFind(gxf_context_t context, const char* name, gxf_uid_t* eid);
gxf_result_t GxfEntityFindAll(gxf_context_t context, uint64_t* num_entities, gxf_uid_t* entities);
gxf_result_t GxfEntityRefCountInc(gxf_context_t context, gxf_uid_t eid);
gxf_result_t GxfEntityRefCountDec(gxf_context_t context, gxf_uid_t eid);
gxf_result_t GxfEntityGetStatus(gxf_context_t context, gxf_uid_t eid, gxf_entity_status_t* status);
gxf_result_t GxfEntityEventNotify(gxf_context_t context, gxf_uid_t eid);  // 通知非同步事件
```

## 六、Components（每 entity / extension 最多 1024）

```c
gxf_result_t GxfComponentTypeId(gxf_context_t context, const char* name, gxf_tid_t* tid);
gxf_result_t GxfComponentTypeName(gxf_context_t context, gxf_tid_t tid, const char** name);
gxf_result_t GxfComponentName(gxf_context_t context, gxf_uid_t cid, const char** name);
gxf_result_t GxfComponentEntity(gxf_context_t context, gxf_uid_t cid, gxf_uid_t* eid);
gxf_result_t GxfComponentAdd(gxf_context_t context, gxf_uid_t eid, gxf_tid_t tid, const char* name, gxf_uid_t* cid);
gxf_result_t GxfComponentAddToInterface(gxf_context_t context, gxf_uid_t eid, gxf_uid_t cid, const char* name);
gxf_result_t GxfComponentFind(gxf_context_t context, gxf_uid_t eid, gxf_tid_t tid, const char* name,
                              int32_t* offset, gxf_uid_t* cid);
gxf_result_t GxfComponentType(gxf_context_t context, gxf_uid_t cid, gxf_tid_t* tid);
gxf_result_t GxfComponentPointer(gxf_context_t context, gxf_uid_t uid, gxf_tid_t tid, void** pointer);
```

## 七、參數

| 純量 Set / Get | 型別 |
|---------------|------|
| `GxfParameterSetFloat64` / `GetFloat64` | double |
| `GxfParameterSetInt64` / `GetInt64` | int64_t |
| `GxfParameterSetUInt64` / `GetUInt64` | uint64_t |
| `GxfParameterSetInt32` / `GetInt32` | int32_t |
| `GxfParameterSetStr` / `GetStr` | const char* |
| `GxfParameterSetBool` / `GetBool` | bool |
| `GxfParameterSetHandle` / `GetHandle` | gxf_uid_t |

```c
gxf_result_t GxfParameterSetInt64(gxf_context_t context, gxf_uid_t uid, const char* key, int64_t value);
```

向量（Float64 / Int64 / UInt64 / Int32）：

```c
GxfParameterSet1D<Type>Vector(context, uid, key, T* value, uint64_t length);
GxfParameterSet2D<Type>Vector(context, uid, key, T** value, uint64_t height, uint64_t width);
GxfParameterGet1D<Type>Vector(context, uid, key, T** value, uint64_t* length);   // 先呼叫 ...VectorInfo 取大小
GxfParameterGet2D<Type>Vector(context, uid, key, T** value, uint64_t* height, uint64_t* width);
```

## 八、資訊查詢與雜項

```c
gxf_result_t GxfRuntimeInfo(gxf_context_t context, gxf_runtime_info* info);
gxf_result_t GxfExtensionInfo(gxf_context_t context, gxf_tid_t tid, gxf_extension_info_t* info);
gxf_result_t GxfComponentInfo(gxf_context_t context, gxf_tid_t tid, gxf_component_info_t* info); // 需已有實例
gxf_result_t GxfGetParameterInfo(gxf_context_t context, gxf_tid_t cid, const char* key, gxf_parameter_info_t* info);
const char* GxfParameterTypeStr(gxf_parameter_type_t param_type);
const char* GxfResultStr(gxf_result_t result);     // 錯誤碼說明，勿 free
```

## 相關筆記

- [[DS640-GC-17-Core-Python-APIs]] — Python 對應
- [[DS640-GC-10-Graph-Execution-Engine]]
