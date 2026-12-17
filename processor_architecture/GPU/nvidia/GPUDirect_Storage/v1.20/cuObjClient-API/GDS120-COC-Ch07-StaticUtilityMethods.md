---
title: GDS 1.20 cuObjClient API Specification Ch7 - Static Utility Methods
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/static-utility-methods.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch7：Static Utility Methods。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 7. Static Utility Methods

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/static-utility-methods.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 7.1. getCtx

Extracts the user context from the callback handle.

```cpp
static void* getCtx(const void* handle);
```

Parameters:

- handle: Handle from the GET or PUT callback function.

Returns:

- User context pointer that was passed to cuObjGet() or cuObjPut().
- nullptr if handle is null or no context is active for this callback.

Notes:

- This API must be called within the callback to retrieve the user’s context.
- The handle parameter is the first parameter passed to the callback.

## 7.2. getMemoryType

Determines the memory type of a pointer.

```cpp
static cuObjMemoryType_t getMemoryType(const void* ptr);
```

Parameters:

- ptr: Memory pointer to analyze.

Returns:

- Memory type enumeration, cuObjMemoryType_t.
- CUOBJ_MEMORY_INVALID for ptr == nullptr.

Possible values:

- CUOBJ_MEMORY_SYSTEM: System or host memory.
- CUOBJ_MEMORY_CUDA_MANAGED: CUDA managed memory.
- CUOBJ_MEMORY_CUDA_DEVICE: CUDA device memory.
- CUOBJ_MEMORY_UNKNOWN: Unknown memory type.
- CUOBJ_MEMORY_INVALID: Invalid memory type.

Notes:

- CUDA device memory returns CUOBJ_MEMORY_CUDA_DEVICE.
- CUDA unified or array memory returns CUOBJ_MEMORY_CUDA_MANAGED.
- Host memory, unregistered memory, and memory whose type cannot be determined return CUOBJ_MEMORY_SYSTEM.

---
上一篇：[[GDS120-COC-Ch06-ConnectionManagement]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch08-TelemetryManagement]]
