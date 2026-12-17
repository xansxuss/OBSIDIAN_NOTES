---
title: GDS 1.20 cuObjClient API Specification Ch10 - Error Handling
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/error-handling.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch10：Error Handling。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 10. Error Handling

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/error-handling.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 10.1. Error Codes

- CU_OBJ_SUCCESS (0): Operation completed successfully.
- CU_OBJ_FAIL (1): Operation failed.

cuObjGet() and cuObjPut() return CU_OBJ_FAIL as the numeric ssize_t value 1 for invalid arguments detected before I/O submission.

## 10.2. Return Value Conventions

- Memory management APIs return the cuObjErr_t enumeration.
- I/O operations return ssize_t. Successful operations return the byte count. I/O and callback failures return negative values. Current pre-submission argument validation failures return CU_OBJ_FAIL.
- Connection status APIs return boolean values.
- Utility functions return pointers or specific types as documented.

## 10.3. Best Practices

Callbacks should return a non-negative byte count on success and a negative value on failure. To trigger retry behavior, return one of the retryable negative errno values listed in the RDMA Multipathing section.

---
上一篇：[[GDS120-COC-Ch09-CallbackInterface]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch11-ClientIPv6EndpointSupport]]
