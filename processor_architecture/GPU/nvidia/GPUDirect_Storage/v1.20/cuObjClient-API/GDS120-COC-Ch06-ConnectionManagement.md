---
title: GDS 1.20 cuObjClient API Specification Ch6 - Connection Management
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/connection-management.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch6：Connection Management。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 6. Connection Management

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/connection-management.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 6.1. isConnected

Checks whether the client is connected and ready for operations.

```text
bool isConnected(void);
```

Returns:

- true if the client is connected and operational.
- false otherwise.

---
上一篇：[[GDS120-COC-Ch05-IOOperations]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch07-StaticUtilityMethods]]
