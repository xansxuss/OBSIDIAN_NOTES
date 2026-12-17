---
title: GDS 1.20 cuObjClient API Specification Ch15 - Constants and Limits
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/constants-and-limits.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch15：Constants and Limits。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 15. Constants and Limits

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/constants-and-limits.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 15.1. Memory Limits

```text
#define CUOBJ_MAX_MEMORY_REG_SIZE (4ULL * 1024 * 1024 * 1024 - 64 * 1024)  // 4GiB - 64KiB
```

- Maximum memory registration size: 4 GiB - 64 KiB per cuMemObjGetDescriptor() call.

## 15.2. Protocol Constants

```text
#define OBJ_RDMA_V1 "CUOBJ"
```

- Protocol identifier string: "CUOBJ".
- Default protocol: CUOBJ_PROTO_RDMA_DC_V1 with value 1001.

## 15.3. Operation Limits

- I/O operations are split into chunks if they exceed MaxRequestCallbackSize.
- Each callback invocation receives a contiguous memory chunk.
- cuMemObjGetMaxRequestCallbackSize() returns the maximum callback size for a memory pointer.

---
上一篇：[[GDS120-COC-Ch14-RDMAPeerMemoryConfiguration]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch16-RDMAMultipathing]]
