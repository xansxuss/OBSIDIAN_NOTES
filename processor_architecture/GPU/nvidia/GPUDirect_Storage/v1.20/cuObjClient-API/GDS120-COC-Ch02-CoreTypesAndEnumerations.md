---
title: GDS 1.20 cuObjClient API Specification Ch2 - Core Types and Enumerations
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/core-types-and-enumerations.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch2：Core Types and Enumerations。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 2. Core Types and Enumerations

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/core-types-and-enumerations.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 2.1. Error Types

```cpp
typedef enum cuObjErr_enum {
    CU_OBJ_SUCCESS = 0,    // Operation successfully completed
    CU_OBJ_FAIL = 1        // Operation failed
} cuObjErr_t;
```

## 2.2. Protocol Types

```cpp
typedef enum cuObjProto_enum {
    CUOBJ_PROTO_RDMA_DC_V1 = 1001,    // RDMA Dynamically Connected version 1
    CUOBJ_PROTO_MAX
} cuObjProto_t;
```

CUOBJ_PROTO_RDMA_DC_V1 is the supported protocol value for cuObjClient. Current behavior stores the proto value passed to the constructor and does not report an error for unsupported values.

## 2.3. Operation Types

```cpp
typedef enum cuObjOpType_enum {
    CUOBJ_GET = 0,        // GET operation
    CUOBJ_PUT = 1,        // PUT operation
    CUOBJ_INVALID = 9999
} cuObjOpType_t;
```

CUOBJ_GET and CUOBJ_PUT are the valid operation values for cuMemObjGetRDMAToken().

## 2.4. Memory Types

```cpp
typedef enum cuObjMemoryType_enum {
    CUOBJ_MEMORY_SYSTEM = 0,        // System (host) memory
    CUOBJ_MEMORY_CUDA_MANAGED = 1,  // CUDA unified/managed memory
    CUOBJ_MEMORY_CUDA_DEVICE = 2,   // CUDA device memory
    CUOBJ_MEMORY_UNKNOWN = 3,       // Unknown memory type
    CUOBJ_MEMORY_INVALID = 4        // Invalid memory type
} cuObjMemoryType_t;
```

---
上一篇：[[GDS120-COC-Ch01-Architecture]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch03-CuObjClientClassAPI]]
