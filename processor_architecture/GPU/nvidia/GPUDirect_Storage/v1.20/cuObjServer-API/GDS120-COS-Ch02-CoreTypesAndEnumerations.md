---
title: GDS 1.20 cuObjServer API Specification Ch2 - Core Types and Enumerations
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/core-types-and-enumerations.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjServer API Specification」Ch2：Core Types and Enumerations。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjServer-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 2. Core Types and Enumerations

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/core-types-and-enumerations.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 2.1. Error Types

```cpp
typedef enum cuObjErr_enum {
    CU_OBJ_SUCCESS = 0,
    CU_OBJ_FAIL = 1
} cuObjErr_t;
```

## 2.2. Protocol Types

```cpp
typedef enum cuObjProto_enum {
    CUOBJ_PROTO_RDMA_DC_V1 = 1001,
    CUOBJ_PROTO_MAX
} cuObjProto_t;
```

CUOBJ_PROTO_RDMA_DC_V1 is the supported protocol value for cuObjServer. Current behavior accepts the proto argument in the constructor and does not report an error for unsupported values.

## 2.3. Operation Types

```cpp
typedef enum cuObjOpType_enum {
    CUOBJ_GET = 0,
    CUOBJ_PUT = 1,
    CUOBJ_INVALID = 9999
} cuObjOpType_t;
```

CUOBJ_GET and CUOBJ_PUT are the operation values used by the server I/O path.

## 2.4. Channel ID States

```cpp
typedef enum cuObjChannelIdState_enum {
    CHANNEL_ID_FREE = 0,
    CHANNEL_ID_ALLOCATED = 1,
    CHANNEL_ID_IN_USE = 2,
    INVALID_CHANNEL_ID = UINT16_MAX
} cuObjChannelIdState_t;
```

Applications normally use only INVALID_CHANNEL_ID, which is returned by allocateChannelId() when no channel is available.

## 2.5. Delay Modes

```cpp
typedef enum cuObjDelayMode {
    CUOBJ_DELAY_NONE = 0,
    CUOBJ_DELAY_BATCH = 1,
    CUOBJ_DELAY_ENTRY = 2,
    CUOBJ_DELAY_ADAPTIVE = 3,
    CUOBJ_DELAY_INVALID = 4
} cuObjDelayMode_t;
```

Delay mode controls the polling behavior used by synchronous handleGetObject() and handlePutObject() calls. The default is CUOBJ_DELAY_BATCH.

---
上一篇：[[GDS120-COS-Ch01-Architecture]]｜索引：[[GPUDirect_Storage/v1.20/cuObjServer-API/_index|索引]]｜下一篇：[[GDS120-COS-Ch03-RDMAConnectionBaseClass]]
