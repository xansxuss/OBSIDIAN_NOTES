---
title: GDS 1.20 cuObjServer API Specification Ch1 - Architecture
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/architecture.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjServer API Specification」Ch1：Architecture。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjServer-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 1. Architecture

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/architecture.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

The application owns the control path between the client and server. The server receives the operation type, request size, remote buffer start address, and opaque RDMA descriptor over that control path. cuObjServer then uses a registered local host buffer and an allocated channel to complete the requested GET or PUT operation.

Typical flow:

1. Create a cuObjServer object with the server address, port, and protocol.
2. Verify readiness with isConnected().
3. Allocate a channel with allocateChannelId().
4. Allocate host memory or provide application-owned host memory.
5. Register the host memory with registerBuffer().
6. For each request, call handleGetObject() or handlePutObject().
7. For asynchronous submissions, call poll() on the same channel.
8. Complete cleanup with deRegisterBuffer(), free(), and freeChannelId().

---
上一篇：[[GDS120-COS-Intro]]｜索引：[[GPUDirect_Storage/v1.20/cuObjServer-API/_index|索引]]｜下一篇：[[GDS120-COS-Ch02-CoreTypesAndEnumerations]]
