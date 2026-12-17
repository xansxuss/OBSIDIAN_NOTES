---
title: GDS 1.20 cuObjServer API Specification Intro - cuObjServer API Specification
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjServer API Specification」Intro：cuObjServer API Specification。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjServer-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# cuObjServer API Specification

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/index.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

The cuObjServer library provides server-side C++ APIs to create an RDMA-capable server endpoint, register host memory, prepare registered memory views, and service GET/PUT requests using RDMA descriptors received through the application control path.

Key features include:

- Server endpoint setup with IPv4 and IPv6 address support.
- Host memory registration for single-buffer and scatter-gather transfers.
- Synchronous GET/PUT operations.
- Optional asynchronous completion through poll().
- Per-thread channel allocation for concurrent callers.
- Configurable RDMA tuning parameters.
- Telemetry and logging capabilities.
- Maximum operation size of 1 GiB per handleGetObject() or handlePutObject() call.

Protocol support:

- CUOBJ_PROTO_RDMA_DC_V1 (RDMA Dynamically Connected version 1)

---
上一篇：（首篇）｜索引：[[GPUDirect_Storage/v1.20/cuObjServer-API/_index|索引]]｜下一篇：[[GDS120-COS-Ch01-Architecture]]
