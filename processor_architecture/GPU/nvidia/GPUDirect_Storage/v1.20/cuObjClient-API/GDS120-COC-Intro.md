---
title: GDS 1.20 cuObjClient API Specification Intro - cuObjClient API Specification
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Intro：cuObjClient API Specification。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# cuObjClient API Specification

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/index.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

The cuObjClient library provides client-side C++ APIs to prepare GET and PUT operations for high-performance out-of-band RDMA I/O operations and GPUDirect Storage support.

Key features include:

- Memory registration and management for system memory and CUDA device memory.
- Synchronous GET and PUT operations with user-defined callbacks.
- Support for system, CUDA managed, and CUDA device memory.
- RDMA descriptor generation and management for registered memory.
- Telemetry and logging capabilities.
- Maximum memory registration size of 4 GiB - 64 KiB per buffer.

Protocol support:

- CUOBJ_PROTO_RDMA_DC_V1: RDMA Dynamically Connected version 1.

---
上一篇：（首篇）｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch01-Architecture]]
