---
title: GDS 1.20 cuObjClient API Specification Ch1 - Architecture
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/architecture.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch1：Architecture。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 1. Architecture

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/architecture.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

cuObjClient follows a callback-based architecture:

1. The user application creates a cuObjClient instance with callback operations.
2. Memory registration through cuMemObjGetDescriptor() prepares system memory or CUDA device memory buffers for RDMA.
3. I/O operations, such as cuObjGet() and cuObjPut(), trigger callbacks with RDMA information.
4. Callbacks handle the data transfer logic and communication with the server.
5. Cleanup through cuMemObjPutDescriptor() deregisters memory.

---
上一篇：[[GDS120-COC-Intro]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch02-CoreTypesAndEnumerations]]
