---
title: GDS 1.20 NVIDIA cuObject Overview Ch3 - API Reference for Developers
source: https://docs.nvidia.com/gpudirect-storage/cuobject/api-reference-for-developers.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「NVIDIA cuObject Overview」Ch3：API Reference for Developers。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObject
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 3. API Reference for Developers

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/api-reference-for-developers.html>（GDS v1.20）；章號與官方 PDF `cuobject.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

Integration requires modifying the S3 SDK on the client side and the storage software on the server side.

## 3.1. Client Side API (cuObject client library)

The client library manages RDMA configuration and memory registration.

Initialization

- cuObjClient(CUObjOps_t& ops, cuObjProto_t proto)

Data Operations

- cuObjGet(...)Initiates a GET operation by inserting the x-amz-rdma-token tag in the HTTP header. cuObjPut(...)Initiates a PUT operation by inserting the x-amz-rdma-token tag in the HTTP header. Both functions accept void *ctx, void *ptr (buffer), size_t size, and loff_t offset.

## 3.2. Server Side API (cuObject server library)

The server library handles RDMA buffer registration and performs RDMA operations.

Buffer Management

- registerBuffer(const void *ptr, size_t size)Registers a memory region for RDMA. allocHostBuffer(size_t size)Allocates pinned memory on the CPU.

Request Handling

- handleGetObject(...)Performs RDMA_WRITE to push data to the remote client. handlePutObject(...)Performs RDMA_READ to pull data from the remote client.

Memory Descriptors

- Supports simple blob data (registerBuffer) and scatter gather lists (getRDMABufferFromSgList).

---
上一篇：[[GDS120-CO-Ch02-TechnicalSpecificationsAndProtocols]]｜索引：[[GPUDirect_Storage/v1.20/cuObject/_index|索引]]｜下一篇：[[GDS120-CO-Ch04-SupportedS3Operations]]
