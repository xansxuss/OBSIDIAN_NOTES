---
title: GDS 1.20 NVIDIA cuObject Overview Ch4 - Supported S3 Operations
source: https://docs.nvidia.com/gpudirect-storage/cuobject/supported-s3-operations.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「NVIDIA cuObject Overview」Ch4：Supported S3 Operations。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObject
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 4. Supported S3 Operations

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/supported-s3-operations.html>（GDS v1.20）；章號與官方 PDF `cuobject.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

NVIDIA provides support for the following S3 operations via RDMA offload.

| Operation | Description | Data Direction | Support Status |
|---|---|---|---|
| PUT / PUTFILE | Server pulls data from client via RDMA | Client to Server | Version 1 |
| GET / GETFILE | Server pushes data to client via RDMA | Server to Client | Version 1 |
| UPLOAD_PART | Chunked data upload (parallel or serial) | Client to Server | Version 1 |
| RANGE_GET | Byte range fetch from object | Server to Client | Version 1 |

---
上一篇：[[GDS120-CO-Ch03-APIReferenceForDevelopers]]｜索引：[[GPUDirect_Storage/v1.20/cuObject/_index|索引]]｜下一篇：（最後一篇）
