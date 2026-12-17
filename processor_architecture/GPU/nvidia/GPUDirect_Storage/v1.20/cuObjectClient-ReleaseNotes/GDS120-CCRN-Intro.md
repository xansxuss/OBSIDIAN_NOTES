---
title: GDS 1.20 cuObject Client Release Notes Intro - NVIDIA cuObject client Release Notes
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-client-release-notes/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObject Client Release Notes」Intro：NVIDIA cuObject client Release Notes。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjectClient-ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# NVIDIA cuObject client Release Notes

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-client-release-notes/index.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

Release information for NVIDIA® cuObject client.

| Version | Date | cuObject client libraries with CUDA Release |
|---|---|---|
| v1.4.0 | Nov 4, 2026 | 13.5 |
| v1.3.1 | Sep 16, 2026 | 13.4.1 |
| v1.3.0 | Aug 18, 2026 | 13.4 |
| v1.2.0 | May 26, 2026 | 13.3 |
| v1.0.0 | Jan 12, 2026 | 13.1.1 |

Release information for NVIDIA® cuObject client for developers and users.

cuObject is a high-performance suite of libraries designed to enable direct data transfers between GPU memory or system memory and object storage (S3-compatible) solution via RDMA. By relying on RDMA operations, rather than TCP transfer methods, cuObject both avoids using CPU kernel code for TCP processing and can bypass the CPU for data payloads. cuObject eliminates the traditional bottleneck of staging data in local scratch file systems, enabling high-throughput data ingestion for AI training and inference at scale.

## Architecture Overview

cuObject consists of two primary components:

- cuObjClient: Provides client-side APIs for GET/PUT operations with user-defined callbacks for control path communication, while data path operations leverage RDMA for high-performance transfers.
- cuObjServer: Implements the RDMA-accelerated server side for S3-compatible object storage services, supporting multi-threaded concurrency, automatic connection management, and Dynamically Connected (DC) transport.

Refer to the following guides for more information about cuObject:

- https://docs.nvidia.com/gpudirect-storage/cuobject/index.html
- cuObject Client API spec

---
上一篇：（首篇）｜索引：[[GPUDirect_Storage/v1.20/cuObjectClient-ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-CCRN-Ch01-KeyFeaturesAndChanges]]
