---
title: GDS 1.20 cuObject Client Release Notes Ch1 - Key Features and Changes
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-client-release-notes/key-features-and-changes.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObject Client Release Notes」Ch1：Key Features and Changes。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjectClient-ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 1. Key Features and Changes

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-client-release-notes/key-features-and-changes.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

1.4.0

- Releasing EXT_RC_V1 support for Azure Blob Storage.
- Added dedicated configuration through cuobj.json and CUOBJ_ENV_PATH_JSON.
- Added runtime library version queries and NVTX profiling.

v1.3.1:

- Assorted bug fixes.

v1.3.0:

- Added support for RDMA token reset, enabling applications to reset a RDMA token when required. This allows the system to invalidate stale RDMA tokens, preventing unauthorized access from server nodes when required and improving the security of RDMA-based communication.

v1.2.0:

- Multipath failover/failback (across multiple InfiniBand or RoCE NICs)
- IPv6 support

v1.0.0:

- Zero-Copy Data Path: Direct RDMA transfers between client and server memory, eliminating CPU involvement in data movement
- GPUDirect RDMA Support: Native support for CUDA device memory and system memory
- Callback-Based Architecture: User-defined GET/PUT callbacks for control path communication
- Memory Registration APIs: cuMemObjGetDescriptor() and cuMemObjPutDescriptor()
- RDMA Token Management: cuMemObjGetRDMAToken() and cuMemObjPutRDMAToken() for manual descriptor control
- Context Management: getCtx() utility for extracting user context from callbacks
- Thread-Safe Operations: Concurrent GET/PUT operations on different registered buffers

---
上一篇：[[GDS120-CCRN-Intro]]｜索引：[[GPUDirect_Storage/v1.20/cuObjectClient-ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-CCRN-Ch02-KnownLimitations]]
