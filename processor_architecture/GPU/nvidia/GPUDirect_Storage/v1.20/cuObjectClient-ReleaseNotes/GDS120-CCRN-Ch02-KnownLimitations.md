---
title: GDS 1.20 cuObject Client Release Notes Ch2 - Known Limitations
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-client-release-notes/known-limitations.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObject Client Release Notes」Ch2：Known Limitations。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjectClient-ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 2. Known Limitations

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-client-release-notes/known-limitations.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

Shared Runtime and Configuration Selection:

cuFile and the cuObject client continue to share one process-wide runtime. Direct application use of both interfaces in the same process is unsupported in this release.

The first successful initialization selects the configuration used by the shared runtime. Initialization can occur explicitly or implicitly through an API call. Subsequent initialization does not load the other configuration file or switch the active configuration. Configuration selection can occur again after the shared runtime has been fully torn down.

A later cuObject initialization after cuFile initialization, or an explicit cuFileDriverOpen() after cuObject initialization, generates a WARN-level log message and retains the existing configuration. Implicit cuFile initialization paths may reuse the runtime without this warning. Warning visibility depends on the configured logging level.

## 2.1. Memory and Size Constraints

- Maximum Memory Registration: (4GiB - 64K) per cuMemObjGetDescriptor() call
- buffer_offset is ignored and defaults to 0 in the GET/PUT API calls.
- Concurrent GET/PUT operations on a single RDMA buffer are not supported.
- GET/PUT for GPU unregistered buffers is limited to per_buffer_cache_size_kb config value specified in the selected cuObject client JSON configuration. GET/PUT for host memory is not supported for unregistered buffers
- cuObject does not use the cuFile parallel-I/O thread pool. Setting execution.parallel_io to true in the cuObject configuration does not enable this path.
- The memory key can be reused after a deregister followed by a re-registration. For server error handling scenarios, either the server should guarantee that all outstanding IOs are drained or the client should call cuFileDriverClose() to reject any stale RDMA IO requests from corrupting newer registrations.
- For unregistered CUDA managed memory, current behavior returns -1 from cuMemObjGetMaxRequestCallbackSize()
- RDMA multipathing requires at least two active RDMA devices during driver initialization to support failover/failback.

---
上一篇：[[GDS120-CCRN-Ch01-KeyFeaturesAndChanges]]｜索引：[[GPUDirect_Storage/v1.20/cuObjectClient-ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-CCRN-Ch03-GettingStarted]]
