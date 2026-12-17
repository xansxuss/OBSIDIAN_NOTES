---
title: GDS 1.20 cuObject Client Release Notes Ch4 - Fixed Issues
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-client-release-notes/fixed-issues.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObject Client Release Notes」Ch4：Fixed Issues。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjectClient-ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 4. Fixed Issues

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-client-release-notes/fixed-issues.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

1.4.0

- Improved request validation and connection error reporting.

1.2.0

- Fixed cuMemObjGetMaxRequestCallbackSize() behavior for unregistered CUDA device memory to return the configured GPU bounce-buffer capacity, including larger bounce-buffer configurations.
- Fixed cuMemObjGetMaxRequestCallbackSize() so it does not advertise a callback size larger than CUOBJ_MAX_MEMORY_REG_SIZE.
- Reduced max registration size from 4GiB to 4GiB - 64KiB to stay within descriptor size limits.
- Fixed support for RDMA device/interface names in rdma_dev_addr_list.
- Added configurable log file size in configuration. Please see logging.max_file_size_mb

1.0.0

This is the initial release of cuObject v1.0.0. No prior versions exist.

---
上一篇：[[GDS120-CCRN-Ch03-GettingStarted]]｜索引：[[GPUDirect_Storage/v1.20/cuObjectClient-ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-CCRN-Ch05-OpenIssues]]
