---
title: GDS 1.20 GDS cuFile API Reference Ch6 - Known Limitations of cuFile Batch APIs
source: https://docs.nvidia.com/gpudirect-storage/api-reference-guide/known-limitations-of-cufile-batch-apis.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「GDS cuFile API Reference」Ch6：Known Limitations of cuFile Batch APIs。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuFileAPIReference
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 6. Known Limitations of cuFile Batch APIs

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/api-reference-guide/known-limitations-of-cufile-batch-apis.html>（GDS v1.20）；章號與官方 PDF `api-reference.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile詳細介紹]]、[[cuFile_GDS環境驗證與compat_mode]]

This section provides information about the known limitations of cuFile Batch APIs in this release of GDS.

- Batch I/Os will be supported mainly by either the local file systems which are hosted on NVMe or NVMeOF devices or by the native file system that supports Linux AIO. Following table provides an overview of the cuFile batch API support with respect to different file systems. The following table provides an overview of cuFile batch API support with respect to distributed file systems:

| File System | GDS Batch Mode | Comments |
|---|---|---|
| Ext4/XFS | Read/Write support |  |
| DDN EXAScaler | Read/Write support |  |
| NFS | Read/Write support |  |
| IBM Spectrum Scale | Not available | Will work in compat mode |
| Weka | Not available | Will work in compat mode |
| BeeGFS | Not available | Will work in compat mode |

---
上一篇：[[GDS120-API-Ch05-StaticTopologyAndHardwareConfiguration]]｜索引：[[GPUDirect_Storage/v1.20/cuFileAPIReference/_index|索引]]｜下一篇：[[GDS120-API-Notices]]
