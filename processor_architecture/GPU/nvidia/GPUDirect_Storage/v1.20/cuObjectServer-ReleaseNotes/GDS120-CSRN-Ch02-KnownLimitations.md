---
title: GDS 1.20 cuObject Server Release Notes Ch2 - Known Limitations
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-server-release-notes/known-limitations.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObject Server Release Notes」Ch2：Known Limitations。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjectServer-ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 2. Known Limitations

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-server-release-notes/known-limitations.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 2.1. Memory and Size Constraints

- Maximum Operation Size: 1GiB per handleGetObject() / handlePutObject() call
- Maximum Scatter-Gather Entries: 10 entries per operation
- Maximum SGE per Operation: Configurable via max_sge parameter (default: 10)
- Async Operations: poll() caps max_events to 16
- MaxRdAtomic: setMaxRdAtomic(16) is required for optimal PUT performance using RDMA_READ; 0 means auto-detect.

## 2.2. ABI Compatibility

- The server version has been updated to 2.0.0 and binaries compiled with older versions aren’t expected to work with this version.

---
上一篇：[[GDS120-CSRN-Ch01-KeyFeaturesAndChanges]]｜索引：[[GPUDirect_Storage/v1.20/cuObjectServer-ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-CSRN-Ch03-GettingStarted]]
