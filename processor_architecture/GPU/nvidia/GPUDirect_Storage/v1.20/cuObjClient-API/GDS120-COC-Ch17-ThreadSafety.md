---
title: GDS 1.20 cuObjClient API Specification Ch17 - Thread Safety
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/thread-safety.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch17：Thread Safety。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 17. Thread Safety

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/thread-safety.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 17.1. Client Thread Safety

Callbacks can be called from a thread other than the caller thread. Users must lock shared resources that can be used concurrently across multiple callers.

---
上一篇：[[GDS120-COC-Ch16-RDMAMultipathing]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：[[GDS120-COC-Ch18-APIUsageNotes]]
