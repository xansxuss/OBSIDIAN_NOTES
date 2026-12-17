---
title: GDS 1.20 cuObjClient API Specification Ch18 - API Usage Notes
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/api-usage-notes.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjClient API Specification」Ch18：API Usage Notes。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjClient-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 18. API Usage Notes

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjClient-api/api-usage-notes.html>（GDS v1.20）；章號與官方 PDF `cuobject-client-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

- Memory passed to cuMemObjGetDescriptor() must remain valid until cuMemObjPutDescriptor() is called.
- Descriptor strings returned by cuMemObjGetRDMAToken() must be released with cuMemObjPutRDMAToken().
- For cuObjGet() and cuObjPut(), the GET or PUT callback receives the RDMA descriptor through the rdma_info parameter. cuMemObjGetRDMAToken() is used when an application needs to acquire a descriptor string explicitly.
- The os stream passed to setupTelemetry() must remain valid until all cuObjClient objects are destroyed. Call shutdownTelemetry() before closing that stream.
- Callback implementations must synchronize access to shared resources that can be used concurrently across multiple callers.

---
上一篇：[[GDS120-COC-Ch17-ThreadSafety]]｜索引：[[GPUDirect_Storage/v1.20/cuObjClient-API/_index|索引]]｜下一篇：（最後一篇）
