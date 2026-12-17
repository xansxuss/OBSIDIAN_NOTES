---
title: GDS 1.20 cuObjServer API Specification Ch11 - API Usage Notes
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/api-usage-notes.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjServer API Specification」Ch11：API Usage Notes。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjServer-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 11. API Usage Notes

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/api-usage-notes.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

- Check isConnected() after constructing cuObjServer.
- Allocate a channel before handleGetObject(), handlePutObject(), or poll(). The default argument channel = 0 does not allocate channel 0.
- Release registered buffers with deRegisterBuffer() after all operations using those buffers have completed.
- Release buffer views from getRDMABufferFromSgList() with putRDMABufferFromSgList().
- For asynchronous operations, wait for poll() completion before reusing or deregistering the buffer.
- Use the CUOBJ_LOG_PATH_INFO, CUOBJ_LOG_PATH_DEBUG, and CUOBJ_LOG_PATH_ERROR flags with setTelemFlags().
- Use cuObjRDMATunable setters to configure tunables before constructing cuObjServer with custom parameters.

---
上一篇：[[GDS120-COS-Ch10-ThreadSafetyAndChannelManagement]]｜索引：[[GPUDirect_Storage/v1.20/cuObjServer-API/_index|索引]]｜下一篇：（最後一篇）
