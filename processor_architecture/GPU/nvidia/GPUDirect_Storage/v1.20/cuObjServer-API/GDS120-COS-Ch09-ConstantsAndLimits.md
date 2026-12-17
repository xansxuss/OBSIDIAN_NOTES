---
title: GDS 1.20 cuObjServer API Specification Ch9 - Constants and Limits
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/constants-and-limits.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjServer API Specification」Ch9：Constants and Limits。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjServer-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 9. Constants and Limits

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/constants-and-limits.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 9.1. Operation Limits

- Maximum operation size: 1 GiB per handleGetObject() or handlePutObject() call.
- remote_buf_start and size must identify a range within the client descriptor range.
- size + local_offset must not exceed the registered local buffer size.
- Registered scatter-gather buffers have a maximum of 10 entries.
- handleGetObject() and handlePutObject() fail with -EIO if the registered buffer entry count exceeds params.getMaxSge().

## 9.2. Poll Limits

- poll() caps max_events to 16.
- poll() returns 0 when no completions are available.

## 9.3. Channel Limits

- Default number of channels/DCIs: 128.
- Valid allocated channel IDs are in the range 0 to num_dcis - 1.
- INVALID_CHANNEL_ID is UINT16_MAX.

## 9.4. Memory Requirements

- Server memory registration is for host memory.
- allocHostBuffer() returns memory aligned to the system page size.
- Application-owned host memory must remain valid until deRegisterBuffer() is called.

---
上一篇：[[GDS120-COS-Ch08-UsagePatterns]]｜索引：[[GPUDirect_Storage/v1.20/cuObjServer-API/_index|索引]]｜下一篇：[[GDS120-COS-Ch10-ThreadSafetyAndChannelManagement]]
