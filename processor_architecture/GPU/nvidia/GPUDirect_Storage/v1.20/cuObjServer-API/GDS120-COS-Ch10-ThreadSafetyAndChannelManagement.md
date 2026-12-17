---
title: GDS 1.20 cuObjServer API Specification Ch10 - Thread Safety and Channel Management
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/thread-safety-and-channel-management.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObjServer API Specification」Ch10：Thread Safety and Channel Management。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjServer-API
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 10. Thread Safety and Channel Management

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuObjServer-api/thread-safety-and-channel-management.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-api-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 10.1. Channel Rules

- Call allocateChannelId() before passing a channel to handleGetObject(), handlePutObject(), or poll().
- Use one channel from one thread at a time.
- Call poll() on the same channel used for asynchronous submission.
- Do not free a channel until all operations submitted on that channel have completed.

## 10.2. Shared Resources

Applications must synchronize access to shared application resources such as request queues, control-path connections, and memory buffers. cuObjServer channel allocation and free operations are serialized by the library, but I/O submission requires the application to use distinct channels for concurrent callers.

## 10.3. Telemetry Configuration

Configure telemetry before constructing cuObjServer objects. Do not change telemetry stream configuration while server objects using telemetry are active.

---
上一篇：[[GDS120-COS-Ch09-ConstantsAndLimits]]｜索引：[[GPUDirect_Storage/v1.20/cuObjServer-API/_index|索引]]｜下一篇：[[GDS120-COS-Ch11-APIUsageNotes]]
