---
title: GDS 1.20 cuObject Server Release Notes Ch1 - Key Features and Changes
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-server-release-notes/key-features-and-changes.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObject Server Release Notes」Ch1：Key Features and Changes。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjectServer-ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 1. Key Features and Changes

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-server-release-notes/key-features-and-changes.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

Following features have been added in v2.1.0:

- Improved large-transfer, scatter/gather, buffer-range, and completion handling.
- Improved thread safety and connection teardown.
- Synchronous requests return -EBUSY when asynchronous I/O remains outstanding on the same channel.
- Added runtime library version queries and NVTX profiling.

v2.0.0:

- Added a new event-driven completion mode for the cuObject server, allowing applications to wait on completions via a standard file descriptor using poll/epoll/iouring
- Multi-VIP failover and rotation to keep RDMA data paths available during VIP swap

Following features have been added in v1.2.0:

- IPv6 support
- Support max_rd_atomic parameter in the RDMA configuration

Following features have been added in v1.0.0:

- Multi-threaded, channel-based concurrency
- Scatter-gather I/O support (up to 10 entries)
- Asynchronous operation and polling

---
上一篇：[[GDS120-CSRN-Intro]]｜索引：[[GPUDirect_Storage/v1.20/cuObjectServer-ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-CSRN-Ch02-KnownLimitations]]
