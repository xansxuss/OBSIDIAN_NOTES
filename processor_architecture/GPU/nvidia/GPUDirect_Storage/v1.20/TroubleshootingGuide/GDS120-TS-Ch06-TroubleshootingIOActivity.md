---
title: GDS 1.20 Installation and Troubleshooting Guide Ch6 - Troubleshooting IO Activity
source: https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/troubleshooting-io-activity.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Installation and Troubleshooting Guide」Ch6：Troubleshooting IO Activity。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/TroubleshootingGuide
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 6. Troubleshooting IO Activity

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/troubleshooting-io-activity.html>（GDS v1.20）；章號與官方 PDF `troubleshooting-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

This section covers issues that are related to IO activity and the interactions with the rest of Linux.

## 6.1. Managing Coherency of Data in the Page Cache and on Disk

When using GDS, files are often opened with the O_DIRECT mode. When IO is complete, in the context of DIRECT IO, it bypasses the page cache.

Starting with CUDA toolkit 12.2 (GDS version 1.7.x) files can also be opened with non-O_DIRECT mode. Even in such a case, whenever the library software deems fit, it will follow the GDS enabled O_DIRECT path. This conserves coherency by default.

- On EXAScaler file system:
  - For reads, IO bypasses the page cache and fetches the data directly from backend storage.
  - When writes are issued, the nvidia-fs drivers will try to flush the data in the page cache for the range of offset-length before issuing writes to the VFS subsystem.
  - The stats that track this information are:
    - pg_cache
    - pg_cache_fail
    - pg_cache_eio
- On WekaIO file system:
  - For reads, IO bypasses the page cache and fetches the data directly from backend storage.

---
上一篇：[[GDS120-TS-Ch05-TroubleshootingPerformance]]｜索引：[[GPUDirect_Storage/v1.20/TroubleshootingGuide/_index|索引]]｜下一篇：[[GDS120-TS-Ch07-EXAScalerFileSystemLNetTroubleshooting]]
