---
title: GDS 1.20 cuObject Server Release Notes Ch4 - Fixed Issues
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-server-release-notes/fixed-issues.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObject Server Release Notes」Ch4：Fixed Issues。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjectServer-ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 4. Fixed Issues

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-server-release-notes/fixed-issues.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

1.2.0

- Fixed app_wr_id_dci allocation to use configured cq_depth instead of a fixed send queue depth.
- Added max_rd_atomic handling so RDMA READ depth is configurable/autodetected instead of fixed at 1.
- Improved RDMA error reporting with actual errno strings in many failure paths.

1.0.0

This is the initial release of cuObject v1.0.0. No prior versions exist.

---
上一篇：[[GDS120-CSRN-Ch03-GettingStarted]]｜索引：[[GPUDirect_Storage/v1.20/cuObjectServer-ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-CSRN-Ch05-OpenIssues]]
