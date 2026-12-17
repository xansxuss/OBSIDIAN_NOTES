---
title: GDS 1.20 Release Notes Ch5 - Filesystem Classification Matrix
source: https://docs.nvidia.com/gpudirect-storage/release-notes/filesystem-classification-matrix.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Release Notes」Ch5：Filesystem Classification Matrix。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 5. Filesystem Classification Matrix

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/release-notes/filesystem-classification-matrix.html>（GDS v1.20）；章號與官方 PDF `release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

Filesystems that are designed for data center and HPC cluster deployments with GDS support are classified as enterprise/deployment ready. Developer-friendly filesystems that do not provide native GDS support, but can be used with compatibility mode, are more suited for local development and testing.

| Filesystem | Classification |
|---|---|
| EXT4 | Enterprise/Deployment |
| XFS | Enterprise/Deployment |
| DDN EXAScaler | Enterprise/Deployment |
| IBM Spectrum Scale | Enterprise/Deployment |
| WekaFS | Enterprise/Deployment |
| BeeGFS | Enterprise/Deployment |
| NFS | Enterprise/Deployment |
| ScaTeFS | Enterprise/Deployment |
| VirtioFS | Enterprise/Deployment |
| TMPFS | Developer Friendly |
| OverlayFS | Developer Friendly |
| ZFS | Developer Friendly |
| BTRFS | Developer Friendly |

> Note Filesystems such as TMPFS do not support O_DIRECT mode.

---
上一篇：[[GDS120-RN-Ch04-GDSEnabledLibrariesFrameworks]]｜索引：[[GPUDirect_Storage/v1.20/ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-RN-Ch06-IncludedPackages]]
