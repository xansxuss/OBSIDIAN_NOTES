---
title: GDS 1.20 nvidia-fs Kernel Driver Ch2 - Key Features
source: https://docs.nvidia.com/gpudirect-storage/nvidia_fs/key-features.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「nvidia-fs Kernel Driver」Ch2：Key Features。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/NvidiaFS
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 2. Key Features

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/nvidia_fs/key-features.html>（GDS v1.20）；章號與官方 PDF `nvidia_fs.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

The driver supports the following storage solutions:

- NVMe and NVMe over Fabrics (NVMe-oF) block storage
- EXT4 in ordered mode on NVMe and NVMe-oF
- XFS on NVMe and NVMe-oF
- NFS over RDMA with MOFED 5.1 and later
- RDMA-capable distributed file systems, including DDN EXAScaler, WekaFS, VAST, IBM Spectrum Scale, and BeeGFS

---
上一篇：[[GDS120-FS-Ch01-ReleaseInformation]]｜索引：[[GPUDirect_Storage/v1.20/NvidiaFS/_index|索引]]｜下一篇：[[GDS120-FS-Ch03-VersionHistory]]
