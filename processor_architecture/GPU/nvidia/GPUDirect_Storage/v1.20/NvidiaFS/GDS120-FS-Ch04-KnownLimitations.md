---
title: GDS 1.20 nvidia-fs Kernel Driver Ch4 - Known Limitations
source: https://docs.nvidia.com/gpudirect-storage/nvidia_fs/known-limitations.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「nvidia-fs Kernel Driver」Ch4：Known Limitations。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/NvidiaFS
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 4. Known Limitations

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/nvidia_fs/known-limitations.html>（GDS v1.20）；章號與官方 PDF `nvidia_fs.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

The following limitations are specific to the nvidia-fs driver:

- Version 2.17.5 and later requires the NVIDIA UNIX Open Kernel Module on x86_64.
- Kernel compatibility depends on the nvidia-fs version.
- nvidia-fs must be rebuilt or reinstalled after an NVIDIA driver upgrade that changes exported P2P symbols.
- For NVMe deployments that use nvidia-fs, DOCA 3.3.x is not supported. Use DOCA 3.2.x or earlier.
- The module requires a storage or filesystem driver that implements the corresponding nvidia-fs callback integration.

---
上一篇：[[GDS120-FS-Ch03-VersionHistory]]｜索引：[[GPUDirect_Storage/v1.20/NvidiaFS/_index|索引]]｜下一篇：[[GDS120-FS-Ch05-GettingStarted]]
