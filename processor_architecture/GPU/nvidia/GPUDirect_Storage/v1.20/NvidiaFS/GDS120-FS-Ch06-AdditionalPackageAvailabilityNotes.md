---
title: GDS 1.20 nvidia-fs Kernel Driver Ch6 - Additional Package Availability Notes
source: https://docs.nvidia.com/gpudirect-storage/nvidia_fs/additional-package-availability-notes.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「nvidia-fs Kernel Driver」Ch6：Additional Package Availability Notes。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/NvidiaFS
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 6. Additional Package Availability Notes

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/nvidia_fs/additional-package-availability-notes.html>（GDS v1.20）；章號與官方 PDF `nvidia_fs.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

- Starting with CUDA 13.4, nvidia-fs is released separately and is no longer included in the CUDA runfile or CUDA local repository.
- In the CUDA network repository, nvidia-fs remains available as a dependency of the nvidia-gds meta-package. For installs that also use packages.nvidia.com, users can enable multiple repositories; apt, dnf, and zypper resolve dependencies across the union of enabled repos. Until nvidia-fs is backfilled there, keep the CUDA repo enabled alongside packages.nvidia.com when installing nvidia-gds.
- For local repository, the nvidia-fs local repository package is provided separately from the CUDA local repository package. Both repositories must be available for the nvidia-gds meta-package dependencies to be resolved.

---
上一篇：[[GDS120-FS-Ch05-GettingStarted]]｜索引：[[GPUDirect_Storage/v1.20/NvidiaFS/_index|索引]]｜下一篇：（最後一篇）
