---
title: GDS 1.20 Installation and Troubleshooting Guide Ch2 - API Errors
source: https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/api-errors.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Installation and Troubleshooting Guide」Ch2：API Errors。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/TroubleshootingGuide
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 2. API Errors

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/api-errors.html>（GDS v1.20）；章號與官方 PDF `troubleshooting-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

This section provides information about the common API errors you might get when using GDS.

## 2.1. CU_FILE_DRIVER_NOT_INITIALIZED

If the cuFileDriverOpen API is not called, errors encountered in the implicit call to driver initialization are reported as cuFile errors encountered when calling cuFileBufRegister or cuFileHandleRegister.

## 2.2. CU_FILE_DEVICE_NOT_SUPPORTED

GDS is supported only on NVIDIA graphics processing units (GPU) Tesla® or Quadro® models that support compute mode, and a compute major capability greater than or equal to 6.

> Note This includes V100 and T4 cards.

## 2.3. CU_FILE_IO_NOT_SUPPORTED

If the file descriptor is from a local file system, or a mount that is not GDS ready, the API returns the CU_FILE_IO_NOT_SUPPORTED error.

Refer to Before You Install GDS for a list of the supported file systems.

Common reasons for this error include:

- The file descriptor belongs to an unsupported file system.
- The specified fd is not a regular UNIX file.
- Any combination of encryption, and compression, compliance settings on the fd are set. For example, FS_COMPR_FL | FS_ENCRYPT_FL | FS_APPEND_FL | FS_IMMUTABLE_FL. Note These settings are allowed when compat_mode is set to true.
- Any combination of unsupported file modes are specified in the open call for the fd. For example, O_APPEND | O_NOCTTY | O_NONBLOCK | O_DIRECTORY | O_NOFOLLOW | O_TMPFILE

## 2.4. CU_FILE_CUDA_MEMORY_TYPE_INVALID

Physical memory for cudaMallocManaged memory is allocated dynamically at the first use. Currently, it does not provide a mechanism to expose physical memory or Base Address Register (BAR) memory to pin for use in GDS. However, GDS indirectly supports cudaMallocManaged memory when the memory is used as an unregistered buffer with cuFileWrite and cuFileRead.

---
上一篇：[[GDS120-TS-Ch01-InstallingGPUDirectStorage]]｜索引：[[GPUDirect_Storage/v1.20/TroubleshootingGuide/_index|索引]]｜下一篇：[[GDS120-TS-Ch03-BasicTroubleshooting]]
