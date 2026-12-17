---
title: GDS 1.20 cuObject Server Release Notes Ch3 - Getting Started
source: https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-server-release-notes/getting-started.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「cuObject Server Release Notes」Ch3：Getting Started。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObjectServer-ReleaseNotes
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 3. Getting Started

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/cuobject-server-release-notes/getting-started.html>（GDS v1.20）；章號與官方 PDF `cuobject-server-release-notes.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

## 3.1. Hardware Requirements

- x86_64 or ARM64 CPU architecture
- Mellanox ConnectX-5 and above InfiniBand HCA or RoCE-capable Ethernet adapter
- Minimum 16GB system RAM recommended

## 3.2. Software Requirements

- Linux operating system (tested on Ubuntu 22.04/24.04, RHEL 8/9/10)
- InfiniBand/RDMA drivers and libraries (libibverbs, librdmacm)
- C++14 or later compatible compiler

## 3.3. Installation

1. Install DOCA and RDMA Libraries Use the DOCA installation guide to install DOCA.
2. Install cuObject server Library Follow the instructions from cuObject Server library downloads
3. Verify Installation # Check library presence $ ldconfig -p | grep cuobj # Verify cuObjServer installation $ rpm -qa | grep cuobjserver # RHEL/CentOS $ dpkg -l | grep cuobjserver # Ubuntu/Debian

---
上一篇：[[GDS120-CSRN-Ch02-KnownLimitations]]｜索引：[[GPUDirect_Storage/v1.20/cuObjectServer-ReleaseNotes/_index|索引]]｜下一篇：[[GDS120-CSRN-Ch04-FixedIssues]]
