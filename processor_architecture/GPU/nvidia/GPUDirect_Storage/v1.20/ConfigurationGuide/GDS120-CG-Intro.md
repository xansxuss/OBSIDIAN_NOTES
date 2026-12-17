---
title: GDS 1.20 Benchmarking and Configuration Guide Intro - Benchmarking and Configuration Guide
source: https://docs.nvidia.com/gpudirect-storage/configuration-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Benchmarking and Configuration Guide」Intro：Benchmarking and Configuration Guide。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/ConfigurationGuide
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# Benchmarking and Configuration Guide

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/configuration-guide/index.html>（GDS v1.20）；章號與官方 PDF `configuration-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile_GDS環境驗證與compat_mode]]

The Benchmarking and Configuration Guide helps you evaluate and test GDS functionality and performance by using sample applications.

NVIDIA® GPUDirect® Storage (GDS) is the newest addition to the GPUDirect family. GDS enables a direct data path for direct memory access (DMA) transfers between GPU memory and storage, which avoids a bounce buffer through the CPU. This direct path increases system bandwidth and decreases the latency and utilization load on the CPU.

The purpose of this guide is to help the user evaluate and test GDS functionality and performance by using sample applications. These applications can be run after you set up and install GDS and before you run the custom applications that have been modified to take advantage of GDS.

Refer to the following guides for more information about GDS:

- Design Guide
- Overview Guide
- cuFile API Reference Guide
- Release Notes
- Best Practices Guide
- Troubleshooting Guide
- O_DIRECT Requirements Guide

To learn more about GDS, refer to the following posts:

- GPUDirect Storage: A Direct Path Between Storage and GPU Memory.
- The Magnum IO series.

---
上一篇：（首篇）｜索引：[[GPUDirect_Storage/v1.20/ConfigurationGuide/_index|索引]]｜下一篇：[[GDS120-CG-Ch01-AboutThisGuide]]
