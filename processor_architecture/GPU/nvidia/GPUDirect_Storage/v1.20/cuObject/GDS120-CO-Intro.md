---
title: GDS 1.20 NVIDIA cuObject Overview Intro - NVIDIA cuObject： Accelerated CUDA libraries for Object Storage
source: https://docs.nvidia.com/gpudirect-storage/cuobject/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「NVIDIA cuObject Overview」Intro：NVIDIA cuObject： Accelerated CUDA libraries for Object Storage。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/cuObject
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# NVIDIA cuObject: Accelerated CUDA libraries for Object Storage

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/cuobject/index.html>（GDS v1.20）；章號與官方 PDF `cuobject.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

cuObject (GPUDirect Storage for Objects) is a high performance suite of libraries designed to enable direct data transfers between GPU memory or system memory and S3 compatible object storage using RDMA. By relying on RDMA operations rather than TCP based transfers, cuObject avoids CPU kernel TCP processing and can bypass the CPU for data payload transfers. cuObject eliminates the traditional bottleneck of staging data in local scratch file systems, enabling high throughput data ingestion for AI training and inference at scale.

This technical guide provides an overview of cuObject libraries to storage solution architects, developers, and partners developing on premises object storage stacks.

---
上一篇：（首篇）｜索引：[[GPUDirect_Storage/v1.20/cuObject/_index|索引]]｜下一篇：[[GDS120-CO-Ch01-ProductArchitectureAndDesignPhilosophy]]
