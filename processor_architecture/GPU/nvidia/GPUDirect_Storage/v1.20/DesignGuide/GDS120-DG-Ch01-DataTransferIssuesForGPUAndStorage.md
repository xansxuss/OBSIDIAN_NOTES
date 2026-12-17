---
title: GDS 1.20 Design Guide Ch1 - Data Transfer Issues for GPU and Storage
source: https://docs.nvidia.com/gpudirect-storage/design-guide/data-transfer-issues-for-gpu-and-storage.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Design Guide」Ch1：Data Transfer Issues for GPU and Storage。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/DesignGuide
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 1. Data Transfer Issues for GPU and Storage

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/design-guide/data-transfer-issues-for-gpu-and-storage.html>（GDS v1.20）；章號與官方 PDF `design-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile詳細介紹]]

This section provides information about issues you might face during a data transfer for GDS and storage.

The data movement between GPU memory and storage is set up and managed using system software drivers that execute on the CPU. We refer to this as the control path. Data movement may be managed by any of the three agents listed.

- The GPU and its DMA engine. The GPU’s DMA engine is programmed by the CPU. Third-party devices do not generally expose their memory to be directly addressed by another DMA engine. Therefore, the GPU’s DMA engine can only copy to and from CPU memory, implying a bounce buffer in CPU memory.
- The CPU using load and store instructions. CPUs generally cannot copy directly between two other devices. So, it needs to use an intermediate bounce buffer in CPU memory.
- A DMA engine near storage, for example, in an NVMe drive, NIC, or storage controller such as a RAID card. The GPU PCIe Base Address Register (BAR) addresses can be exposed to other DMA engines. GPUDirect RDMA, for example, exposes these to the DMA engine in the NIC, via the NIC’s driver. NIC drivers from Mellanox and others support this. However, when the endpoint is in file system storage, the operating system gets involved. Unfortunately, today’s OSes do not support passing a GPU virtual address down through the file system.

---
上一篇：[[GDS120-DG-Intro]]｜索引：[[GPUDirect_Storage/v1.20/DesignGuide/_index|索引]]｜下一篇：[[GDS120-DG-Ch02-GPUDirectStorageBenefits]]
