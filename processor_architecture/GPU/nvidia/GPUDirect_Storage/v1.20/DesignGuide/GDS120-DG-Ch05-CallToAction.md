---
title: GDS 1.20 Design Guide Ch5 - Call to Action
source: https://docs.nvidia.com/gpudirect-storage/design-guide/call-to-action.html
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: GPUDirect Storage 1.20「Design Guide」Ch5：Call to Action。
categorization: processor_architecture/GPU/nvidia/GPUDirect_Storage/v1.20/DesignGuide
tags:
  - GPUDirect-Storage
  - cuFile
  - nvidia
  - GPU
  - v1-20
---

# 5. Call to Action

> 官方頁面：<https://docs.nvidia.com/gpudirect-storage/design-guide/call-to-action.html>（GDS v1.20）；章號與官方 PDF `design-guide.pdf`（同資料夾）一致。內文保留官方英文與程式碼。

相關筆記：[[cuFile詳細介紹]]

The following list suggests things that can be done today or as part of a GPUDirect Storage implementation.

- Choose to be part of the GPU storage platform of the future.
- Enable your application by fully porting it to the GPU, so that the IO is directly between GPU memory and storage.
- Use interfaces that make explicit transfers: use cuFile APIs directly or via a framework layer that is already enabled to use cuFile APIs.
- Use cuFile APIs for any type of memory allocation, including memory on the CPU, so that a consistent set of interfaces is used for storage throughout your application. Make use of the GPUDirect Storage Best Practices Guide to select and apply the best APIs to use.
- Choose and use distributed file systems or distributed block systems that are enabled with GPUDirect Storage.

---
上一篇：[[GDS120-DG-Ch04-PlatformPerformanceSuitability]]｜索引：[[GPUDirect_Storage/v1.20/DesignGuide/_index|索引]]｜下一篇：[[GDS120-DG-Notices]]
