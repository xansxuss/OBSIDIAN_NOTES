---
title: cuDNN 8.9.7 Support Matrix Ch01 - GPU, CUDA Toolkit, and CUDA Driver Requirements
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/support-matrix/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Support Matrix 第 1 章：GPU, CUDA Toolkit, and CUDA Driver Requirements
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/SupportMatrix
tags:
  - cuDNN
  - support-matrix
  - nvidia
  - GPU
---

# 第 1 章 GPU, CUDA Toolkit, and CUDA Driver Requirements

> 官方章節：1. GPU, CUDA Toolkit, and CUDA Driver Requirements

- cuDNN 8.9.7 提供 **CUDA 12.x** 與 **CUDA 11.x** 兩種套件，須與對應的 CUDA Toolkit、驅動、GPU 組合使用。

| cuDNN 套件 | 支援的 CUDA Toolkit | 靜態連結（Linux／Windows） | 最低驅動（Linux／Windows） | 計算能力 | 硬體 |
|------|------|------|------|------|------|
| 8.9.7 for CUDA 12.x | 12.2、12.1、12.0 | Linux 支援／Windows 不支援 | ≥ 525.60.13／≥ 527.41 | 9.0、8.9、8.6、8.0、7.5、7.0、6.1、6.0、5.0 | Hopper、Ada Lovelace、Ampere、Turing、Volta、Pascal、Maxwell |
| 8.9.7 for CUDA 11.x | 11.8（11.7–11.0 亦列入） | Linux 支援／Windows 不支援 | ≥ 450.80.02／≥ 452.39 | 同上 | 同上 |

> 原表有 rowspan，且部分數字帶註腳（如 9.0³、8.9⁴），上列為合併後的解讀；註腳細節請對照 PDF。


---
上一章：（首章）｜索引：[[cuDNN/v8.9.7/SupportMatrix/_index|索引]]｜下一章：[[cuDNN897-SM-Ch02-CPU-OS]]
