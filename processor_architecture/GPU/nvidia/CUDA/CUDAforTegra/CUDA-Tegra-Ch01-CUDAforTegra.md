---
title: CUDA for Tegra Ch01 - CUDA for Tegra
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-for-tegra-appnote/index.html#cuda-for-tegra
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: 本應用筆記的範圍：Tegra 記憶體架構、從 x86＋dGPU 移植到 Tegra iGPU 的考量與 EGL 互通。
categorization: processor_architecture/GPU/nvidia/CUDA/CUDAforTegra
tags:
  - CUDA
  - Tegra
  - Jetson
  - iGPU
  - nvidia
---

# 第 1 章 CUDA for Tegra

> 官方章節：1. CUDA for Tegra（導言，無子節）
> 相關：[[CUDA-Tegra-Ch02-Overview]]

- 本文件（Application Note）說明 **Tegra 記憶體架構**，以及把程式從「x86 + 獨立顯卡（dGPU）」移植到「Tegra 內建 GPU（iGPU）」時要考慮的事。
- 同時介紹 **EGL 互通（EGL interoperability）**。
- 後續章節的主軸：記憶體管理（Ch03）→ 移植考量（Ch04）→ EGL（Ch05）→ CUDA 升級套件（Ch06）→ cuDLA（Ch07）。

---
上一章：—｜索引：[[CUDAforTegra/_index|CUDA for Tegra 索引]]｜下一章：[[CUDA-Tegra-Ch02-Overview]]
