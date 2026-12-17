---
title: cuDNN 8.9.7 Support Matrix Ch02 - CPU Architecture and OS Requirements
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/support-matrix/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Support Matrix 第 2 章：CPU Architecture and OS Requirements
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/SupportMatrix
tags:
  - cuDNN
  - support-matrix
  - nvidia
  - GPU
---

# 第 2 章 CPU Architecture and OS Requirements

> 官方章節：2. CPU Architecture and OS Requirements

- 本章列出 CPU 架構與作業系統需求：Linux（x86_64、ppc64le、AArch64 SBSA；RHEL／Rocky／Ubuntu／Debian 及對應 kernel、GCC、glibc 版本）與 Windows（需對應 Visual Studio）。
- 重點限制：預設編譯器版本低於 GCC 6 的平台不支援連結靜態 cuDNN；Ubuntu 18.04 只支援 CUDA 11.x 的 cuDNN。

## 2.1 Linux
| 架構 | OS | 版本 | Kernel | GCC | glibc |
|------|----|------|--------|-----|-------|
| x86_64 | RHEL | 9.x | 5.14.0 | 8.5.0 | 2.34 |
| x86_64 | RHEL | 8.x | 4.18.0 | 8.5.0 | 2.28 |
| x86_64 | RHEL | 7.x | 3.10.0 | 4.8.5 | 2.19 |
| x86_64 | Rocky | 8.6 | 4.18 | 8.5.0 | 2.28 |
| x86_64 | Ubuntu | 22.04 | 5.15.0 | 11.2.0 | 2.35 |
| x86_64 | Ubuntu | 20.04 | 5.15.0 | 9.4.0 | 2.31 |
| x86_64 | Ubuntu | 18.04 | 4.15.0 | 8.2.0 | 2.27 |
| x86_64 | Debian | 11.4 | 5.10 | 10.2.1 | 2.31 |
| ppc64le | RHEL | 8.x | 4.18 | 8.5.0 | 2.28 |
| AArch64 (SBSA) | RHEL | 8.x | 4.18 | 8.5.0 | 2.28 |
| AArch64 (SBSA) | RHEL | 9.x | 5.14.0 | 8.5.0 | 2.23 |
| AArch64 (SBSA) | Ubuntu | 22.04 | 5.15.0 | 11.2.0 | 2.35 |
| AArch64 (SBSA) | Ubuntu | 20.04 | 5.13.0 | 9.3.0 | 2.31 |

> AArch64 的 RHEL 9.x 列，glibc 欄位依官方表照錄為 2.23（與 x86_64 的 RHEL 9.x 為 2.34 不一致，疑為官方筆誤，請以 PDF 為準）。

## 2.2 Windows
| 項目 | CUDA 12.x–11.8 | CUDA 11.7–11.0 |
|------|------|------|
| Visual Studio | 2019 | 2017 |


---
上一章：[[cuDNN897-SM-Ch01-GPU-CUDA-Driver]]｜索引：[[cuDNN/v8.9.7/SupportMatrix/_index|索引]]｜下一章：[[cuDNN897-SM-Ch03-Notices]]
