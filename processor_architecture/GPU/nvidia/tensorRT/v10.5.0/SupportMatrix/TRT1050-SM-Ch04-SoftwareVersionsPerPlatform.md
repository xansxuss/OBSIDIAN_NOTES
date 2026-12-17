---
title: TensorRT 10.5.0 Support Matrix Ch04 - Software Versions Per Platform
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#software-version-platform
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Support Matrix 第 4 章：各平台支援的編譯器與 Python 版本。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/SupportMatrix
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - support-matrix
---

# 4. Software Versions Per Platform

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#software-version-platform>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Support-Matrix-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[TensorRT_reference]]

## 重點

列出各平台所支援的編譯器與 Python 版本（表 5）。

### 表 5：各平台支援的軟體版本

| 平台 | 編譯器版本 | Python 版本 |
|------|------------|-------------|
| Ubuntu 20.04 x86-64 | gcc 8.3.1 | 3.8 |
| Ubuntu 22.04 x86-64 | gcc 8.3.1 | 3.10 |
| Ubuntu 24.04 x86-64 | gcc 8.3.1 | 3.12 |
| Rocky Linux 8.9 x86-64 | gcc 8.3.1 | 3.8 |
| Rocky Linux 9.3 x86-64 | gcc 8.3.1 | （官方表中空白） |
| SLES 15 x86-64 | gcc 8.3.1 | N/A |
| Windows 10 / 11 x64、Windows Server 2019 / 2022 x64 | MSVC 2019 v16.9.2 | N/A |
| CentOS 8.5 ppc64le | Clang 14.0.6 | 3.8 |
| Ubuntu 24.04 SBSA | gcc 8.4 | 3.12 |
| NVIDIA JetPack AArch64 | gcc 11.4 | 3.10 |

注意：表中的 Python 版本是 **Debian / RPM 套件**支援的版本；若使用 tar 或 zip 套件中的 Python wheel，則支援 Python 3.8、3.9、3.10、3.11、3.12（安裝見 [[TRT1050-IG-Ch03-InstallingTensorRT]]）。

---
上一篇：[[TRT1050-SM-Ch03-ComputeCapabilityPerPlatform]]｜索引：[[tensorRT/v10.5.0/SupportMatrix/_index|索引]]｜下一篇：[[TRT1050-SM-Ch05-ONNXOperatorSupport]]
