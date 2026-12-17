---
title: TensorRT 10.5.0 Support Matrix Ch03 - Compute Capability Per Platform
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#compute-capability-platform
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Support Matrix 第 3 章：各平台支援的 compute capability。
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

# 3. Compute Capability Per Platform

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#compute-capability-platform>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Support-Matrix-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[TensorRT_reference]]

## 重點

列出各平台支援的 compute capability（表 4）；原表中部分數值有上標腳註編號（29～34，封存頁面未保留腳註內容，此處省略）。

### 表 4：各平台的 Compute Capability

| 平台 | Compute capability |
|------|--------------------|
| Linux x86-64 | 7.5、8.0、8.6、8.9、9.0 |
| Windows 10 x64 | 7.5、8.0、8.6、8.9、9.0 |
| CentOS 8.5 ppc64le | 7.0、7.5、8.0、8.6、9.0 |
| Ubuntu 24.04 SBSA | 7.5、8.0、8.6、9.0 |
| NVIDIA JetPack AArch64 | 8.7 |

注意：ppc64le 仍列出 7.0（Volta），因該平台的 TensorRT 版本為 8.5.x（見 [[TRT1050-SM-Ch01-FeaturesForPlatformsAndSoftware]]）；JetPack 只有 8.7（Orin）。

---
上一篇：[[TRT1050-SM-Ch02-HardwareAndPrecision]]｜索引：[[tensorRT/v10.5.0/SupportMatrix/_index|索引]]｜下一篇：[[TRT1050-SM-Ch04-SoftwareVersionsPerPlatform]]
