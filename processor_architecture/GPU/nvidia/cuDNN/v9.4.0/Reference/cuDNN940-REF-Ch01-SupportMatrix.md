---
title: cuDNN 9.4.0 Reference 01 - Support Matrix
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/reference/support-matrix.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 Reference 第 1 篇：Support Matrix
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/Reference
tags:
  - cuDNN
  - nvidia
  - GPU
  - reference
---

# 1. Support Matrix

> 官方頁面：Reference › Support Matrix（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）



## GPU, CUDA Toolkit, and CUDA Driver Requirements

The following sections highlight the compatibility of NVIDIA cuDNN versions with the various supported NVIDIA CUDA Toolkit, CUDA driver, and NVIDIA hardware versions.

| cuDNN Package 1 | CUDA Toolkit Version | Supports static linking? 2 | NVIDIA Driver Version for Linux | NVIDIA Driver Version for Windows | CUDA Compute Capability | Supported NVIDIA Hardware |
|---|---|---|---|---|---|---|
| cuDNN 9.4.0 for CUDA 12.x | 12.6 12.5 12.4 12.3 12.2 12.1 12.0 | Yes | >=525.60.13 | >=527.41 | 9.0 3 8.9 3 8.6 8.0 7.5 7.0 6.1 6.0 5.0 | NVIDIA Hopper 3 NVIDIA Ada Lovelace architecture 3 NVIDIA Ampere architecture NVIDIA Turing NVIDIA Volta NVIDIA Pascal NVIDIA Maxw… |
| cuDNN 9.4.0 for CUDA 11.x | 11.8 | Yes | >= 450.80.02 | >=452.39 | 9.0 3 8.9 3 8.6 8.0 7.5 7.0 6.1 6.0 5.0 | NVIDIA Hopper 3 NVIDIA Ada Lovelace architecture 3 NVIDIA Ampere architecture NVIDIA Turing NVIDIA Volta NVIDIA Pascal NVIDIA Maxw… |
| cuDNN 9.4.0 for CUDA 11.x | 11.7 11.6 11.5 11.4 4 11.3 4 11.2 4 11.1 4 11.0 4 | No | >= 450.80.02 | >=452.39 | 9.0 8.9 8.6 8.0 7.5 7.0 6.1 6.0 5.0 | NVIDIA Hopper NVIDIA Ada Lovelace architecture NVIDIA Ampere architecture NVIDIA Turing NVIDIA Volta NVIDIA Pascal NVIDIA Maxwell |

Note

For best performance, the recommended configuration for GPUs Volta or later is cuDNN 9.4.0 with CUDA 12.6. For GPUs prior to Volta (that is, Pascal and Maxwell), the recommended configuration is cuDNN 9.4.0 with CUDA 11.8. These are the configurations used for tuning heuristics.

## CPU Architecture and OS Requirements

The following tables highlight the compatibility of cuDNN versions with the various supported OS versions.

### Linux

Refer to the following table to view the list of supported Linux versions for cuDNN.

| Architecture | OS Name | OS Version | Distro Information: Kernel | Distro Information: GCC | Distro Information: Glibc |
|---|---|---|---|---|---|
| x86_64 | RHEL | 9.x | 5.14.0 | 11.4.1 | 2.34 |
| x86_64 | RHEL | 8.x | 4.18.0 | 8.5.0 | 2.28 |
| x86_64 | Rocky | 9.3 | 5.14.0 | 11.4.1 | 2.34 |
| x86_64 | Rocky | 8.6 | 4.18 | 8.5.0 | 2.28 |
| x86_64 | Ubuntu | 24.04 | 6.8.0 | 13.2.0 | 2.39 |
| x86_64 | Ubuntu | 22.04 | 6.2.0 | 11.4.0 | 2.35 |
| x86_64 | Ubuntu | 20.04 | 5.15.0 | 9.4.0 | 2.31 |
| x86_64 | Debian | 12.1 | 6.1.0 | 12.2.0 | 2.36 |
| AArch64 SBSA | RHEL | 9.x | 5.14.0 | 11.4.1 | 2.34 |
| AArch64 SBSA | RHEL | 8.x | 4.18 | 8.5.0 | 2.28 |
| AArch64 SBSA | Ubuntu | 24.04 | 6.8.0 | 13.2.0 | 2.39 |
| AArch64 SBSA | Ubuntu | 22.04 | 5.15.0 | 11.4.0 | 2.35 |
| AArch64 SBSA | Ubuntu | 20.04 | 5.4.0 | 9.4.0 | 2.31 |
| AArch64 for Jetson | Ubuntu | 22.04 | 4.15.0 | 7.3.1 | 2.35 |
| AArch64 for Jetson | Ubuntu | 20.04 | 4.15.0 | 7.3.1 | 2.31 |

Note

- For platforms that ship a compiler version older than GCC 6 by default, linking to static cuDNN using the default compiler is not supported.
- For RHEL 8.9 and Rocky 8.9 Linux, the R525 and later display driver is needed.

### Windows

Windows 10, Windows 11, and Windows Server 2022, 2019, and 2016 are supported. Refer to the following table to view the list of supported Visual Studio versions for cuDNN.

|  | CUDA 12.x - 11.8 | CUDA 11.7 - 11.0 |
|---|---|---|
| Visual Studio | 2022, 2019 | 2017 |

Footnotes

- **`1`**：The cuDNN build for CUDA 12.x is compatible with CUDA 12.x for all x, including future CUDA 12.x releases that ship after this cuDNN release. This applies to both the dynamic and static builds of cuDNN. The cuDNN build for CUDA 11.x is comp…
- **`2`**：This column specifies whether the given cuDNN library can be statically linked against the CUDA toolkit for the given CUDA version. Dynamic linking is supported in all cases.
- **`3(1,2,3,4,5,6,7,8)`**：Requires CUDA Toolkit >= 11.8.
- **`4(1,2,3,4,5)`**：Runtime compilation such as the runtime fusion engines, and RNN require CUDA Toolkit 11.5 or later.
---
上一篇：（首篇）｜索引：[[cuDNN/v9.4.0/Reference/_index|索引]]｜下一篇：[[cuDNN940-REF-Ch02-Troubleshooting]]
