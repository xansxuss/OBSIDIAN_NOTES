---
title: CUDA NVRTC Ch02 - Getting Started
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#getting-started
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: NVRTC 支援平台、不需 GPU 也能執行，以及 Windows／Linux 下的檔案組成
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - installation
  - nvidia
---

# 第 2 章 Getting Started

> 官方章節：2. Getting Started（2.1 System Requirements、2.2 Installation）
> 索引：[[NVRTC/_index|NVRTC 索引]]

## 2.1 System Requirements
- 支援平台：**Linux x86_64、Linux ppc64le、Linux aarch64、Windows x86_64**。
- NVRTC **不依賴** CUDA Toolkit 的其他函式庫或標頭，且**可在沒有 GPU 的系統上執行**（只編譯、不執行時很實用）。

## 2.2 Installation
NVRTC 隨 CUDA Toolkit 釋出，安裝目錄中的組成：

| 類型 | Linux | Windows |
|------|-------|---------|
| 標頭 | `include/nvrtc.h` | `include\nvrtc.h` |
| 共享庫 | `lib64/libnvrtc.so`（及 `.so.<Major>.<Minor>`、`.so.<Major>.<Minor>.<build>`）| `bin\nvrtc64_<Major><Minor>_0.dll` |
| builtins 共享庫 | `lib64/libnvrtc-builtins.so`（同樣有版本別名）| `bin\nvrtc-builtins64_<Major><Minor>.dll` |
| 靜態庫 | `lib64/libnvrtc_static.a`、`lib64/libnvrtc-builtins_static.a` | `lib\x64\nvrtc_static.lib`、`lib\x64\nvrtc-builtins_static.lib` |
| Import lib | — | `lib\x64\nvrtc.lib` |
| 文件 | `doc/pdf/NVRTC_User_Guide.pdf` | `doc\pdf\NVRTC_User_Guide.pdf` |

> 共享庫實際檔名／soname 的版本規則見 [[CUDA-NVRTC-Ch08-VersioningScheme]]。

快速檢查本機有沒有 NVRTC：

```bash
ls $CUDA_PATH/include/nvrtc.h $CUDA_PATH/lib64/libnvrtc*   # CUDA_PATH 通常是 /usr/local/cuda
```

上一章：[[CUDA-NVRTC-Ch01-Introduction]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch03-UserInterface]]
