---
title: cuDNN 8.9.7 Installation Guide Ch03 - Building a cuDNN Dependent Program
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/install-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Installation Guide 第 3 章：Building a cuDNN Dependent Program
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/InstallGuide
tags:
  - cuDNN
  - install
  - nvidia
  - GPU
---

# 第 3 章 Building a cuDNN Dependent Program

> 官方章節：3. Building a cuDNN Dependent Program

- 動態／靜態連結所需的額外相依函式庫，以及 cuDNN 子函式庫之間的相依關係（見 [[cuDNN897-API-Ch01-Introduction]]）。

## 官方內容（節錄）

## 3.1. Including cuDNN’s Dependencies

### For linker dependencies for the dynamic cuDNN libs

Linux: Add -lcublas -lcublasLt -lz to the linker command.

Windows: Add cublas.lib cublasLt.lib zlibwapi.lib to the linker command.

### Linker dependencies for the static cuDNN libs

Linux: Add -lcublas_static -lcublasLt_static -lz -lculibos -lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static -lcudart_static to the linker command.

Windows: Not applicable. Static cuDNN libs for Windows are not supported.

## 3.2. cuDNN’s Inter-Library Dependencies

```c
-static -Wl,--whole-archive ${CUDNN_PATH}/libcudnn_cnn_infer_static.a ${CUDNN_PATH}/libcudnn_ops_infer_static.a -Wl,--no-whole-archive
```

The chain of dependencies can be found in the NVIDIA cuDNN API Reference.


---
上一章：[[cuDNN897-IG-Ch02-InstallOnWindows]]｜索引：[[cuDNN/v8.9.7/InstallGuide/_index|索引]]｜下一章：[[cuDNN897-IG-Ch04-CrossCompileSamples]]
