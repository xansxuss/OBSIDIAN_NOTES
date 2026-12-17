---
title: cuDNN 9.4.0 Installation 04 - Building and Running a cuDNN Dependent Program
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/installation/build-run-cudnn.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 Installation 第 4 篇：Building and Running a cuDNN Dependent Program
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/Installation
tags:
  - cuDNN
  - nvidia
  - GPU
  - install
---

# 4. Building and Running a cuDNN Dependent Program

> 官方頁面：Installation › Building and Running a cuDNN Dependent Program（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）



## Building a cuDNN Dependent Program

Because cuDNN uses symbols defined in external libraries, you need to ensure that the linker can locate these libraries while building a cuDNN dependent program. One way to achieve this is by explicitly specifying them on the linker command.

Linker Dependencies for the Dynamic cuDNN Libs

- **`Linux`**：Add -lz to the linker command.
- **`Windows`**：No additional linker flags are required for Windows.
Linker Dependencies for the Static cuDNN Libs

- **`Linux`**：Add -lcublasLt_static -lz -lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static -lcudart_static to the linker command.
- **`Windows`**：Not applicable. Static cuDNN libs for Windows are not supported.

## Running a cuDNN Dependent Program

While running a cuDNN dependent program, in addition to the paths to the directory of cuDNN, make sure to add the path to the directory of the following libraries to the environment variable $LD_LIBRARY_PATH on Linux, or to the environment variable %PATH% on Windows.

Linux

- libz.so (required by ld.so at load-time)
- libcublasLt.so (required by dlopen() at runtime when using certain matmul engines, convolution engines, legacy convolution APIs, RNN APIs, and legacy multihead attention APIs)
- libnvrtc.so (required by dlopen() at runtime when using runtime-compiled engines)
Windows

- cublasLt*.dll (required by LoadLibraryA() at runtime when using certain matmul engines, convolution engines, legacy convolution APIs, RNN APIs, and legacy multihead attention APIs)
- nvrtc*.dll (required by LoadLibraryA() at runtime when using runtime-compiled engines)
Note

When linking cuDNN statically, wrap the needed static sub-libraries with the --whole-archive and --no-whole-archive linker flags within the linker command.

## Inter-Library Dependencies

Since cuDNN is split into several libraries, dependencies between them need to be taken into account. For more information, refer to the API Library Overview.

---
上一篇：[[cuDNN940-IG-Ch03-InstallOnWindows]]｜索引：[[cuDNN/v9.4.0/Installation/_index|索引]]｜下一篇：[[cuDNN940-IG-Ch05-CrossCompiling]]
