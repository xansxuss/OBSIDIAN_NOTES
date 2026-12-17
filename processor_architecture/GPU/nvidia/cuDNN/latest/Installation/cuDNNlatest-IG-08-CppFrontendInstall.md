---
title: cuDNN Latest Installation 08 - Installing the cuDNN C++ Frontend
source: https://docs.nvidia.com/cudnn/installation/frontend/cpp-frontend-install
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Installing the cuDNN C++ Frontend」（Installation）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Installation
tags:
  - cuDNN
  - nvidia
  - GPU
  - Installation
  - latest
---

# 8. Installing the cuDNN C++ Frontend

> 官方頁面：<https://docs.nvidia.com/cudnn/installation/frontend/cpp-frontend-install>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版：[[cuDNN940-IG-Ch02-InstallOnLinux]]、[[cuDNN897-IG-Ch01-InstallOnLinux]]。

The C++ frontend is a header-only library. To include the entire library, include the `cudnn_frontend` header file `include/cudnn_frontend.h` into your compilation unit.

The root `CMakeLists.txt` file can be used as a reference to include the `cudnn_frontend` header file in your project's build system.

---
上一篇：[[cuDNNlatest-IG-07-PythonFrontendInstall]]｜索引：[[cuDNN/latest/Installation/_index|索引]]｜下一篇：[[cuDNNlatest-IG-09-FrontendNextSteps]]
