---
title: cuDNN Latest Installation 07 - Installing the cuDNN Python Frontend
source: https://docs.nvidia.com/cudnn/installation/frontend/python-frontend-install
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Installing the cuDNN Python Frontend」（Installation）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Installation
tags:
  - cuDNN
  - nvidia
  - GPU
  - Installation
  - latest
---

# 7. Installing the cuDNN Python Frontend

> 官方頁面：<https://docs.nvidia.com/cudnn/installation/frontend/python-frontend-install>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版：[[cuDNN940-IG-Ch02-InstallOnLinux]]、[[cuDNN897-IG-Ch01-InstallOnLinux]]。

You can install the cuDNN Python frontend from `pip` wheel or from source. After installing the cuDNN Python frontend, you can run the `pytest` command to verify the installation.

Installing the Python Frontend from `pip` Wheel

## Installing the Python Frontend from `pip` Wheel

Download the `pip` wheel corresponding to your Python installation.

```bash
pip install nvidia_cudnn_frontend
```

## Installing the Python Frontend from Source

The minimum Python version needed is 3.6. The Python binding compilation requires a development package, which can be installed by running the following command:

```bash
apt-get install python-dev
```

1. If you require a custom installation path for the CUDA Toolkit or cuDNN software, set environment variables as follows:

   | Software     | Environment Variable |
   | ------------ | -------------------- |
   | CUDA Toolkit | `CUDAToolkit_ROOT`   |
   | cuDNN        | `CUDNN_PATH`         |

   If you don’t set these environment variables, the command for downloading the frontend Python API gets the CUDA Toolkit and cuDNN from the default system paths.

2. Download the frontend Python API from the [NVIDIA cudnn-frontend](https://github.com/NVIDIA/cudnn-frontend.git) project on GitHub.

   ```bash
   pip install git+https://github.com/NVIDIA/cudnn-frontend.git
   ```

## Verifying the Python Frontend Installation

To test whether your installation was successful, run the following command:

```text
pytest test/python_fe
```

## Including the Python Frontend Library

To include the Python frontend library, run:

```python
import cudnn
```

---
上一篇：[[cuDNNlatest-IG-06-FrontendDependencies]]｜索引：[[cuDNN/latest/Installation/_index|索引]]｜下一篇：[[cuDNNlatest-IG-08-CppFrontendInstall]]
