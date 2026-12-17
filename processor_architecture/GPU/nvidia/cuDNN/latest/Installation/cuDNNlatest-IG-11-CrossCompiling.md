---
title: cuDNN Latest Installation 11 - Cross-Compiling cuDNN Samples
source: https://docs.nvidia.com/cudnn/installation/cross-compiling
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 最新版官方文件「Cross-Compiling cuDNN Samples」（Installation）。
categorization: processor_architecture/GPU/nvidia/cuDNN/latest/Installation
tags:
  - cuDNN
  - nvidia
  - GPU
  - Installation
  - latest
---

# 11. Cross-Compiling cuDNN Samples

> 官方頁面：<https://docs.nvidia.com/cudnn/installation/cross-compiling>（最新版新站，無章號、無 PDF；編號依官方導覽順序，擷取日 2026-11-12）。內文保留官方英文與程式碼；內容過長時分成多個檔案。

- 對照舊版：[[cuDNN940-IG-Ch02-InstallOnLinux]]、[[cuDNN897-IG-Ch01-InstallOnLinux]]。

This section describes how to cross-compile cuDNN samples on Ubuntu.

## Linux arm64-SBSA

Follow the steps in this section to cross-compile cuDNN samples on Linux arm64-SBSA. Linux arm64-SBSA incorporates ARM based CPU cores for Server Base System Architecture (SBSA).

### Installing the CUDA Toolkit for Linux arm64-SBSA

Follow the instructions described in the [CUDA Installation Guide for Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) to install the CUDA Toolkit for the Cross SBSA variant of the toolkit.

### Installing cuDNN for Linux arm64-SBSA

1. Follow the instructions described in [Installing cuDNN on Linux](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html#api-changes-900) to install cuDNN for the Cross SBSA variant of the library.
2. Install the arm64-SBSA host compiler.

   ```bash
   sudo apt-get -y install g++-aarch64-linux-gnu
   ```

### Cross-Compiling cuDNN Samples for Linux arm64-SBSA

1. Copy the `cudnn_samples_v9` directory to your home directory.

   ```text
   cp -r /usr/src/cudnn_samples_v9 $HOME
   ```

2. For each sample, execute the following commands.

   ```bash
   cd $HOME/cudnn_samples_v9/(each sample)
   sudo make TARGET_ARCH=aarch64 SBSA=1
   ```

## Linux aarch64-Jetson

Follow the steps in this section to cross-compile cuDNN samples on Ubuntu. Linux aarch64-Jetson incorporates ARM based CPU cores for the Tegra platform.

### Installing the CUDA Toolkit for Linux aarch64-Jetson

Follow the instructions described in the [CUDA Installation Guide for Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) to install the CUDA Toolkit for the Cross Jetson variant of the toolkit.

### Installing cuDNN for Linux aarch64-Jetson

Follow the instructions described in [Installing cuDNN on Linux](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html#api-changes-900) to install cuDNN for the Cross Jetson variant of the library.

### Cross-Compiling cuDNN Samples for Linux aarch64-Jetson

1. Copy the `cudnn_samples_v9` directory to your home directory.

   ```text
   cp -r /usr/src/cudnn_samples_v9 $HOME
   ```

2. For each sample, execute the following commands.

   ```bash
   cd $HOME/cudnn_samples_v9/(each sample)
   sudo make TARGET_ARCH=aarch64
   ```

---
上一篇：[[cuDNNlatest-IG-10-BuildRunCudnn]]｜索引：[[cuDNN/latest/Installation/_index|索引]]｜下一篇：（最後一篇）
