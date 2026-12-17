---
title: cuDNN 9.4.0 Installation 05 - Cross-Compiling cuDNN Samples
source: https://docs.nvidia.com/deeplearning/cudnn/backend/v9.4.0/installation/cross-compiling.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 9.4.0 Installation 第 5 篇：Cross-Compiling cuDNN Samples
categorization: processor_architecture/GPU/nvidia/cuDNN/v9.4.0/Installation
tags:
  - cuDNN
  - nvidia
  - GPU
  - install
---

# 5. Cross-Compiling cuDNN Samples

> 官方頁面：Installation › Cross-Compiling cuDNN Samples（9.x 官方頁面無章節編號，本筆記編號依官方導覽順序；內容過長時分成多個檔案）


This section describes how to cross-compile cuDNN samples on Ubuntu.

## Linux arm64-SBSA

Follow the steps in this section to cross-compile cuDNN samples on Linux arm64-SBSA. Linux arm64-SBSA incorporates ARM based CPU cores for Server Base System Architecture (SBSA).

### Installing the CUDA Toolkit for Linux arm64-SBSA

Follow the instructions described in the CUDA Installation Guide for Linux to install the CUDA Toolkit for the Cross SBSA variant of the toolkit.

### Installing cuDNN for Linux arm64-SBSA

- Follow the instructions described in Installing cuDNN on Linux to install cuDNN for the Cross SBSA variant of the library.
- Install the arm64-SBSA host compiler. sudo apt-get -y install g++-aarch64-linux-gnu
```bash
sudo apt-get -y install g++-aarch64-linux-gnu
```

### Cross-Compiling cuDNN Samples for Linux arm64-SBSA

- Copy the cudnn_samples_v9 directory to your home directory. cp -r /usr/src/cudnn_samples_v9 $HOME
```bash
cp -r /usr/src/cudnn_samples_v9 $HOME
```

- For each sample, execute the following commands. cd $HOME/cudnn_samples_v9/(each sample) sudo make TARGET_ARCH=aarch64 SBSA=1
```bash
cd $HOME/cudnn_samples_v9/(each sample)
sudo make TARGET_ARCH=aarch64 SBSA=1
```

## Linux aarch64-Jetson

Follow the steps in this section to cross-compile cuDNN samples on Ubuntu. Linux aarch64-Jetson incorporates ARM based CPU cores for the Tegra platform.

### Installing the CUDA Toolkit for Linux aarch64-Jetson

Follow the instructions described in the CUDA Installation Guide for Linux to install the CUDA Toolkit for the Cross Jetson variant of the toolkit.

### Installing cuDNN for Linux aarch64-Jetson

Follow the instructions described in Installing cuDNN on Linux to install cuDNN for the Cross Jetson variant of the library.

### Cross-Compiling cuDNN Samples for Linux aarch64-Jetson

- Copy the cudnn_samples_v9 directory to your home directory. cp -r /usr/src/cudnn_samples_v9 $HOME
```bash
cp -r /usr/src/cudnn_samples_v9 $HOME
```

- For each sample, execute the following commands. cd $HOME/cudnn_samples_v9/(each sample) sudo make TARGET_ARCH=aarch64
```bash
cd $HOME/cudnn_samples_v9/(each sample)
sudo make TARGET_ARCH=aarch64
```

---
上一篇：[[cuDNN940-IG-Ch04-BuildAndRunCudnnCode]]｜索引：[[cuDNN/v9.4.0/Installation/_index|索引]]｜下一篇：（最後一篇）
