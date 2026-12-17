---
title: cuDNN 8.9.7 Installation Guide Ch04 - Cross-Compiling cuDNN Samples
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/install-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Installation Guide 第 4 章：Cross-Compiling cuDNN Samples
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/InstallGuide
tags:
  - cuDNN
  - install
  - nvidia
  - GPU
---

# 第 4 章 Cross-Compiling cuDNN Samples

> 官方章節：4. Cross-Compiling cuDNN Samples

- 針對 Linux AArch64 SBSA 交叉編譯 cuDNN 範例：安裝對應的 CUDA Toolkit、cuDNN，並設定交叉編譯。

## 官方內容（節錄）

## 4.1. Linux AArch64 SBSA

### 4.1.1. Installing the CUDA Toolkit for Linux AArch64 SBSA

- Download the Ubuntu package: cuda*ubuntu*_amd64.deb
- Download the cross compile package: cuda*-cross-sbsa*_all.deb
- Execute the following commands:sudo dpkg -i cuda*ubuntu*_amd64.deb sudo dpkg -i cuda-repo-cross-sbsa*_all.deb sudo apt-get update sudo apt-get install cuda-toolkit-x-y -y sudo apt-get install cuda-cross-sbsa* -y

### 4.1.2. Installing cuDNN for Linux AArch64 SBSA

- Download the cuDNN Ubuntu package for your preferred CUDA toolkit version.cudnn-local-repo-*_amd64.deb
```c
cudnn-local-repo-*_amd64.deb
```

- Download the cross compile package.cudnn-local-repo-cross-sbsa-*_all.deb
```c
cudnn-local-repo-cross-sbsa-*_all.deb
```

- Execute the following commands:sudo dpkg -i cudnn-local-repo-*_amd64.deb sudo apt-get update sudo apt-get install libcudnn8 libcudnn8-dev libcudnn-samples -y sudo dpkg -i cudnn-local-repo-cross-sbsa-*_all.deb sudo apt-get update sudo apt-get install libcudnn8-…
```c
sudo dpkg -i cudnn-local-repo-*_amd64.deb

sudo apt-get update

sudo apt-get install libcudnn8 libcudnn8-dev libcudnn-samples -y

sudo dpkg -i cudnn-local-repo-cross-sbsa-*_all.deb

sudo apt-get update

sudo apt-get install libcudnn8-cross-sbsa -y
```

- Install AArch64 host compiler. sudo apt install g++-aarch64-linux-gnu
```c
sudo apt install g++-aarch64-linux-gnu
```

### 4.1.3. Cross-Compiling cuDNN Samples for Linux AArch64 SBSA

- Copy the cudnn_samples_v8 directory to your home directory:$ cp -r /usr/src/cudnn_samples_v8 $HOME
```c
$ cp -r /usr/src/cudnn_samples_v8 $HOME
```

- For each sample, execute the following commands:$ cd $HOME/cudnn_samples_v8/(each sample) $ sudo make TARGET_ARCH=aarch64 SBSA=1
```c
$ cd $HOME/cudnn_samples_v8/(each sample)
$ sudo make TARGET_ARCH=aarch64 SBSA=1
```


---
上一章：[[cuDNN897-IG-Ch03-BuildCudnnProgram]]｜索引：[[cuDNN/v8.9.7/InstallGuide/_index|索引]]｜下一章：[[cuDNN897-IG-Ch05-Appendix]]
