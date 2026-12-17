---
title: cuDNN 8.9.7 Installation Guide Ch01 - Installing cuDNN on Linux
source: https://archive.docs.nvidia.com/deeplearning/cudnn/archives/cudnn-897/install-guide/index.html
author: NVIDIA Corporation
published: 
created: 2026-11-12
description: cuDNN 8.9.7 Installation Guide 第 1 章：Installing cuDNN on Linux
categorization: processor_architecture/GPU/nvidia/cuDNN/v8.9.7/InstallGuide
tags:
  - cuDNN
  - install
  - nvidia
  - GPU
---

# 第 1 章 Installing cuDNN on Linux

> 官方章節：1. Installing cuDNN on Linux

- 流程：驅動 → CUDA Toolkit → zlib → 下載 → 安裝（tar／deb／rpm／套件管理員）→ 驗證（編譯 `mnistCUDNN` 範例）→ 7.x 升 8.x。
- 相關：[[cuDNN897-SM-Ch01-GPU-CUDA-Driver]]、[[CUDA-RuntimeAPI-01-ConceptsAndBehavior]]。

## 官方內容（節錄）

## 1.1. Prerequisites

### 1.1.1. Installing NVIDIA Graphics Drivers

- Go to: NVIDIA download drivers
- Select the GPU and OS version from the drop-down menus.
- Download and install the NVIDIA graphics driver as indicated on that web page. For more information, select the ADDITIONAL INFORMATION tab for step-by-step instructions for installing a driver.
- Restart your system to ensure that the graphics driver takes effect.

### 1.1.2. Installing the CUDA Toolkit for Linux

### 1.1.3. Installing Zlib

```c
sudo apt-get install zlib1g
```

```c
sudo yum install zlib
```

## 1.2. Downloading cuDNN for Linux

- Go to: NVIDIA cuDNN home page.
- Click Download.
- Complete the short survey and click Submit.
- Accept the Terms and Conditions. A list of available download versions of cuDNN displays.
- Select the cuDNN version that you want to install. A list of available resources displays.

## 1.3. Installing on Linux

- your CUDA directory path is referred to as /usr/local/cuda/
- your cuDNN download path is referred to as <cudnnpath>

### 1.3.1. Tar File Installation

- Navigate to your <cudnnpath> directory containing the cuDNN tar file.
- Unzip the cuDNN package. $ tar -xvf cudnn-linux-$arch-8.x.x.x_cudaX.Y-archive.tar.xz Where $arch is x86_64, sbsa, or ppc64le.
```c
$ tar -xvf cudnn-linux-$arch-8.x.x.x_cudaX.Y-archive.tar.xz
```

- Copy the following files into the CUDA toolkit directory.$ sudo cp cudnn-*-archive/include/cudnn*.h /usr/local/cuda/include $ sudo cp -P cudnn-*-archive/lib/libcudnn* /usr/local/cuda/lib64 $ sudo chmod a+r /usr/local/cuda/include/cudnn*.h /usr/local/cuda/lib64…
```c
$ sudo cp cudnn-*-archive/include/cudnn*.h /usr/local/cuda/include 
$ sudo cp -P cudnn-*-archive/lib/libcudnn* /usr/local/cuda/lib64 
$ sudo chmod a+r /usr/local/cuda/include/cudnn*.h /usr/local/cuda/lib64/libcudnn*
```

### 1.3.2. Debian Local Installation

- Navigate to your downloads directory containing the cuDNN Debian local installer file.
- Enable the local repository.sudo dpkg -i cudnn-local-repo-$distro-8.x.x.x_1.0-1_amd64.deb or sudo dpkg -i cudnn-local-repo-$distro-8.x.x.x_1.0-1_arm64.debWhere $distro is ubuntu1804, ubuntu2004, ubuntu2204, or debian11.
```c
sudo dpkg -i cudnn-local-repo-$distro-8.x.x.x_1.0-1_amd64.deb
```

```c
sudo dpkg -i cudnn-local-repo-$distro-8.x.x.x_1.0-1_arm64.deb
```

- Import the CUDA GPG key.sudo cp /var/cudnn-local-repo-*/cudnn-local-*-keyring.gpg /usr/share/keyrings/
```c
sudo cp /var/cudnn-local-repo-*/cudnn-local-*-keyring.gpg /usr/share/keyrings/
```

- Refresh the repository metadata.sudo apt-get update
```c
sudo apt-get update
```

- Install the runtime library.sudo apt-get install libcudnn8=8.x.x.x-1+cudaX.Y
```c
sudo apt-get install libcudnn8=8.x.x.x-1+cudaX.Y
```

- Install the developer library.sudo apt-get install libcudnn8-dev=8.x.x.x-1+cudaX.Y
```c
sudo apt-get install libcudnn8-dev=8.x.x.x-1+cudaX.Y
```

- Install the code samples.sudo apt-get install libcudnn8-samples=8.x.x.x-1+cudaX.Y
```c
sudo apt-get install libcudnn8-samples=8.x.x.x-1+cudaX.Y
```

### 1.3.3. RPM Local Installation

- Navigate to your downloads directory containing the cuDNN RPM local installer file.
- Enable the local repository.sudo rpm -i cudnn-local-repo-$distro-8.x.x.x-1.0-1.x86_64.rpm or sudo rpm -i cudnn-local-repo-$distro-8.x.x.x-1.0-1.aarch64.rpmWhere $distro is rhel7, rhel8, or rhel9.
```c
sudo rpm -i cudnn-local-repo-$distro-8.x.x.x-1.0-1.x86_64.rpm
```

```c
sudo rpm -i cudnn-local-repo-$distro-8.x.x.x-1.0-1.aarch64.rpm
```

- Refresh the repository metadata.sudo yum clean all
```c
sudo yum clean all
```

- Install the runtime library.sudo yum install libcudnn8-8.x.x.x-1.cudaX.Y
```c
sudo yum install libcudnn8-8.x.x.x-1.cudaX.Y
```

- Install the developer library.sudo yum install libcudnn8-devel-8.x.x.x-1.cudaX.Y
```c
sudo yum install libcudnn8-devel-8.x.x.x-1.cudaX.Y
```

- Install the code samples.sudo yum install libcudnn8-samples-8.x.x.x-1.cudaX.Y
```c
sudo yum install libcudnn8-samples-8.x.x.x-1.cudaX.Y
```

### 1.3.4. Package Manager Installation

If the actual installation packages are available online, then the package manager will automatically download them and install them.

#### 1.3.4.1. Ubuntu/Debian Network Installation

- Enable the network repository. Perform the steps described in the NVIDIA CUDA Installation Guide for Ubuntu or the NVIDIA CUDA Installation Guide for Debian.Note: For the $distro/$arch noted in the above links, refer to the NVIDIA cuDNN Support Matrix for the…
- ubuntu1804/x86_64
- ubuntu2004/x86_64
- ubuntu2204/x86_64
- debian11/x86_64
- ubuntu2004/sbsa
- ubuntu2204/sbsa
- Install the cuDNN library and cuDNN samples:sudo apt-get install libcudnn8=${cudnn_version}-1+${cuda_version} sudo apt-get install libcudnn8-dev=${cudnn_version}-1+${cuda_version} sudo apt-get install libcudnn8-samples=${cudnn_version}-1+${cuda_version} Where:…
```c
sudo apt-get install libcudnn8=${cudnn_version}-1+${cuda_version}
sudo apt-get install libcudnn8-dev=${cudnn_version}-1+${cuda_version}
sudo apt-get install libcudnn8-samples=${cudnn_version}-1+${cuda_version}
```

- ${cudnn_version} is 8.9.7.*
- ${cuda_version} is cuda12.2 or cuda11.8

#### 1.3.4.2. RHEL Network Installation

- Enable the repository:sudo yum-config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/$distro/$arch/cuda-$distro.repo sudo yum clean all Where $distro/$arch should be replaced by one of the following: rhel7/x86_64 rhel8/x86_64 rhel9…
```c
sudo yum-config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/$distro/$arch/cuda-$distro.repo
sudo yum clean all
```

- rhel7/x86_64
- rhel8/x86_64
- rhel9/x86_64
- rhel8/ppc64le
- rhel8/sbsa
- rhel9/sbsa
- Install the cuDNN library and cuDNN samples:sudo yum install libcudnn8-${cudnn_version}-1.${cuda_version} sudo yum install libcudnn8-devel-${cudnn_version}-1.${cuda_version} sudo yum install libcudnn8-samples-${cudnn_version}-1.${cuda_version} Where: ${cudnn_v…
```c
sudo yum install libcudnn8-${cudnn_version}-1.${cuda_version}
sudo yum install libcudnn8-devel-${cudnn_version}-1.${cuda_version}
sudo yum install libcudnn8-samples-${cudnn_version}-1.${cuda_version}
```

- ${cudnn_version} is 8.9.7.*
- ${cuda_version} is cuda12.2 or cuda11.8

## 1.4. Verifying the Install on Linux

- Copy the cuDNN samples to a writable path.$cp -r /usr/src/cudnn_samples_v8/ $HOME
```c
$cp -r /usr/src/cudnn_samples_v8/ $HOME
```

- Go to the writable path.$ cd $HOME/cudnn_samples_v8/mnistCUDNN
```c
$ cd  $HOME/cudnn_samples_v8/mnistCUDNN
```

- Compile the mnistCUDNN sample.$make clean && make
```c
$make clean && make
```

- Run the mnistCUDNN sample.$ ./mnistCUDNNIf cuDNN is properly installed and running on your Linux system, you will see a message similar to the following:Test passed!
```c
$ ./mnistCUDNN
```

```c
Test passed!
```

## 1.5. Upgrading from cuDNN 7.x.x to cuDNN 8.x.x

To upgrade from cuDNN v7 to v8, refer to the Package Manager Installation section and follow the steps for your OS.

To switch between v7 and v8 installations, issue sudo update-alternatives --config libcudnn and choose the appropriate cuDNN version.

## 1.6. Troubleshooting


---
上一章：（首章）｜索引：[[cuDNN/v8.9.7/InstallGuide/_index|索引]]｜下一章：[[cuDNN897-IG-Ch02-InstallOnWindows]]
