---
title: TRT 8.5.3 安裝指南 Ch4 — 升級 TensorRT
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/install-guide/index.html#upgrading
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 8.5.3 升級說明：支援從 8.2.x 升級，Debian/RPM/Tar/Zip 各方式的升級步驟與 cuDNN 版本鎖定
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/InstallGuide
tags:
  - TensorRT
  - TRT8.5.3
  - 安裝指南
  - 升級
  - cuDNN
---

# TRT 8.5.3 安裝指南 Ch4 — 升級 TensorRT

> 導覽：[[TRT853-IG-Ch3-Installing|← Ch3 安裝]] | [[TRT853-IG-Ch5-Uninstalling|Ch5 解除安裝 →]]

## 4. 升級 TensorRT

### 升級支援範圍

- 僅支援從**最近兩個 GA 版本**升級
  - TensorRT 8.5.x 支援從 **8.2.x** 或 **8.4.x** 升級
- 若版本過舊，需**逐步升級**或先解除安裝再重新安裝
- EA（Early Access）版需先升至對應 GA 版，再升至最新版

---

## 4.1 Linux / Windows 升級步驟

### 4.1.1 從 TensorRT 8.2.x → 8.5.x

#### Debian 升級

```bash
os="ubuntuxx04"
tag="8.x.x-cuda-x.x"
sudo dpkg -i nv-tensorrt-local-repo-${os}-${tag}_1.0-1_amd64.deb
sudo cp /var/nv-tensorrt-local-repo-${os}-${tag}/*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get install tensorrt

# Python
sudo apt-get install python3-libnvinfer-dev

# UFF / GraphSurgeon
sudo apt-get install uff-converter-tf graphsurgeon-tf onnx-graphsurgeon
```

**升級後確認：**
- 確認目錄 `/usr/src/tensorrt` 存在
- `dpkg -l tensorrt` 顯示版本為 `8.x.x.x`

**鎖定 cuDNN 版本**（防止被 CUDA Network Repo 自動更新）：

```bash
version="8.6.x.x-1+cudax.x"
sudo apt-get install libcudnn8=${version} libcudnn8-dev=${version}
sudo apt-mark hold libcudnn8 libcudnn8-dev
```

#### RPM 升級

```bash
os="rhelx"
tag="8.x.x-cuda-x.x"
sudo rpm -Uvh nv-tensorrt-local-repo-${os}-${tag}-1.0-1.x86_64.rpm
sudo yum clean expire-cache
sudo yum install tensorrt

# Python
sudo yum install python3-libnvinfer-devel

# UFF / GraphSurgeon
sudo yum install uff-converter-tf graphsurgeon-tf onnx-graphsurgeon
```

**鎖定 cuDNN 版本：**

```bash
version="8.6.x.x-1.cudax.x"
sudo yum downgrade libcudnn8-${version} libcudnn8-devel-${version}
sudo yum install yum-plugin-versionlock
sudo yum versionlock libcudnn8 libcudnn8-devel
```

#### Tar 檔升級

- 安裝至**新目錄**（支援多版本並存）
- 若要取代舊版，驗證新版正常後再刪除舊版目錄
- 更新 `LD_LIBRARY_PATH` 至新版 `lib` 目錄
- 若之前是 Debian 安裝，tar 升級**不會自動移除**舊 Debian 套件，建議先移除

#### Zip 檔升級（Windows）

- 解壓縮至新目錄
- 更新 `PATH` 環境變數指向新版 `lib` 目錄，或複製 DLL 至原安裝位置
