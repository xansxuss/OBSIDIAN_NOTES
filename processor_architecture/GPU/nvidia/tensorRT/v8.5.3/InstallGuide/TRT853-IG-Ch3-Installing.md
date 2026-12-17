---
title: TRT 8.5.3 安裝指南 Ch3 — 安裝 TensorRT
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/install-guide/index.html#installing
author: NVIDIA
published: 2024-01-01
created: 2026-11-20
description: TensorRT 8.5.3 完整安裝方式：PyPI、Debian、RPM、Tar、Zip 五種方法的逐步指令
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/InstallGuide
tags:
  - TensorRT
  - TRT8.5.3
  - 安裝指南
  - Debian
  - RPM
  - Tar
  - PyPI
  - Windows
---

# TRT 8.5.3 安裝指南 Ch3 — 安裝 TensorRT

> 導覽：[[TRT853-IG-Ch2-GettingStarted|← Ch2 前置需求]] | [[TRT853-IG-Ch4-Upgrading|Ch4 升級 →]]

## 3. 安裝 TensorRT

### 安裝方式比較

| 安裝方式 | 適用平台 | 自動安裝相依 | 多版本並存 | 需 root |
|---------|---------|------------|----------|---------|
| Debian 套件 | Ubuntu/Debian | ✓ | ✗ | ✓ |
| RPM 套件 | RHEL/CentOS | ✓ | ✗ | ✓ |
| Tar 檔 | Linux | ✗（手動）| ✓ | ✗ |
| Zip 檔 | Windows（唯一支援）| ✗（手動）| ✓ | ✗ |
| PyPI wheel | Linux x86_64 | ✓（自動抓 CUDA） | ✓ | ✗ |

### TensorRT 版本組成

| 元件 | 前版 | 目前版 |
|------|------|------|
| TensorRT product | 8.5.2 | 8.5.3 |
| nvinfer libraries | 8.5.2 | 8.5.3 |
| UFF（套件）| 8.5.2 | 8.5.3 |
| uff whl | 0.6.9 | 0.6.9 |
| graphsurgeon（套件）| 8.5.2 | 8.5.3 |
| graphsurgeon whl | 0.4.6 | 0.4.6 |
| onnx-graphsurgeon（套件）| 8.5.2 | 8.5.3 |
| onnx_graphsurgeon whl | 0.3.12 | 0.3.12 |
| libnvinfer Python 套件 | 8.5.2 | 8.5.3 |
| tensorrt whl | 8.5.2 | 8.5.3 |

---

## 3.1 PyPI 安裝（推薦新手）

> 僅支援 Linux x86_64、Python 3.8～3.12、RHEL 8+ / Ubuntu 20.04+

```bash
# 更新 pip 與 wheel
python3 -m pip install --upgrade pip
python3 -m pip install wheel

# 安裝 TensorRT（自動拉取 CUDA 相依）
python3 -m pip install --upgrade tensorrt

# 可選：安裝精簡版執行時期
python3 -m pip install --upgrade tensorrt_lean
python3 -m pip install --upgrade tensorrt_dispatch
```

**驗證安裝：**

```bash
python3
>>> import tensorrt
>>> print(tensorrt.__version__)
>>> assert tensorrt.Builder(tensorrt.Logger())
```

**PyPI 套件模組說明：**

| 模組 | 說明 |
|------|------|
| `tensorrt_libs` | TensorRT C++ 函式庫 |
| `tensorrt_bindings` | 對應 Python 版本的 bindings |
| `tensorrt` | 前端套件（自動拉取上兩者）|
| `tensorrt_lean` | 精簡執行時期（只跑預建 engine）|
| `tensorrt_dispatch` | dispatch 執行時期 |

> CUDA 版本：預設拉取 CUDA 12.x。若需 CUDA 11.x，在模組名稱後加 `-cu11`（例如 `tensorrt-cu11`）。

---

## 3.2 下載安裝（Debian / RPM / Tar / Zip）

下載位置：<https://developer.nvidia.com/tensorrt>

### 3.2.1 Debian 安裝（Ubuntu）

前置相依：CUDA（見 [[TRT853-IG-Ch2-GettingStarted|Ch2]]）、cuDNN 8.9.7（非精簡版才需要）

```bash
os="ubuntuxx04"
tag="10.x.x-cuda-x.x"
sudo dpkg -i nv-tensorrt-local-repo-${os}-${tag}_1.0-1_amd64.deb
sudo cp /var/nv-tensorrt-local-repo-${os}-${tag}/*-keyring.gpg /usr/share/keyrings/
sudo apt-get update

# 完整 C++ + Python 執行時期
sudo apt-get install tensorrt

# 或只裝 Lean runtime
sudo apt-get install libnvinfer-lean10 libnvinfer-vc-plugin10

# Python 套件（包含 dev）
python3 -m pip install numpy
sudo apt-get install python3-libnvinfer-dev

# ONNX GraphSurgeon
python3 -m pip install numpy onnx
sudo apt-get install onnx-graphsurgeon
```

**驗證：**

```bash
dpkg-query -W tensorrt
# 預期輸出：tensorrt  10.0.1.x-1+cuda12.4
```

#### 3.2.1.1 使用 CUDA Network Repo（進階用戶）

```bash
# 只跑 C++ 應用
sudo apt-get install tensorrt-libs

# 也要編譯 C++ 應用
sudo apt-get install tensorrt-dev

# Python 應用
python3 -m pip install numpy
sudo apt-get install python3-libnvinfer
```

> 若 Network Repo 與 Local Repo 同時啟用造成衝突，建立 `/etc/apt/preferences.d/local-repo`：
> ```
> Package: *
> Pin: origin ""
> Pin-Priority: 1001
> ```

---

### 3.2.2 RPM 安裝（RHEL / CentOS）

前置相依：CUDA 10.2 / 11.x、cuDNN 8.6.0

```bash
os="rhelx"
tag="8.x.x-cuda-x.x"
sudo rpm -Uvh nv-tensorrt-local-repo-${os}-${tag}-1.0-1.x86_64.rpm
sudo yum clean expire-cache

# 安裝完整版
sudo yum install tensorrt

# Python
python3 -m pip install numpy
sudo yum install python3-libnvinfer-devel

# UFF（TensorFlow 匯出用）
python3 -m pip install protobuf
sudo yum install uff-converter-tf

# ONNX GraphSurgeon
python3 -m pip install numpy onnx
sudo yum install onnx-graphsurgeon
```

**驗證：**

```bash
rpm -qa | grep tensorrt
# 預期：tensorrt-8.5.3.x-1.cuda11.8.x86_64

rpm -qa | grep -e libnvinfer -e libnv.*parsers
```

> Rocky Linux / RHEL 8.x 注意：Python bindings 僅對應 Python 3.8。

---

### 3.2.3 Tar 檔安裝（多版本並存）

```bash
version="8.x.x.x"
arch=$(uname -m)
cuda="cuda-x.x"
cudnn="cudnn8.x"

# 解壓縮
tar -xzvf TensorRT-${version}.Linux.${arch}-gnu.${cuda}.${cudnn}.tar.gz

# 設定 LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:<TensorRT-${version}/lib>

# 安裝 Python 套件
cd TensorRT-${version}/python
python3 -m pip install tensorrt-*-cp3x-none-linux_x86_64.whl

# 安裝 UFF（TensorFlow 用）
cd ../uff
python3 -m pip install uff-0.6.9-py2.py3-none-any.whl

# 安裝 graphsurgeon
cd ../graphsurgeon
python3 -m pip install graphsurgeon-0.4.6-py2.py3-none-any.whl

# 安裝 onnx-graphsurgeon
cd ../onnx_graphsurgeon
python3 -m pip install onnx_graphsurgeon-0.3.12-py2.py3-none-any.whl
```

**目錄結構：**

```
TensorRT-8.x.x.x/
├── bin/        
├── data/       
├── doc/        
├── graphsurgeon/
├── include/    
├── lib/        
├── onnx_graphsurgeon/
├── python/     
├── samples/    
├── targets/    
└── uff/        
```

---

### 3.2.4 Zip 檔安裝（Windows 10）

前置相依：CUDA 10.2 / 11.x、cuDNN 8.6.0

1. 解壓縮 `TensorRT-8.x.x.x.Windows10.x86_64.cuda-x.x.cudnn8.x.zip`
2. 設定 PATH：將 `<installpath>/lib` 加入系統環境變數，或複製 DLL 至 CUDA 安裝目錄
3. 安裝 Python wheel：
   ```bash
   python.exe -m pip install tensorrt-*-cp3x-none-win_amd64.whl
   ```
4. Visual Studio 專案設定：
   - `VC++ Directories > Executable Directories`：加入 `<installpath>/lib`
   - `C/C++ > Additional Directories`：加入 `<installpath>/include`
   - `Linker > Input > Additional Dependencies`：加入 `nvinfer.lib` 等

---

## 3.3 其他安裝方式

| 方式 | 說明 |
|------|------|
| TensorRT Container | NVIDIA NGC 提供，所有相依已打包 |
| NVIDIA JetPack | Jetson 平台一鍵安裝，含 TensorRT |
| NVIDIA DRIVE | 自動駕駛開發平台專用 |
| App Server（生產環境）| 只裝 `libnvinfer8`（C++）或 `python3-libnvinfer`（Python），最小化部署 |
| Cross Compile（AArch64）| 交叉編譯，適用嵌入式 Linux ARM64 |
