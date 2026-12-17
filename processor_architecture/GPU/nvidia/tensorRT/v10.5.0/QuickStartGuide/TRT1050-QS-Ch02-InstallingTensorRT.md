---
title: TensorRT 10.5.0 Quick Start Guide Ch02 - Installing TensorRT
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#install
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Quick Start Guide 第 2 章：容器、Debian 與 PyPI 三種常見安裝方式。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/QuickStartGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - quick-start-guide
---

# 2. Installing TensorRT

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/quick-start-guide/index.html#install>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Quick-Start-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 重點

本章只介紹最常見的三種安裝方式：容器、Debian 套件、獨立的 `pip` wheel；其他方式與完整細節請見 [[TRT1050-IG-Ch03-InstallingTensorRT]]。進階使用者、使用含 cuDNN 的 NVIDIA CUDA 容器或要做自動化者，可改用 CUDA network repo。

## 2.1 容器安裝

- NVIDIA 在各大雲端平台發佈並定期更新「針對 GPU 最佳化」的虛擬機映像（VMI），含 OS 與驅動更新，用於部署 NGC 託管的容器、模型與資源。
- NGC 認證公有雲平台使用者：依該平台的步驟，在 NGC 網站找到可用的 TensorRT 容器與 tag，即可在雲端部署。

## 2.2 Debian 安裝

適合新使用者或要完整開發安裝（含 C++ / Python 範例與文件）者；以此方式裝 Python 套件時，需自行用 `pip` 安裝 TensorRT 的 Python 相依。

- 相依：CUDA（12.6 u1 ～ 11.0 u3，完整清單見 [[TRT1050-IG-Ch02-GettingStarted]]）、cuDNN 8.9.7（選用，lean / dispatch 不需要）。
- 步驟：安裝 CUDA → 下載對應 Ubuntu 版本與 CPU 架構的 local repo → 安裝並更新（ARM SBSA / JetPack 把 `amd64` 換成 `arm64`）：

```bash
os="ubuntuxx04"
tag="10.x.x-cuda-x.x"
sudo dpkg -i nv-tensorrt-local-repo-${os}-${tag}_1.0-1_amd64.deb
sudo cp /var/nv-tensorrt-local-repo-${os}-${tag}/*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
```

- 安裝套件：

| 需求 | 指令 |
|------|------|
| 完整 C++ 與 Python runtime | `sudo apt-get install tensorrt` |
| 僅 lean runtime | `sudo apt-get install libnvinfer-lean10 libnvinfer-vc-plugin10`；Python：`python3-libnvinfer-lean` |
| 僅 dispatch runtime | `sudo apt-get install libnvinfer-dispatch10 libnvinfer-vc-plugin10`；Python：`python3-libnvinfer-dispatch` |
| 全部 Python 套件（不含 sample） | `python3 -m pip install numpy` 後 `sudo apt-get install python3-libnvinfer-dev` |
| 需 `onnx-graphsurgeon` 的 sample | `python3 -m pip install numpy onnx onnx-graphsurgeon` |

- 驗證：完整版 `dpkg-query -W tensorrt`（應顯示 `tensorrt 10.5.0.x-1+cuda12.6`）；lean / dispatch 用 `dpkg-query -W "*nvinfer*"`。

## 2.3 Python Package Index 安裝

- 所有必要函式庫都包在 Python 套件內，但編譯 C++ 所需的標頭檔不在其中；wheel 支援 Python 3.8～3.12、Linux 與 Windows、x86_64 與 ARM SBSA。無 root 或不在虛擬環境時，可在 `pip` 指令後加 `--user`。

```bash
python3 -m pip install --upgrade pip
python3 -m pip install wheel
python3 -m pip install --upgrade tensorrt        # 升級時可先 pip cache remove "tensorrt*"
```

- 套件拆為 `tensorrt-libs`、`tensorrt-bindings`、`tensorrt`（前端）；模組名稱後加 `-cu11` / `-cu12` 可選 CUDA 主版本（預設 CUDA 12.x）。只跑已建好的 version-compatible engine 時，可只裝 `tensorrt-lean` / `tensorrt-dispatch`。
- 驗證：

```python
import tensorrt
print(tensorrt.__version__)
assert tensorrt.Builder(tensorrt.Logger())
```

   lean / dispatch 以 `import tensorrt_lean as trt`（或 `tensorrt_dispatch`）再 `trt.Runtime(trt.Logger())` 驗證。出現 CUDA initialization failure（error 100）多半是驅動未安裝或異常；容器內需確認以支援 GPU 的方式啟動。

---
上一篇：[[TRT1050-QS-Ch01-Introduction]]｜索引：[[tensorRT/v10.5.0/QuickStartGuide/_index|索引]]｜下一篇：[[TRT1050-QS-Ch03-TheTensorRTEcosystem]]
