---
title: TensorRT 10.5.0 Sample Support Guide Ch02 - Cross Compiling Samples
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#cross-compiling
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Sample Support Guide 第 2 章：為 QNX、Linux AArch64 與 SBSA 交叉編譯 sample。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/SampleSupportGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - sample-support-guide
---

# 2. Cross Compiling Samples

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/sample-support-guide/index.html#cross-compiling>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Sample-Support-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[trtexec_help]]

## 重點

說明在 x86_64 Linux 主機上，為 AArch64 的 QNX 與 Linux 平台交叉編譯 TensorRT sample。

## 2.1 前置條件

1. 安裝目標平台對應的 CUDA 交叉編譯工具組，並設定環境變數 `CUDA_INSTALL_DIR`（預設 `/usr/local/cuda`）。若用 network repo 安裝 TensorRT，建議安裝 `cuda-toolkit-X-Y` 與對應的 `cuda-cross-<arch>` 套件：

```bash
export CUDA_INSTALL_DIR="your cuda install dir"
```

2. 安裝目標平台的 TensorRT 交叉編譯 Debian 套件（若目標平台用 tar 發行檔則可略過，因為 tar 已含交叉編譯函式庫）：

| 目標 | 套件 |
|------|------|
| QNX AArch64 | `tensorrt-dev-cross-qnx` |
| Linux AArch64 | `tensorrt-dev-cross-aarch64` |
| Linux SBSA | `tensorrt-dev-cross-sbsa` |

## 2.2 為 QNX AArch64 建置

下載 QNX 工具鏈並設定環境變數，再用 `TARGET=qnx` 建置：

```bash
export QNX_HOST=/path/to/your/qnx/toolchain/host/linux/x86_64
export QNX_TARGET=/path/to/your/qnx/toolchain/target/qnx7
cd /path/to/TensorRT/samples
make TARGET=qnx
```

## 2.3 為 Linux AArch64（JetPack）建置

安裝 GCC 交叉編譯器 `aarch64-linux-gnu-g++`，再用 `TARGET=aarch64` 建置：

```bash
sudo apt-get install g++-aarch64-linux-gnu
cd /path/to/TensorRT/samples
make TARGET=aarch64
```

## 2.4 為 Linux SBSA 建置

同樣先安裝 `g++-aarch64-linux-gnu`，建置時多帶 SBSA 相關參數：

```bash
cd /path/to/TensorRT/samples
make TARGET=aarch64 ARMSERVER=1 DLSW_TRIPLE=aarch64-linux-gnu CUDA_TRIPLE=sbsa-linux CUDA_INSTALL_DIR=<cuda-cross-dir>
```

---
上一篇：[[TRT1050-SS-Ch01-Introduction]]｜索引：[[tensorRT/v10.5.0/SampleSupportGuide/_index|索引]]｜下一篇：[[TRT1050-SS-Ch03-BuildingSamplesUsingStaticLibraries]]
