---
title: TensorRT Sample Support Guide
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/sample-support-guide.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT 範例程式指引：快速入門範例、C++/Python 建置執行說明、跨平台交叉編譯（QNX/AArch64/SBSA）。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - samples
  - cmake
  - crosscompile
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT Sample Support Guide

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/sample-support-guide.html>
- 範例僅供示範，**不建議直接用於生產環境**

## 快速入門

| 語言 | 推薦入門範例 |
|------|-------------|
| C++ | `sampleOnnxMNIST`：ONNX → TensorRT 轉換 + 推論 |
| Python | `onnx_resnet50.py`：PyTorch → TRT 推論 |
| Python (互動式) | Jupyter Notebook ONNX 範例 |

## C++ 範例建置

```bash
cd <cloned_tensorrt_dir>
mkdir build && cd build
cmake .. \
    -DTRT_LIB_DIR=$TRT_LIBPATH \
    -DTRT_OUT_DIR=$(pwd)/out \
    -DBUILD_SAMPLES=ON \
    -DBUILD_PARSERS=OFF \
    -DBUILD_PLUGINS=OFF
cmake --build . --parallel 4
# 二進位輸出：<cloned_tensorrt_dir>/build/out/
```

執行（Linux）：`./build/out/<sample_bin>`  
執行（Windows）：`.\build\out\<sample_bin>`

## Python 範例執行

```bash
python3 -m pip install -r requirements.txt
python3 sample.py [-d DATA_DIR]
```

## 跨平台交叉編譯（嵌入式平台）

### 前置準備

```bash
export CUDA_INSTALL_DIR=/usr/local/cuda
export TRT_LIBPATH=/path/to/tensorrt/lib
```

安裝對應的交叉編譯 Debian 套件：
- QNX AArch64：`tensorrt-dev-cross-qnx`
- Linux AArch64：`tensorrt-dev-cross-aarch64`（另需 `g++-aarch64-linux-gnu`）
- Linux SBSA：`tensorrt-dev-cross-sbsa`

> 若使用 tar 包發行版，交叉編譯函式庫已內含，可略過套件安裝。

### QNX AArch64

```bash
export QNX_BASE=/path/to/qnx/toolchain
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH \
         -DCMAKE_TOOLCHAIN_FILE=../cmake/toolchains/cmake_qnx.toolchain \
         -DBUILD_SAMPLES=ON
make -j$(nproc)
```

### Linux AArch64（Jetson 等裝置）

```bash
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH \
         -DCMAKE_TOOLCHAIN_FILE=../cmake/toolchains/cmake_aarch64_cross.toolchain \
         -DBUILD_SAMPLES=ON
make -j$(nproc)
```

### Linux SBSA（伺服器 ARM 架構）

```bash
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH \
         -DCMAKE_TOOLCHAIN_FILE=../cmake/toolchains/cmake_sbsa_cross.toolchain \
         -DBUILD_SAMPLES=ON
make -j$(nproc)
```

## 相關參考

- [[TRT1050-IL-Ch01-CAPIDocs]] — C++ API 完整說明
- [[TRT1050-IL-Ch02-PythonAPIDocs]] — Python API 完整說明
