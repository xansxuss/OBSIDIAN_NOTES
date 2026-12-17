---
title: TensorRT 8.5.3 Sample Support Guide Ch2 - Cross Compiling Samples
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/sample-support-guide/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 Sample Support Guide 第二章：交叉編譯範例（針對 Jetson/ARM 目標平台）。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - 交叉編譯
  - Jetson
  - ARM
  - Sample-Guide
  - v8.5.3
---

# Ch2 Cross Compiling Samples

## 2.1 交叉編譯使用場景

- 開發主機（x86）編譯針對 Jetson（aarch64）的 TRT 範例
- 需安裝 aarch64 交叉編譯器與 Jetson TRT 函式庫

## 2.2 前置需求

```bash
# 安裝 aarch64 交叉編譯器
sudo apt-get install gcc-aarch64-linux-gnu g++-aarch64-linux-gnu

# 取得 Jetson TRT 函式庫（來自 JetPack 或 NGC）
# 通常從 Jetson 裝置複製 /usr/lib/aarch64-linux-gnu/ 相關 .so
```

## 2.3 CMake 交叉編譯

```bash
cmake .. \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64.cmake \
  -DTRT_LIB_DIR=/path/to/jetson/libs \
  -DTRT_OUT_DIR=$(pwd)/out_aarch64
make -j$(nproc)
```

## 2.4 部署到 Jetson

```bash
scp out_aarch64/sample_name jetson_user@jetson_ip:/home/user/
ssh jetson_user@jetson_ip "./sample_name"
```

## 相關筆記

- [[TensorRT 8.5.3 Sample Support Guide Ch1 - Introduction]]
