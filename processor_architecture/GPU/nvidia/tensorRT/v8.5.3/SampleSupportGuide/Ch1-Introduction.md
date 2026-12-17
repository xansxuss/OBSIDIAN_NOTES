---
title: TensorRT 8.5.3 Sample Support Guide Ch1 - Introduction
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/sample-support-guide/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 Sample Support Guide 第一章：範例程式碼總覽、取得方式與基本編譯說明。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - 範例
  - Sample-Guide
  - v8.5.3
---

# Ch1 Introduction

## 1.1 範例程式概覽

TRT 8.5.3 提供的範例程式位於套件的 `samples/` 目錄，以及 GitHub（`NVIDIA/TensorRT` 倉庫 release/8.5 分支）。

| 範例分類 | 說明 |
|---------|------|
| C++ 範例 | `samples/sampleXxx/` |
| Python 範例 | `samples/python/` |
| OSS（Open Source）範例 | GitHub 上的附加範例 |

## 1.2 取得範例

```bash
# GitHub 取得 OSS 範例
git clone -b release/8.5 https://github.com/NVIDIA/TensorRT.git
cd TensorRT
git submodule update --init --recursive
```

## 1.3 基本編譯方式（C++ 範例）

```bash
cd /path/to/TensorRT/samples
mkdir build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/TensorRT/lib \
         -DTRT_OUT_DIR=$(pwd)/out
make -j$(nproc)
```

## 1.4 Python 範例前置

```bash
pip install -r requirements.txt
# 通常需要：pycuda, numpy, onnx, Pillow 等
```

## 相關筆記

- [[TensorRT 8.5.3 Sample Support Guide Ch6 - Image Classification]]
