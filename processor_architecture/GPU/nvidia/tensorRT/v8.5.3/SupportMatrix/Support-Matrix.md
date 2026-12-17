---
title: TensorRT 8.5.3 Support Matrix
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/support-matrix/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 完整支援矩陣：CUDA、cuDNN、GPU 架構、作業系統、框架版本相容性。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - 支援矩陣
  - 相容性
  - v8.5.3
---

# TensorRT 8.5.3 Support Matrix

## 軟體相依版本

| 組件 | 版本 |
|------|------|
| TensorRT | 8.5.3.1 |
| CUDA | 11.4 / 11.6 / 11.7 / 11.8 |
| cuDNN | 8.6.0 |
| TensorFlow（TF-TRT） | 1.15.5 |
| PyTorch（Torch-TRT） | 1.11.0 |
| ONNX | 1.12.0 |
| ONNX Opset（Parser 測試） | 16 |
| TRT 支援算子 Opset | 最高 17 |

## 支援的 GPU 架構

| 架構 | Compute Capability | 備註 |
|------|-------------------|------|
| Kepler | SM 3.x | **此版為最後支援版本** |
| Maxwell | SM 5.x | **此版為最後支援版本** |
| Pascal | SM 6.x | 支援 INT8（CC 6.1+） |
| Volta | SM 7.0 | Tensor Core FP16 |
| Turing | SM 7.5 | INT8 Tensor Core |
| Ampere | SM 8.x | Sparse Weight（2:4）支援 |
| Ada Lovelace | SM 8.9 | 最新架構 |
| Hopper | SM 9.0 | 資料中心 |

## 支援的作業系統

| 作業系統 | 說明 |
|---------|------|
| Ubuntu 18.04 / 20.04 / 22.04 | x86_64 與 SBSA（ARM） |
| CentOS / RHEL 7 / 8 | x86_64 |
| Windows 10 / Server 2019 | x86_64 |
| JetPack 5.0+ | Jetson（aarch64） |

## 精度支援矩陣

| GPU 架構 | FP32 | FP16 | INT8 | BF16 | TF32 | Sparse |
|---------|------|------|------|------|------|--------|
| Kepler (SM 3.x) | ✓ | - | - | - | - | - |
| Maxwell (SM 5.x) | ✓ | ✓ | - | - | - | - |
| Pascal (SM 6.0) | ✓ | ✓ | - | - | - | - |
| Pascal (SM 6.1) | ✓ | ✓ | ✓ | - | - | - |
| Volta (SM 7.0) | ✓ | ✓ | ✓ | - | - | - |
| Turing (SM 7.5) | ✓ | ✓ | ✓ | - | - | - |
| Ampere (SM 8.x) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Ada (SM 8.9) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

## Python 版本支援

| Python 版本 | 支援 |
|-----------|------|
| 3.6 | ✓ |
| 3.7 | ✓ |
| 3.8 | ✓ |
| 3.9 | ✓ |
| 3.10 | ✓ |

## 相關筆記

- [[TensorRT 8.5.3 Release Notes 1.1]]
- [[TensorRT 8.5.3 Developer Guide Ch2 - TensorRT Capabilities]]
- [[TensorRT 8.5.3 ONNX Opset Guide]]
