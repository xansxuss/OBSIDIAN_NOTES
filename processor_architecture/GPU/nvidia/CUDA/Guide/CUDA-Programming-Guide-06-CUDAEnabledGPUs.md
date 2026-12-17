---
title: "CUDA Programming Guide Ch06 - CUDA-Enabled GPUs"
source: "https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#cuda-enabled-gpus"
author: ""
published: ""
created: 2026-11-07
description: "列出支援 CUDA 的 GPU 型號與其 Compute Capability 的官方參考頁面。"
categorization: "GPU/CUDA/硬體"
tags:
  - CUDA
  - GPU
  - ComputeCapability
  - NVIDIA
---

## 概述

本章節僅提供一個簡短說明，將讀者導向官方 GPU 支援清單頁面。

CUDA 支援 GPU 的完整清單（包含各型號的 [[Compute Capability]] 版本）請參閱 NVIDIA 官方網站：

👉 **https://developer.nvidia.com/cuda-gpus**

## 重點

- 每款支援 CUDA 的 GPU 均有對應的 **Compute Capability（計算能力）**版本號，格式為 `X.Y`。
- Compute Capability 決定裝置支援的功能集，詳見 [[CUDA-Programming-Guide-16-ComputeCapabilities]]。
- 在程式中可透過 `cudaDeviceProp.major` / `.minor` 查詢當前裝置的 Compute Capability。

```cpp
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);
printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
```
