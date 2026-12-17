---
title: TensorRT 10.5.0 Support Matrix Ch02 - Hardware and Precision
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#hardware-precision-matrix
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Support Matrix 第 2 章：各 compute capability 硬體的精度模式與 DLA 支援，及已移除的硬體。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/SupportMatrix
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - support-matrix
---

# 2. Hardware and Precision

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/support-matrix/index.html#hardware-precision-matrix>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Support-Matrix-Guide.pdf`（同資料夾）。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[TensorRT_reference]]

## 重點

下表列出 NVIDIA 硬體與其支援的精度模式。TensorRT 已編譯成支援所有 **SM 7.5 以上**的 NVIDIA 硬體；表中也列出各硬體是否有 DLA。

### 表 2：支援的硬體

| Compute Capability | 範例裝置 | TF32 | FP32 | FP16 | FP8 | BF16 | INT8 | FP16 Tensor Core | INT8 Tensor Core | DLA |
|--------------------|----------|------|------|------|-----|------|------|------------------|------------------|-----|
| 9.0 | H100、GH200 480GB | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ |
| 8.9 | L40S | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ |
| 8.7 | DRIVE AGX Orin | ✔ | ✔ | ✔ | ✘ | ✘ | ✔ | ✔ | ✔ | ✔ |
| 8.6 | A10 | ✔ | ✔ | ✔ | ✘ | ✔ | ✔ | ✔ | ✔ | ✘ |
| 8.0 | A100 | ✔ | ✔ | ✔ | ✘ | ✔ | ✔ | ✔ | ✔ | ✘ |
| 7.5 | T4 | ✘ | ✔ | ✔ | ✘ | ✘ | ✔ | ✔ | ✔ | ✘ |

### 表 3：已移除的硬體

| Compute Capability | 範例裝置 | TF32 | FP32 | FP16 | FP8 | BF16 | INT8 | FP16 Tensor Core | INT8 Tensor Core | DLA |
|--------------------|----------|------|------|------|-----|------|------|------------------|------------------|-----|
| 7.0 | V100 | ✘ | ✔ | ✔ | ✘ | ✘ | ✔ | ✔ | ✘ | ✘ |

說明：Volta（SM 7.0）自 TensorRT 10.5 起移除（見 [[TRT1050-RN-Ch01-TensorRTRelease10XX]]）；FP8 僅 Hopper（9.0）與 Ada Lovelace（8.9）支援；DLA 僅 Orin（8.7）。精度與 Tensor Core 的觀念見 [[TRT1050-DG-Ch02-TensorRTSCapabilities]]。

---
上一篇：[[TRT1050-SM-Ch01-FeaturesForPlatformsAndSoftware]]｜索引：[[tensorRT/v10.5.0/SupportMatrix/_index|索引]]｜下一篇：[[TRT1050-SM-Ch03-ComputeCapabilityPerPlatform]]
