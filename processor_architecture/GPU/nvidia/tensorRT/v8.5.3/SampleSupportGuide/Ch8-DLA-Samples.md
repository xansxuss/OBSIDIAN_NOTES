---
title: TensorRT 8.5.3 Sample Support Guide Ch8 - DLA Samples
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/sample-support-guide/index.html
author: NVIDIA
published: 2022-12-01
created: 2026-11-20
description: TRT 8.5.3 Sample Support Guide 第八章：DLA 範例，在 Jetson 裝置上使用 DLA 進行推論。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3
tags:
  - TensorRT
  - DLA
  - Jetson
  - Sample-Guide
  - v8.5.3
---

# Ch8 DLA Samples

## 8.1 DLA 範例說明

- 適用於 Jetson AGX Xavier / Orin 系列裝置
- 展示如何以 TRT Builder 指定 DLA Core 建立 Engine

## 8.2 範例執行

```bash
# 使用 trtexec 建立並執行 DLA Engine
trtexec --onnx=resnet50.onnx \
        --useDLACore=0 \
        --fp16 \
        --allowGPUFallback \
        --saveEngine=resnet50_dla.engine

trtexec --loadEngine=resnet50_dla.engine \
        --useDLACore=0
```

## 8.3 程式碼方式

```cpp
// 見 DeveloperGuide Ch7 的完整 DLA 設定說明
config->setDefaultDeviceType(nvinfer1::DeviceType::kDLA);
config->setDLACore(0);
config->setFlag(nvinfer1::BuilderFlag::kGPU_FALLBACK);
```

## 8.4 效能比較

| 推論方式 | 功耗 | 延遲 | 適用場景 |
|---------|------|------|---------|
| GPU（FP16） | 高 | 最低 | 高精度推論 |
| DLA（FP16） | 低 | 中等 | 低功耗邊緣部署 |
| DLA（INT8） | 最低 | 中等 | 超低功耗嵌入式 |

## 相關筆記

- [[TensorRT 8.5.3 Developer Guide Ch7 - Working with DLA]]
