---
title: TensorRT 8.5.3 Developer Guide Ch12 - Working with DLA
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第12章：DLA（Deep Learning Accelerator）設定方式、GPU回退機制、支援層與GPU並行使用。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - DLA
  - Jetson
  - developer-guide
  - v8-5-3
---

# Ch12 Working with DLA

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。本篇取代舊版非前綴的 `Ch7-Working-with-DLA.md`（舊章號有誤）。DLA（Deep Learning Accelerator）為 NVIDIA Jetson AGX Xavier / Orin 系列專用的低功耗推論硬體。

相關筆記：[[tensorRT]]、[[TRT853-DG-Ch02-TensorRTCapabilities]]、[[TRT853-DG-Ch07-WorkingWithINT8]]

## 12.1 DLA 概覽

| 項目 | 說明 |
|------|------|
| 裝置支援 | Jetson AGX Xavier、Jetson Xavier NX、Jetson Orin 系列 |
| 精度支援 | FP16、INT8 |
| Batch Size | DLA 3.9.0+ 才支援 batch > 1（見 TRT 8.5.3 Release Notes） |
| 優點 | 低功耗、高能效比，適合嵌入式邊緣部署 |

## 12.2 設定 DLA 推論

### C++ 設定方式

```cpp
config->setDefaultDeviceType(nvinfer1::DeviceType::kDLA);
config->setDLACore(0);                                     // 指定 DLA core 0 或 1
config->setFlag(nvinfer1::BuilderFlag::kGPU_FALLBACK);      // 不支援層自動回退 GPU
config->setFlag(nvinfer1::BuilderFlag::kFP16);              // DLA 需要 FP16 或 INT8
```

### Python 設定方式

```python
config.default_device_type = trt.DeviceType.DLA
config.DLA_core = 0
config.set_flag(trt.BuilderFlag.GPU_FALLBACK)
config.set_flag(trt.BuilderFlag.FP16)
```

### trtexec 指令

```bash
trtexec --onnx=model.onnx \
        --useDLACore=0 \
        --fp16 \
        --allowGPUFallback \
        --saveEngine=model_dla.engine
```

## 12.3 GPU 回退機制（GPU Fallback）

- 並非所有層都被 DLA 支援，需啟用 `kGPU_FALLBACK` 旗標；未設定時，不支援的層會造成建立失敗。
- 建議：先嘗試不加 fallback，確認哪些層不支援後再逐步優化網路結構以提高 DLA 覆蓋率。

## 12.4 DLA 支援的層類型（部分）

| 支援層 | 備註 |
|--------|------|
| Convolution | 2D，限制 kernel size |
| Deconvolution | 部分限制 |
| Pooling | Average / Max |
| Activation | ReLU、Sigmoid、TanH |
| Fully Connected | 有維度限制 |
| BatchNorm | 僅 Fused with Conv |
| Element-wise | Add / Mul |

> 完整支援列表請查閱官方 DLA Supported Layers 章節。

## 12.5 DLA 記憶體池

- DLA 有獨立的 managed SRAM、local DRAM、global DRAM 記憶體池上限，可用 `IBuilderConfig::setMemoryPoolLimit()` 分別設定 `kDLA_MANAGED_SRAM`、`kDLA_LOCAL_DRAM`、`kDLA_GLOBAL_DRAM`。
- SRAM 太小會導致部分子網路無法分配到 DLA、被迫回退 GPU。

## 12.6 DLA 與 GPU 並行

- 同一 engine 可混合 GPU 層與 DLA 層；以 `ILayer::setDeviceType()` 控制個別層的裝置。
- 通常 GPU 負責不支援 DLA 的複雜層，DLA 負責主幹（backbone）網路，兩者可並行執行，提升整體吞吐量。

## 12.7 INT8 + DLA

- DLA 做 INT8 推論時僅能使用 `IInt8EntropyCalibrator2` 做校正（見 [[TRT853-DG-Ch07-WorkingWithINT8]]）。

## 相關筆記

- [[TRT853-DG-Ch07-WorkingWithINT8]]
- [[TRT853-DG-Ch11-WorkingWithConditionals]]
- [[TRT853-DG-Ch13-PerformanceBestPractices]]
