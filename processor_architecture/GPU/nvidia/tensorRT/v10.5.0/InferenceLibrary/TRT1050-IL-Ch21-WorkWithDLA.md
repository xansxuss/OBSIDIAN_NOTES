---
title: TensorRT 10.5.0 – Working with DLA
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-dla.html
author: 
published: 
created: 2026-11-20
description: TensorRT DLA（Deep Learning Accelerator）整合指南：API 設定、GPU Fallback、支援層摘要、I/O 格式、Standalone Mode 與記憶體池調整，適用 Jetson Orin/Xavier。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - DLA
  - Jetson
  - Orin
  - Xavier
  - INT8
  - nvidia
---

# Working with DLA

DLA（Deep Learning Accelerator）是 NVIDIA Jetson 系列（Orin/Xavier）上的固定功能加速器，專為 CNN 運算設計，比 GPU 更省電，適合安全關鍵應用。

---

## 基本限制

| 限制 | 說明 |
|------|------|
| 最大 Batch Size | 4096 |
| 非 Batch 維度最大值 | 8192 |
| 動態維度 | 不支援（profile min=max=opt）|
| 同時載入 Loadable 數 | 每個核心最多 16 個 |
| 精度 | 僅 FP16 和 INT8 |

---

## 建構期 API（IBuilderConfig）

```cpp
// 設定整個網路預設跑在 DLA
config->setDefaultDeviceType(DeviceType::kDLA);
config->setDLACore(0);  // 選擇 DLA 核心（0 ~ getNbDLACores()-1）
config->setFlag(BuilderFlag::kFP16);  // 或 kINT8
config->setFlag(BuilderFlag::kGPU_FALLBACK);  // 允許不支援層 fallback 到 GPU

// 設定特定層在 DLA 執行
if (config->canRunOnDLA(conv1))
    config->setDeviceType(conv1, DeviceType::kDLA);
```

**常用 API：**

| 方法 | 說明 |
|------|------|
| `setDeviceType(layer, DeviceType)` | 設定特定層的執行裝置 |
| `canRunOnDLA(layer)` | 確認層是否支援 DLA |
| `setDefaultDeviceType(DLA)` | 整個網路預設 DLA |
| `allowGPUFallback(true)` | 不支援的層 fallback 到 GPU |
| `getMaxDLABatchSize()` | 查詢 DLA 支援的最大 batch |
| `getNbDLACores()` | 查詢可用 DLA 核心數 |

---

## trtexec 快速使用

```bash
# 在 DLA 核心 0 執行 ResNet-50（FP16，允許 GPU Fallback）
./trtexec --onnx=ResNet50.onnx --useDLACore=0 --fp16 --allowGPUFallback
```

---

## 支援層摘要

| 層 | 精度 | 重要限制 |
|----|------|---------|
| Activation | FP16/INT8 | 僅 2D；ReLU/Sigmoid/TanH/Clipped ReLU/Leaky ReLU |
| Convolution/FC | FP16/INT8 | 2D；kernel [1,32]；stride [1,8]；channels [1,8192] |
| Deconvolution | FP16/INT8 | 2D；無 grouped/dilated；padding=0 |
| ElementWise | FP16/INT8 | 2D；Sum/Sub/Product/Max/Min/Div/Pow |
| Pooling | FP16/INT8 | 2D；MAX/AVERAGE；window [1,8]；stride [1,16] |
| Softmax | FP16/INT8 | 僅 Orin；dims [1,8192] |
| Scale | FP16/INT8 | 2D；Uniform/Per-Channel/ElementWise |
| Shuffle | FP16/INT8 | 4D；不可轉置 batch 維度 |
| Slice | FP16/INT8 | 4D；僅靜態 slicing |

---

## GPU Fallback 模式

無法在 DLA 執行的情況：
- 層操作不支援
- 參數超出 DLA 支援範圍
- Batch 超出 DLA 上限
- 無可用 DLA 核心

```cpp
config->setFlag(BuilderFlag::kGPU_FALLBACK);  // 啟用自動 fallback
```

停用 GPU Fallback 時，遇到不支援層直接報錯。

---

## I/O 格式

| 方向 | 支援格式 |
|------|---------|
| DLA 輸入 | kDLA_LINEAR (FP16/INT8)、kDLA_HWC4 (FP16/INT8)、kCHW16 (FP16)、kCHW32 (INT8) |
| DLA 輸出 | kDLA_LINEAR、kCHW16 (FP16)、kCHW32 (INT8) |

**kDLA_HWC4 限制：**
- C 只能是 1、3 或 4
- 第一層必須是 Convolution

---

## DLA Standalone Mode（cuDLA 使用）

產生不依賴 TensorRT Runtime 的獨立 DLA Loadable：

```cpp
builderConfig->setDefaultDeviceType(DeviceType::kDLA);
builderConfig->setEngineCapability(EngineCapability::kDLA_STANDALONE);
builderConfig->setFlag(BuilderFlag::kFP16);
builderConfig->setFlag(BuilderFlag::kDIRECT_IO);  // 必須設定，禁止自動 reformat
```

```bash
# trtexec 產生 DLA Loadable
./trtexec --onnx=model.onnx --saveEngine=model_loadable.bin \
  --useDLACore=0 --fp16 --safe \
  --inputIOFormats=fp16:chw16 --outputIOFormats=fp16:chw16 --skipInference
```

---

## 記憶體池調整（Memory Pools）

| 池類型 | 說明 |
|--------|------|
| Managed SRAM | 類 cache；Orin 每核心 1 MiB，Xavier 4 MiB 共享 |
| Local DRAM | 儲存中間 tensor；增大可卸載更多層至 DLA |
| Global DRAM | 儲存權重；增大可卸載更多層至 DLA |

```cpp
builderConfig->setMemoryPoolLimit(MemoryPoolType::kDLA_MANAGED_SRAM, 1 << 20); // 1 MiB
```

> ⚠️ 池大小須為 2 的冪次方，最小 4 KiB。Orin 預設值為 0.5 MiB（保守值），單一 DLA 子網路可調高至 1 MiB 提升效能。

---

## Orin vs Xavier 差異

| 特性 | Orin | Xavier |
|------|------|--------|
| Managed SRAM | 每核心 1 MiB（獨立） | 4 MiB 共享 |
| FP16 卷積 | 比 Xavier 高達 2x 延遲 | 較低延遲 |
| 權重儲存 | FP19（4-byte，含 padding）| 標準 |
| 結構化稀疏 | 支援 2:4（INT8）| 不支援 |

---

## Structured Sparsity（Orin 專屬）

- 支援 **2:4 稀疏**（每連續 4 個值中 2 個為 0，沿 C 維度）
- 僅限 **INT8 Convolution**（非 NHWC 格式）
- C 大小 > 64；K % 64 ∈ {0,1,2,4,8,16,32}
- 量化後 INT8 權重 ≤ 256K 時才有效益

---

## 相關參考

- [[TRT1050-IL-Ch11-QuantizedTypes]] — INT8/FP16 量化型別
- [[TRT1050-IL-Ch04-VersionCompatibility]] — Engine Capability
