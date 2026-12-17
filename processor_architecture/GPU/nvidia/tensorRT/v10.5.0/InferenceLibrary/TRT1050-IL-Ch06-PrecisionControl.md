---
title: TensorRT Algorithm Selection、精度控制與強型別網路
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT 演算法選擇（Editable Timing Cache）、強型別網路、網路/層級精度控制（FP16/INT8/TF32/BF16）及計算精度管理。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - PrecisionControl
  - StronglyTyped
  - FP16
  - INT8
  - TF32
  - BF16
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT Algorithm Selection、精度控制與強型別網路

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html>

## 演算法選擇與可重現建構

TRT 預設選擇執行時間最短的演算法，計時結果受系統雜訊影響，同一模型兩次建構結果可能不同（非 bit-identical）。

### Editable Timing Cache（新方式）

```cpp
// 首次建構：啟用可編輯 timing cache，同時保留 log 與 cache 檔案
config->setFlag(BuilderFlag::kEDITABLE_TIMING_CACHE);
// log 中記錄每個 layer 的名稱、key、可用 tactics、選擇的 tactic
```

```cpp
// 再次建構：載入 cache，透過 ITimingCache::update() 指定特定 layer 的 tactic
// TRT 建構時會使用指定的 tactic（每個 layer 只能指定一個）
```

> 舊版 `IAlgorithmSelector` 仍可用，但已不推薦。

## 強型別網路（Strongly Typed）

**目的**：讓 TRT 嚴格遵守模型中指定的精度（如 AutoCast、Quantization from Model-Optimizer），不自動調整。

```cpp
INetworkDefinition* network = builder->createNetworkV2(
    1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED));
```

| 特性 | 說明 |
|------|------|
| 型別推導 | TRT 依 operator type spec 自動推導所有 tensor 型別 |
| 效能 | 建構較快（評估的 kernel 少），但執行可能較慢 |
| 不支援 | DLA、`setPrecision`/`setOutputType` layer API |
| 不可用 flag | `kFP16`、`kBF16`、`kFP8`、`kINT8`、`kINT4`、`kFP4` |
| 可用 flag | `kTF32`（控制 Tensor Core 使用，非資料型別） |

## 弱型別網路的精度控制（Weakly-Typed）

### 網路層級 Flags

```cpp
// 查詢平台硬體支援
builder->platformHasFastFp16();

// 啟用低精度計算（可獨立組合）
config->setFlag(BuilderFlag::kFP16);
config->setFlag(BuilderFlag::kBF16);  // Ampere 及更新架構
// 若 kFP16 更快但精度足夠，TRT 會自動選擇

// 注意：I/O bindings 預設仍為 FP32
```

### Layer 層級精度控制

```cpp
// 指定 layer 偏好的輸入/輸出型別
layer->setPrecision(DataType::kFP16);
layer->setOutputType(out_tensor_index, DataType::kFLOAT);
```

預設為「偏好型別」，若有更快的實作 TRT 會選用並發出警告。可強制執行：

```cpp
config->setFlag(BuilderFlag::kPREFER_PRECISION_CONSTRAINTS); // 偏好（警告）
config->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);   // 強制（無滿足則報錯）
```

> Conv/Deconv/FC 支援 INT8 輸入 + FP16/FP32 輸出（量化輸入保留高精度輸出）。  
> `ITensor::setType()` 只影響 I/O tensor，不影響 layer 計算精度。

## TF32

- 預設**啟用**（不保證一定使用）
- 乘法先四捨五入至 FP16 精度，但保留 FP32 動態範圍；累加用 FP32
- 適合需要高動態範圍但可接受略低精度的場景

```cpp
config->clearFlag(BuilderFlag::kTF32);  // 關閉
// 環境變數：NVIDIA_TF32_OVERRIDE=0 也可關閉（僅供偵錯）
```

> 除非需要 TF32 的高動態範圍，FP16 通常效能更好。

## BF16

```cpp
config->setFlag(BuilderFlag::kBF16);  // Ampere (SM 8.0) 及更新架構
```

## 計算精度的精細控制

| Layer | 控制方式 |
|-------|---------|
| `INormalizationLayer` | `setPrecision()` 控制累加精度（預設 FP32 防止 overflow） |
| `IMatrixMultiplyLayer` | 強型別模式下，可將 FP16 輸入 cast 至 FP32 後做 GEMM，TRT 會 fuse 成單一 kernel（FP16 input + FP32 accumulate） |

## 相關參考

- [[TRT1050-IL-Ch12-QuantizedTypes]] — INT8/FP8/FP4 量化工作流
- [[TRT1050-IL-Ch07-IOFormatsSparsity]] — I/O Formats 與 Sparsity
- [[TRT1050-AR-Ch02-Capabilities]] — 支援型別總表
