---
title: TensorRT I/O Formats、Sparsity 與空 Tensor
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/io-formats-sparsity.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT I/O Tensor 格式（Linear/CHW/HWC/DLA）、Structured Sparsity 2:4、空 Tensor 規則及輸入緩衝區重用。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - IOFormats
  - Sparsity
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT I/O Formats、Sparsity 與空 Tensor

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/io-formats-sparsity.html>

## I/O Formats

TRT 在網路內部自動選擇最佳資料格式，但在**網路 I/O 邊界**（標記為 input/output 的 tensor）及 plugin 資料傳遞處需顯式指定。

### 設定方式

```cpp
// 以 bitmask 設定允許的格式
auto formats = 1U << TensorFormat::kHWC8;
network->getInput(0)->setAllowedFormats(formats);
network->getInput(0)->setType(DataType::kHALF);  // kHWC8 只支援 kHALF
```

> `setAllowedFormats()` / `setType()` 對非 I/O tensor 無效，TRT 會忽略。

### 支援格式一覽

| 格式 | FP32 | FP16 | INT8 | BF16 | FP8 | 備註 |
|------|------|------|------|------|-----|------|
| `kLINEAR` | ✅ GPU | ✅ GPU | ✅ | ✅ | ✅ | 最通用 |
| `kCHW2` | ❌ | ✅ GPU | ❌ | ✅ | ❌ | |
| `kCHW4` | ❌ | ❌ | ✅ | ❌ | ❌ | |
| `kHWC8` | ❌ | ✅ GPU | ❌ | ✅ GPU | ❌ | channel 需 pad 至 8 的倍數 |
| `kCHW16` | ❌ | ✅ **DLA only** | ❌ | ❌ | ❌ | |
| `kCHW32` | ✅ GPU | ✅ GPU | ✅ | ❌ | ❌ | |
| `kDHWC8` | ❌ | ✅ GPU | ❌ | ✅ GPU | ❌ | 3D |
| `kHWC` | ✅ GPU | ❌ | ❌ | ❌ | ❌ | UINT8 也支援 |
| `kDLA_LINEAR` | ❌ | ✅ **DLA** | ✅ **DLA** | ❌ | ❌ | |
| `kDLA_HWC4` | ❌ | ✅ **DLA** | ✅ **DLA** | ❌ | ❌ | |
| `kHWC16` | ❌ | ✅ Ampere+ | ✅ GPU | ❌ | ✅ GPU | |

> **向量格式注意**：channel 維度需 zero-pad 至向量大小的倍數。  
> 例如 `[16,3,224,224]` + kHALF + kHWC8 → 實際緩衝區大小為 `16*8*224*224*2 bytes`，C=3~7 的填充部分需填 0。

## Structured Sparsity（2:4 稀疏性）

NVIDIA Ampere 以上架構支援，每 4 個元素中至少 2 個為 0 才符合規範。

| Layer | 稀疏性要求 |
|-------|----------|
| Convolution `[K,C,R,S]` | 每個 (k,r,s) 位置，每 4 個 input channel 至少 2 個為 0 |
| MatrixMultiply | reduction axis (K) 每 4 個元素至少 2 個為 0 |

```cpp
config->setFlag(BuilderFlag::kSPARSE_WEIGHTS);
config->setFlag(BuilderFlag::kFP16);   // 需同時啟用 FP16 或 INT8
// config->setFlag(BuilderFlag::kINT8);
```

> 用 `polygraphy inspect sparsity` 檢查 ONNX 模型是否符合 2:4 稀疏性。  
> 強制稀疏化可能造成精度損失，需用 PyTorch Automatic Sparsity 工具微調。  
> 稀疏 tactic 若比一般 tactic 慢，TRT 仍會自動選用一般 tactic。

**建構 log 範例**（需開啟 VERBOSE 等級）：
```
[V] [TRT] (Sparsity) Found 3 layer(s) eligible: conv1, conv2, conv3
[V] [TRT] (Sparsity) Chose 2 layer(s) using sparse tactics: conv2, conv3
```

## 空 Tensor（Empty Tensors）

- 任何維度為 0 的 tensor（如 `[0,3,224,224]`）為 empty tensor
- 大多數規則對 L=0 與正數 L 相同，例如：
  - concat `[x,y,z]` + `[x,y,w]` → `[x,y,z+w]`，不管 z/w 是否為 0
  - 廣播規則不變
- **記憶體位址**：empty tensor 仍需非 null 位址，不同 tensor 位址需相異（與 C++ `new T[0]` 語意一致）

## 輸入緩衝區重用（Reusing Input Buffers）

使用 CUDA event 告知應用程式輸入緩衝區何時可以重用，支援 pipeline 並行推論：

```cpp
context->setInputConsumedEvent(&inputReady);
// inputReady 事件觸發時，可立即填充下一個 batch 的輸入
```

## 相關參考

- [[TRT1050-IL-Ch06-PrecisionControl]] — 精度設定
- [[TRT1050-AR-Ch02-Capabilities]] — 完整資料型別與 Tensor 格式表
