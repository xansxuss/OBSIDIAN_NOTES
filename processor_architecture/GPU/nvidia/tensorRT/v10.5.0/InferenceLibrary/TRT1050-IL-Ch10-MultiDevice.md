---
title: TensorRT Tiling Optimization 與 Multi-Device Inference
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/multi-device.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT Tiling Optimization（跨 kernel 快取）與 Multi-Device Inference Preview Feature（多 GPU 擴展推論）：DistCollective（NCCL）與多 GPU Attention。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - TilingOptimization
  - MultiDevice
  - NCCL
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT Tiling Optimization 與 Multi-Device Inference

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/multi-device.html>

## Tiling Optimization（跨 Kernel 快取最佳化）

**目的**：利用 on-chip cache（L2）提升連續 kernel 的執行效率，對記憶體頻寬受限的平台有顯著效益。

```cpp
// 設定最佳化等級（預設 0 = 不啟用）
builderConfig->setTilingOptimizationLevel(level);
// 等級越高，搜索空間越大、效能越佳，但建構時間顯著增加

// 提示 TRT 可用的 L2 cache 大小（bytes）
builderConfig->setL2LimitForTiling(size);
// 幫助 TRT 在多個 task 並行執行時選擇更適合的 tiling 方案
// 注意：非所有 layer 都能套用此限制
```

## Multi-Device Inference（Preview Feature）

> 🔬 **預覽功能**，Preview Feature ID：`kMULTIDEVICE_RUNTIME_10_16`

**用途**：跨多 GPU 擴展推論，適合：
- 模型超過單 GPU 記憶體
- 記憶體受限工作負載需降低延遲

### 兩種能力

| 功能 | 說明 | 最低硬體需求 |
|------|------|------------|
| **DistCollective** | AllReduce / AllGather / Broadcast / Reduce / ReduceScatter（NCCL） | Ampere（SM 80）+ |
| **Multi-device Attention** | Context parallelism（KV sequence 跨 GPU 分割） | Blackwell（SM 100）+ |

### 設定流程

```cpp
// 1. 啟用 Preview Feature
config->setPreviewFeature(PreviewFeature::kMULTIDEVICE_RUNTIME_10_16, true);

// 2. 建構期設定 layer rank 數
collectiveLayer->setNbRanks(numGpus);  // DistCollective
attention->setNbRanks(numGpus);         // Multi-device Attention

// 3. Runtime：初始化 NCCL communicator
ncclCommInitRank(...);  // 或 ncclCommInitAll(...)
context->setCommunicator(ncclComm);

// 4. 每個 rank 各自呼叫 enqueueV3（需同步執行）
context->enqueueV3(stream);
// ⚠️ 所有 rank 必須同時呼叫，否則 NCCL collective 會無限等待
```

每個 rank 需要：
- 載入相同的 engine
- 自行分配 I/O 緩衝區
- 自己的 `IExecutionContext` 與 CUDA stream

### 平台支援

| 架構 | OS | CUDA 版本 |
|------|----|---------:|
| x86_64 | Ubuntu 24.04 / Rocky 8 | 12.9, 13.2 |
| AArch64 | Ubuntu 22.04 | 13.2 |

> 不支援：Automotive / RTX special builds / DLA builds / Coverity builds

### Feature 相容性

| 功能 | 支援？ | 備註 |
|------|-------|------|
| DLA | ❌ | |
| Ragged Tensor | ❌ | |
| Weight stripped engine | ❌ | |
| Refittable weights | ❌ | |
| Weight Streaming | ✅ | 每個 rank 獨立 stream 自己的 sharded 權重 |
| Strongly Typed | ✅ | |
| CUDA graphs | ✅ | |
| 量化 | ✅ | |
| Multi-device Attention 精度 | 部分 | 僅 BF16 / FP16 |
| DistCollective 精度 | 部分 | FP32/FP16/BF16/FP8/INT64/INT32/INT8/UINT8/BOOL |

## 相關參考

- [[TRT1050-AR-Ch02-Capabilities]] — Multi-Device Inference 能力概覽
- [[TRT1050-IL-Ch09-WeightStreaming]] — Weight Streaming 設定（與 Multi-Device 相容）
