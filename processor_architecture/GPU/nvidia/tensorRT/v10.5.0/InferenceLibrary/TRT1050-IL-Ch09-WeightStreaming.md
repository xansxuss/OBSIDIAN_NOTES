---
title: TensorRT Weight Streaming 與跨平台相容性
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/weight-streaming.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT Weight Streaming（將權重卸載至 host 記憶體）的啟用方式、記憶體預算設定，以及跨平台 engine 建構（Linux→Windows）。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - WeightStreaming
  - CrossPlatform
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT Weight Streaming 與跨平台相容性

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/weight-streaming.html>

## Weight Streaming

**目的**：將部分權重卸載至 host（CPU）記憶體，推論時按需從 host 串流至 GPU，釋放 device 記憶體以支援更大模型或更大 batch。

> ⚠️ **前提**：只支援 **Strongly Typed** 網路。

### 建構期啟用

```cpp
builder->createNetworkV2(
    1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED));
config->setFlag(BuilderFlag::kWEIGHT_STREAMING);
```

### Runtime 設定記憶體預算

```cpp
// 查詢相關資訊
size_t streamableSize = engine->getStreamableWeightsSize();     // 可 stream 的總權重大小
size_t scratchExtra   = engine->getWeightStreamingScratchMemorySize(); // weight streaming 需要的額外 scratch
size_t totalScratch   = engine->getDeviceMemorySizeV2();        // 啟用 streaming 後的 context 總 scratch

// 設定 device 記憶體預算（單位：bytes）
engine->setWeightStreamingBudgetV2(size);
// 若 size > streamableSize，自動縮減為 streamableSize（等同關閉 streaming）

// 自動判斷預算（可能不最佳，有 OOM 風險）
size_t autoBudget = engine->getWeightStreamingAutomaticBudget();

// 查詢目前預算
size_t budget = engine->getWeightStreamingBudgetV2();
```

> **調整預算限制**：只有在該 engine 沒有活躍的 context 時，才能重新呼叫 `setWeightStreamingBudgetV2()`。

### 反序列化建議

```cpp
// 使用 IStreamReaderV2 直接從檔案反序列化，避免暫存緩衝區，降低 host 記憶體峰值
class MyStreamReaderV2 : public IStreamReaderV2 { ... };
engine = runtime->deserializeCudaEngine(readerV2);
```

> 一般反序列化會在 host 分配暫存緩衝區存放所有權重，可能提高 host 記憶體峰值。

TRT 會自動決定哪些權重保留在 device，以最大化計算與權重載入的重疊。

## 跨平台相容性（Cross-Platform Compatibility）

預設 engine 只能在**建構它的平台**上執行（相同 OS + CPU 架構）。

**範例：在 Linux x86_64 建構，在 Windows x86_64 執行**

```cpp
config->setRuntimePlatform(nvinfer1::RuntimePlatform::kWINDOWS_AMD64);
```

| 注意事項 | 說明 |
|---------|------|
| 效能 | 跨平台 engine 可能與原生建構略有差異 |
| 無法在 host 執行 | 跨平台 engine 不能在建構它的原始平台上跑 |
| 搭配版本相容 | 同時使用 version forward compatibility 時，需加 `kEXCLUDE_LEAN_RUNTIME` |
| 需要額外函式庫 | 建構 Windows 目標需安裝 Windows builder resource library |

## 相關參考

- [[TRT1050-IL-Ch04-VersionCompatibility]] — Lean Runtime、Version Compatible engine
- [[TRT1050-IL-Ch05-RefittingEngines]] — Weight Stripping + Lean Runtime 最小化包
- [[TRT1050-AR-Ch02-Capabilities]] — Weight Streaming 能力概覽（強型別限定）
