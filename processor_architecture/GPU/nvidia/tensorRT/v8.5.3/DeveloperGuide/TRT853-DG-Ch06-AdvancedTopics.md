---
title: TensorRT 8.5.3 Developer Guide Ch06 - Advanced Topics
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第6章：多裝置推論、Pipelining、Refit、版本相容、enqueue比較、結構化稀疏、Algorithm Selection。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - developer-guide
  - v8-5-3
  - nvidia
---

# Ch06 Advanced Topics

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。本篇取代舊版非前綴的 `Ch6-Advanced-Topics.md`。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 6.1 多裝置推論（Multi-Device Inference）

- 一個 engine 可在多個執行緒中各建立一個 `IExecutionContext` 並行推論；每個 context 擁有獨立的 activation 記憶體，不互相干擾。
- 跨 GPU 推論：在各 GPU 上分別建立 engine，透過 CUDA 記憶體複製傳遞資料（`cudaSetDevice()` 切換裝置後各自建置）。

```cpp
// 每個執行緒建立獨立的 ExecutionContext
auto ctx1 = engine->createExecutionContext();
auto ctx2 = engine->createExecutionContext();
// 兩個 context 可並行執行於不同 stream
```

## 6.2 推論流水線（Pipelining）

利用 CUDA stream 實現計算與資料傳輸重疊，典型三段：複製輸入（H→D）→ 執行推論 → 複製輸出（D→H）。

```cpp
// Stream A 執行推論時，Stream B 同時傳輸下一批資料
context->enqueueV2(buffers, streamA, nullptr);
cudaMemcpyAsync(d_input_B, h_input_B, size, cudaMemcpyHostToDevice, streamB);
```

## 6.3 Refit（動態更新權重）

- 允許不重新建立引擎更新模型權重；需在 config 設定 `BuilderFlag::kREFIT`；適用頻繁更新權重的場景（如 A/B 測試、強化學習）。
- 用 `IRefitter` 介面更新：`setWeights()` 指定新權重後呼叫 `refitCudaEngine()`。

## 6.4 版本相容（Version Compatibility）

- TRT 8.5 支援用 ONNX parser 建立版本相容的 engine，可在較新的 TRT 次版本上執行（有限度向前相容）。
- 需設定 `kVERSION_COMPATIBLE` builder flag；限制：僅支援用 ONNX parser 建的網路，且會停用部分 layer 融合最佳化（速度可能略降）。

## 6.5 Enqueue 與 Execute 比較

| 方法 | 說明 | 建議 |
|------|------|------|
| `executeV2` | 同步執行，阻塞直到完成 | 偵錯用 |
| `enqueueV2` | 非同步執行，立即返回 | 正式部署（配合 stream） |

## 6.6 結構化稀疏（Sparse Weights）

- Ampere（SM 8.0+）以上 GPU 支援 2:4 結構化稀疏，推論速度最高提升 2×。
- 需在訓練時用稀疏化工具（如 ASP，Automatic SParsity）處理權重，並以 `kSPARSE_WEIGHTS` flag 建立引擎。

## 6.7 Algorithm Selection 與 Timing Cache

- 可用 `IAlgorithmSelector` 介面選擇特定算法，滿足重現性需求（見 [[TRT853-DG-Ch05-HowTensorRTWorks]] 5.5 決定性）。
- Timing cache 可序列化後跨不同建置任務共用（相同 GPU），加速重複建置。

```cpp
config->setFlag(BuilderFlag::kDISABLE_TIMING_CACHE);   // 需要停用快取時
```

## 6.8 Optimization Profile（動態形狀）

- 用於動態形狀的建置，詳細說明見 [[TRT853-DG-Ch08-WorkingWithDynamicShapes]]。

## 相關筆記

- [[TRT853-DG-Ch05-HowTensorRTWorks]]
- [[TRT853-DG-Ch07-WorkingWithINT8]]
- [[TRT853-DG-Ch13-PerformanceBestPractices]]
