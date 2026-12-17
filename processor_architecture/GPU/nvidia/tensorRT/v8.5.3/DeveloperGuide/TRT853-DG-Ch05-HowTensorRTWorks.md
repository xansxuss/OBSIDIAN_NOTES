---
title: TensorRT 8.5.3 Developer Guide Ch05 - How TensorRT Works
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第5章：物件生命週期、錯誤處理、記憶體用量、執行緒安全與決定性。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - developer-guide
  - v8-5-3
  - nvidia
---

# Ch05 How TensorRT Works

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 本章重點

說明 TensorRT 內部運作：物件生命週期、錯誤處理、記憶體、執行緒、決定性。

## 5.1 物件生命週期

- API 以類別為基礎，有些類別是其他類別的工廠；使用者擁有的物件，工廠物件的壽命必須涵蓋其建立物件的壽命。例如 `NetworkDefinition`、`BuilderConfig` 由 `Builder` 建立，應先於 `Builder` 銷毀。
- 例外：builder 建出 engine 後，可銷毀 builder、network、parser、build config，繼續使用 engine。

## 5.2 錯誤處理與記錄

- 建立最上層介面（builder、runtime）時必須提供 `Logger` 實作；logger 壽命須涵蓋應用程式所有使用該介面的期間，且實作須**執行緒安全**。
- 主要錯誤處理機制是 `ErrorRecorder` 介面：可附加到 API 物件接收錯誤；找不到 recorder 時透過關聯的 logger 輸出。
- CUDA 錯誤通常是非同步的：同一 CUDA context 內非同步執行多個推論時，GPU 的非同步錯誤可能在不是產生它的 execution context 被觀察到。

## 5.3 記憶體

### 5.3.1 Build 階段

- build 時要配置裝置記憶體替各 layer 實作計時；workspace 上限（`IBuilderConfig::setMaxWorkspaceSize()`）控制單一 layer 可用的暫存空間，預設為裝置全部 global memory。
- build 階段主機記憶體通常有兩份權重：原始網路與 build 時納入 engine 的；融合權重（如卷積 + batch norm）會產生額外暫存 tensor。

### 5.3.2 Runtime 階段

- 主機記憶體用量相對少，裝置記憶體可能很多：engine 還原時配置裝置記憶體存放權重，序列化 engine 大小約等於權重所需記憶體。
- 每個 `ExecutionContext` 用兩種裝置記憶體：
  1. **持久記憶體**：部分 layer 實作需要，大小與輸入形狀有關，各 context 不能共用。
  2. **Activation 記憶體**：存放中間結果與暫存空間；TensorRT 讓生命週期不重疊的 activation 共用同一塊記憶體以節省用量。
- 可用 `ICudaEngine::createExecutionContextWithoutDeviceMemory()` 建立不含 activation 記憶體的 context，自行提供並在多個 context 間共用；所需大小由 `ICudaEngine::getDeviceMemorySize()` 回傳。
- builder 在 `kINFO` 等級會輸出持久記憶體與 scratch 用量：

```text
[I] [TRT] Total Host Persistent Memory: 106528
[I] [TRT] Total Device Persistent Memory: 29785600
[I] [TRT] Max Scratch Memory: 9970688
```

- 預設 TensorRT 直接向 CUDA 配置裝置記憶體；可用 `IGpuAllocator` 自訂配置器。
- cuDNN、cuBLAS 可能佔用大量裝置記憶體；可用 `TacticSources` 控制是否使用。

### CUDA Lazy Loading

- 設定 `CUDA_MODULE_LOADING=LAZY` 可降低 TensorRT 的 GPU 與主機記憶體峰值用量、加快初始化，效能影響可忽略。

## 5.4 執行緒

- TensorRT 物件**一般不是執行緒安全**的，須自行序列化不同執行緒對同一物件的存取。
- 預期並行模型：不同執行緒操作不同的 execution context；多執行緒同時用同一個 context 會造成未定義行為。
- 以下操作是執行緒安全的：對 runtime/engine 的非修改操作、還原 engine、建立 execution context、plugin 註冊/取消註冊。
- 多個 builder 在不同執行緒使用沒有安全問題，但共用同一張 GPU 建置會因計時干擾影響最佳 engine 選擇。

## 5.5 決定性（Determinism）

- builder 依計時挑最快 kernel，計時受雜訊影響（GPU 其他工作、時脈波動），連續兩次 build 不一定選到同樣實作。
- 不同實作的浮點運算順序不同，輸出有微小差異；FP16/FP32 混用時差異可能較明顯。
- 可用 `IAlgorithmSelector` 介面強制 builder 對某層選特定實作，確保每次 build 選同樣 kernel。
- engine 建好後行為是決定性的（相同環境下輸入相同、輸出就相同），但 `IFillLayer` 用 `RANDOM_UNIFORM`/`RANDOM_NORMAL` 時依 RNG 狀態產生 tensor，不保證決定性。

## 5.6 相容性

- 序列化 engine 預設只保證在**相同作業系統、CPU 架構、GPU 型號與 TensorRT 版本**下正確運作；放寬 TensorRT 版本與 GPU 型號限制請見 Version Compatibility 與 Hardware Compatibility（[[TRT853-DG-Ch06-AdvancedTopics]]）。

## 相關筆記

- [[TRT853-DG-Ch04-ThePythonAPI]]
- [[TRT853-DG-Ch06-AdvancedTopics]]
