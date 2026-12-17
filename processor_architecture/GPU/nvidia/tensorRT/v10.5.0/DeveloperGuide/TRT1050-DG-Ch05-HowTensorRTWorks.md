---
title: TensorRT 10.5.0 Developer Guide Ch05 - How TensorRT Works
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#work
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 5 章：物件生命週期、錯誤處理、記憶體、執行緒、決定性、runtime 選項與相容性。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/DeveloperGuide
tags:
  - TensorRT
  - tensorRT
  - nvidia
  - GPU
  - inference
  - v10-5-0
  - developer-guide
---

# 5. How TensorRT Works

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#work>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

說明 TensorRT 的內部運作：物件生命週期、錯誤處理、記憶體、執行緒、決定性、runtime 選項與相容性。

## 5.1 物件生命週期

- API 以類別為基礎，有些類別是其他類別的工廠；使用者擁有的物件，工廠物件的壽命必須涵蓋它所建立物件的壽命。例如 `NetworkDefinition`、`BuilderConfig` 由 `Builder` 建立，應先於 `Builder` 銷毀。
- 例外：由 builder 建出 engine 之後，可以銷毀 builder、network、parser、build config，繼續使用 engine。

## 5.2 錯誤處理與記錄

- 建立最上層介面（builder、runtime、refitter）時必須提供 `Logger` 實作，用於診斷與資訊訊息，詳細程度可調。
  - logger 的壽命必須涵蓋應用程式中所有使用該介面的期間。
  - 實作必須是**執行緒安全**的，因為 TensorRT 內部可能使用工作執行緒。
  - 對某物件的 API 呼叫會使用其最上層介面所關聯的 logger（例如 `enqueueV3()` 使用建立該 engine 的 runtime 的 logger）。
- 主要的錯誤處理機制是 `ErrorRecorder` 介面：
  - 可附加到 API 物件以接收其錯誤；物件建立出的其他物件會繼承同一個 recorder（例如附在 engine 上，之後建的 context 也用它；再替 context 附新的 recorder，則只收該 context 的錯誤）。
  - 產生錯誤但找不到 recorder 時，會透過關聯的 logger 輸出。
- CUDA 錯誤通常是非同步的：在同一個 CUDA context 內非同步執行多個推論或 stream 時，GPU 的非同步錯誤可能在「不是產生它的」execution context 被觀察到。

## 5.3 記憶體

TensorRT 會用到相當多的裝置記憶體（device memory，GPU 可直接存取），而它常是受限資源，所以要了解用法。

### 5.3.1 Build 階段

- build 時要配置裝置記憶體替各 layer 實作計時，有些實作（尤其是大 tensor）需要大量暫存記憶體，可用 builder config 的 memory pool 上限控制。workspace 預設是裝置 global memory 的全部大小，必要時限制；若有可用 kernel 因 workspace 不足而無法執行，builder 會輸出記錄訊息。
- 即使 workspace 很小，計時仍需要輸入、輸出與權重的 buffer。TensorRT 對作業系統回報記憶體不足（out-of-memory）有容錯；但某些平台上 OS 先給了記憶體、事後 OOM killer 才發現系統記憶體不足而殺掉 TensorRT，遇到時請先盡量釋放系統記憶體再重試。
- build 階段主機記憶體中通常至少有兩份權重：原始網路的，以及 build 時納入 engine 的；融合權重（例如卷積 + batch normalization）時還會產生額外的暫存權重 tensor。

### 5.3.2 Runtime 階段

- 主機記憶體用量相對少，但裝置記憶體可能很多。
- engine 在還原時配置裝置記憶體存放權重；序列化 engine 幾乎含全部權重，所以它的大小約等於權重所需的裝置記憶體。
- 每個 `ExecutionContext` 用兩種裝置記憶體：
  1. **持久記憶體（persistent）**：有些 layer 實作需要（例如某些卷積用 edge mask），大小與輸入形狀有關，各 context 不能像權重那樣共用；在建立 context 時配置、生命週期與 context 相同。
  2. **Enqueue 記憶體**：存放處理網路時的中間結果，包含 activation tensor（activation memory）與 layer 實作的暫存空間（scratch memory，上限由 `IBuilderConfig::setMemoryPoolLimit()` 控制）。TensorRT 以兩種方式最佳化：讓生命週期不重疊的 activation 共用同一塊記憶體；在可行時讓暫存 tensor 佔用閒置的 activation 記憶體。因此 enqueue 記憶體需求介於「activation 總量」與「activation 總量 + 最大 scratch」之間。
- 可用 `ICudaEngine::createExecutionContextWithoutDeviceMemory()` 建立不含 enqueue 記憶體的 context，並在執行網路期間自行提供，讓不同時執行的多個 context 共用，或在沒有推論時挪作他用；所需大小由 `ICudaEngine::getDeviceMemorySizeV2()` 回傳。
- builder 在 `kINFO` 等級會輸出持久記憶體與 scratch 的用量，記錄大致如下：

```text
[I] [TRT] Total Host Persistent Memory: 106528
[I] [TRT] Total Device Persistent Memory: 29785600
[I] [TRT] Max Scratch Memory: 9970688
```

- 預設 TensorRT 直接向 CUDA 配置裝置記憶體；也可在 builder 或 runtime 附加自己的 `IGpuAllocator` 實作，自行管理，適合想掌控全部 GPU 記憶體、再分配給 TensorRT 的應用。
- cuDNN、cuBLAS 可能佔用大量裝置記憶體；可用 builder config 的 `TacticSources` 控制推論是否使用。有些 plugin 需要這些函式庫，排除後網路可能無法編譯；設定了適當的 tactic source 後，`cudnnContext` / `cublasContext` 會透過 `IPluginV2Ext::attachToContext()` 傳給 plugin。
- CUDA 基礎設施與 TensorRT 的裝置程式碼也會佔用裝置記憶體，大小隨平台、裝置、TensorRT 版本而異；可用 `cudaGetMemInfo` 取得裝置記憶體總量。
- TensorRT 會在 builder 與 runtime 的關鍵操作前後量測記憶體用量，輸出到資訊 logger，例如：

```text
[MemUsageChange] Init CUDA: CPU +535, GPU +0, now: CPU 547, GPU 1293 (MiB)
```

  意思是 CUDA 初始化後記憶體增加量（CPU +535 MiB、GPU +0），`now:` 之後是初始化後的 CPU / GPU 記憶體快照。
- 注意：多租戶（multi-tenant）情境下，`cudaGetMemInfo` 與 TensorRT 回報的用量，容易因為其他程序或執行緒同時配置 / 釋放而有競態；統一記憶體（unified memory）裝置上 CUDA 不控管記憶體，`cudaGetMemInfo` 的結果也可能不準。

### CUDA Lazy Loading

- CUDA 功能，可大幅降低 TensorRT 的 GPU 與主機記憶體峰值用量、加快初始化，對效能影響可忽略（< 1%），效果視模型、軟體堆疊、GPU 平台而定。
- 啟用方式：設定環境變數 `CUDA_MODULE_LOADING=LAZY`。

### 5.3.4 L2 持久快取管理

- Ampere 之後的架構支援 L2 cache persistence：被選為逐出目標時，可優先保留指定的 cache line。TensorRT 可用來保留 cache 的 activation，減少 DRAM 流量與耗電。
- 以 execution context 為單位配置，用 context 的 `setPersistentCacheLimit` 啟用；所有 context（及其他使用此功能的元件）的總量不可超過 `cudaDeviceProp::persistingL2CacheMaxSize`。

## 5.4 執行緒

- TensorRT 物件**一般不是執行緒安全**的，使用者須自行序列化不同執行緒對同一物件的存取。
- 預期的並行模型：不同執行緒操作不同的 execution context；context 保存執行中的網路狀態（activation 值等），多執行緒同時用同一個 context 會造成未定義行為。
- 下列操作是執行緒安全的：對 runtime 或 engine 的非修改操作、由 runtime 還原 engine、由 engine 建立 execution context、註冊與取消註冊 plugin。
- 多個 builder 在不同執行緒使用沒有安全問題，但 builder 以計時挑選最快的 kernel，多個 builder 共用同一張 GPU 會干擾計時，影響建出最佳 engine；用不同 GPU 建置則沒有這問題。

## 5.5 決定性（Determinism）

- builder 以計時挑最快的 kernel，計時會受雜訊影響（GPU 上其他工作、GPU 時脈波動等），所以連續兩次 build 不一定選到同樣的實作。
- 不同實作的浮點運算順序不同，輸出會有微小差異，通常影響很小；但若設定成多種精度間調校，FP16 與 FP32 kernel 的差異可能較明顯，特別是網路沒有良好正規化或對數值漂移敏感時。
- 其他會造成 kernel 選擇不同的因素：不同輸入大小（如 batch size），或 input profile 的最佳化點不同（見 [[TRT1050-DG-Ch09-WorkingWithDynamicShapes]]）。
- 可用 `AlgorithmSelector` 介面強制 builder 對某 layer 選特定實作，確保每次 build 選同樣的 kernel；見 Algorithm Selection and Reproducible Builds。
- engine 建好後，除了 `IFillLayer` 與 `IScatterLayer`，行為都是決定性的：相同執行環境下輸入相同、輸出就相同。
  - `IFillLayer`：用 `RANDOM_UNIFORM` 或 `RANDOM_NORMAL` 時，每次呼叫會依亂數產生器（RNG）狀態產生 tensor 並更新狀態，狀態保存在各 execution context，因此不保證決定性。
  - `IScatterLayer`：輸入 `indices` 有重複項目時，`ScatterMode::kELEMENT` 與 `kND` 模式不保證決定性，且會任意選擇 `updates` 中的其中一個值。

## 5.6 Runtime 選項

C++ 應用要執行 TensorRT engine，需連結下列其中一個函式庫：

| 函式庫 | 說明 |
|--------|------|
| 預設 runtime（`libnvinfer.so/.dll`） | 主函式庫，功能最完整 |
| lean runtime（`libnvinfer_lean.so/.dll`） | 比預設小很多，只含執行「版本相容 engine」所需的程式碼；有限制，主要是不能 refit 或序列化 engine |
| dispatch runtime（`libnvinfer_dispatch.so/.dll`） | 小型 shim 函式庫，可載入 lean runtime 並轉送呼叫；可載入舊版 lean runtime，搭配 builder 的設定，讓新版 TensorRT 相容舊 plan 檔。與手動載入 lean runtime 幾乎相同，但會檢查 lean runtime 是否實作該 API，並盡可能做參數對應以支援 API 變動 |

- lean runtime 的運算子實作比預設 runtime 少；因為實作在 build 時就選定，必須啟用 version compatibility 來指定 engine 是為 lean runtime 建的，速度可能略慢於為預設 runtime 建的 engine。
- 包含關係：lean 含 dispatch 的全部功能，預設含 lean 的全部功能。
- Python 對應套件：`tensorrt`（預設）、`tensorrt_lean`、`tensorrt_dispatch`；依需求 import 其中一個。

## 5.7 相容性

- 序列化 engine 預設只保證在**相同的作業系統、CPU 架構、GPU 型號與 TensorRT 版本**下正確運作；要放寬 TensorRT 版本與 GPU 型號的限制，請看 Version Compatibility 與 Hardware Compatibility（見 [[TRT1050-DG-Ch06-AdvancedTopics]]）。

---
上一篇：[[TRT1050-DG-Ch04-ThePythonAPI]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch06-AdvancedTopics]]
