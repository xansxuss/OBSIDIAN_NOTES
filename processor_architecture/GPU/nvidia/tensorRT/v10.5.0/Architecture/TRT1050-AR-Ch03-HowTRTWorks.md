---
title: TRT1050 Architecture Ch03 - How TensorRT Works
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/how-trt-works.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT 內部運作：物件生命週期、錯誤處理與 Logger、記憶體管理（Build/Runtime）、執行緒安全、決定性、Runtime 選項與相容性。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/Architecture
tags:
  - TensorRT
  - tensorRT
  - architecture
  - nvidia
  - GPU
  - v10-5-0
  - memory
  - threading
  - determinism
  - runtime
---

# TRT 10.x.x Architecture Ch03 — How TensorRT Works

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/how-trt-works.html>
- 相關：[[TRT1050-AR-Ch01-ArchitectureOverview]]、[[TRT1050-AR-Ch02-Capabilities]]

---

## 物件生命週期

- TensorRT 採**工廠模式**：工廠物件的生命週期必須涵蓋其建立的物件
- **重要例外**：Builder 建立 engine 後，可立即銷毀 Builder、NetworkDefinition、Parser 與 BuilderConfig，engine 仍可繼續使用

---

## 錯誤處理與 Logger

- 建立 Builder、Runtime、Refitter 等頂層介面時，必須提供 **Logger** 實作
- Logger 用於診斷與資訊訊息，可設定 verbosity level
- Logger 生命週期必須涵蓋整個介面使用期間
- Logger 實作必須為**執行緒安全**（TensorRT 內部會使用 worker thread）
- 主要錯誤處理介面：**ErrorRecorder**（可附加到 API 物件接收錯誤）
  - ErrorRecorder 會傳遞給子物件（如從 Engine 建立的 ExecutionContext）
  - 若無 ErrorRecorder，錯誤透過 Logger 發出
- CUDA 錯誤通常是**非同步的**，可能在不同 ExecutionContext 中觀察到

---

## 記憶體管理

### Build Phase 記憶體

- Builder 在最佳化期間為各層實作分配 **device memory**（用於計時）
- 透過 BuilderConfig 的 **memory pool limits** 控制最大臨時記憶體（預設=全部 GPU 記憶體）
- 若記憶體不足導致某些 kernel 無法測試，Builder 會在 log 中提示
- Build 階段通常有**至少兩份權重副本**在 host memory（原始網路 + engine 建構中的副本）

### Runtime Phase 記憶體

**Engine 記憶體：**
- 反序列化時分配 device memory 儲存模型權重
- 序列化 engine 大小約等於權重所需的 device memory
- 透過 `ICudaEngine::getEngineStat()` 查詢詳細統計（`kTOTAL_WEIGHTS_SIZE`、`kSTRIPPED_WEIGHTS_SIZE`）

**ExecutionContext 記憶體（兩種）：**
1. **Persistent memory**：某些層實作需要（如 edge mask），隨 Context 生命週期存在
2. **Enqueue memory**：中間結果（activation）+ 臨時 scratch memory
   - TensorRT 優化：非重疊 lifetime 的 activation tensor 共用記憶體區塊
   - 也允許 scratch tensor 佔用未使用的 activation 記憶體
   - 範圍：`[total activation, total activation + max scratch]`

**進階用法：**
- 可用 `ICudaEngine::createExecutionContextWithoutDeviceMemory()` 建立不含 enqueue memory 的 Context，自行管理記憶體（適合多 Context 共享）
- 可實作 `IGpuAllocator` 介面自行管理所有 GPU 記憶體

**CUDA Lazy Loading：**
- 環境變數 `CUDA_MODULE_LOADING=LAZY` 可大幅降低 GPU 記憶體峰值與初始化時間（< 1% 效能影響）

**L2 Persistent Cache（Ampere+）：**
- 透過 `context->setPersistentCacheLimit()` 設定每個 ExecutionContext 的 L2 快取保留量
- 可減少 DRAM 流量與功耗；所有 Context 合計不超過 `cudaDeviceProp::persistingL2CacheMaxSize`

---

## 執行緒安全

- TensorRT 物件**一般不是執行緒安全的**，不同執行緒存取同一物件需序列化
- 預期的並行模型：**不同執行緒使用不同 ExecutionContext**（同一 Context 在多執行緒中使用是未定義行為）

以下操作**執行緒安全**：
- 對 Runtime 或 Engine 的非修改操作
- 從 TensorRT Runtime 反序列化 engine
- 從 Engine 建立 ExecutionContext
- 註冊/取消註冊 plugin

> 多 Builder 在不同執行緒中使用沒有安全問題，但使用同一 GPU 時計時互相干擾，影響最佳化品質；使用不同 GPU 則無此問題

---

## 決定性（Determinism）

- Builder 使用計時選擇最快 kernel，計時雜訊可能導致每次 build 選擇不同實作
- 不同實作的浮點運算順序不同，輸出有微小差異（FP16 vs FP32 差異較大）
- **Editable Timing Cache** 可強制 Builder 選擇特定實作，確保每次 build 一致
- Engine 建立後（除 IFillLayer 與 IScatterLayer 外），相同輸入在相同 Runtime 環境下輸出**決定性**
- **IFillLayer**：使用 `RANDOM_UNIFORM`/`RANDOM_NORMAL` 時不保證決定性（依 RNG 狀態）
  - `BuilderFlag::kDISTRIBUTIVE_INDEPENDENCE` 可在某些限制下消除差異（但不支援多 profile、可能有效能損失）
- **IScatterLayer**：索引有重複時 `kELEMENT`/`kND` 模式不保證決定性

---

## Runtime 選項

| 函式庫 | 說明 |
|--------|------|
| `libnvinfer.so` | **預設 Runtime**：完整功能 |
| `libnvinfer_lean.so` | **Lean Runtime**：較小，只含執行 version-compatible engine 所需程式碼；部分 operator 實作不支援；需 build 時啟用 version compatibility |
| `libnvinfer_dispatch.so` | **Dispatch Runtime**：小型 shim 函式庫，可動態載入 Lean Runtime 並轉發呼叫；支援載入舊版 Lean Runtime 以實現向後相容 |

Python 對應套件：`tensorrt`（預設）、`tensorrt_lean`、`tensorrt_dispatch`

> 完整功能：Default ⊃ Lean ⊃ Dispatch

---

## 相容性

預設情況下，序列化 engine 只保證在**相同 OS、CPU 架構、GPU 型號、TensorRT 版本**下正確執行。

- 放寬 TensorRT 版本限制：Version Compatibility（詳見 [[TRT1050-IL-Ch05-VersionCompatibility]]）
- 放寬 GPU 型號限制：Hardware Compatibility
