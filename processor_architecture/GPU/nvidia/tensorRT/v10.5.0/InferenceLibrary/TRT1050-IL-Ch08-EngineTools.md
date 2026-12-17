---
title: TensorRT Engine Inspector、Optimizer Callbacks 與 Debug Tensors
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/engine-tools.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT Engine 偵錯工具：IEngineInspector 層資訊查詢、IProgressMonitor 建構進度監控、Preview Features、Debug Tensors 中間值擷取。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - EngineInspector
  - DebugTensors
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT Engine Inspector、Optimizer Callbacks 與 Debug Tensors

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/engine-tools.html>

## Engine Inspector（IEngineInspector）

用於查閱 TRT engine 內部層資訊：層名稱、維度、精度、格式、tactic index、層參數。

```cpp
auto inspector = std::unique_ptr<IEngineInspector>(engine->createEngineInspector());
inspector->setExecutionContext(context);  // 可選：設定後可顯示動態形狀的具體資訊

// 輸出格式：kJSON 或 kONELINE
std::cout << inspector->getLayerInformation(0, LayerInformationFormat::kJSON);
std::cout << inspector->getEngineInformation(LayerInformationFormat::kJSON);
```

**ProfilingVerbosity 設定（建構期）**：

| 設定 | 輸出內容 |
|------|---------|
| `kLAYER_NAMES_ONLY`（預設） | 僅層名稱 |
| `kDETAILED` | 完整層資訊（維度、精度、格式、tactic） |
| `kNONE` | 不輸出 |

> 動態形狀的 engine：未設定 context 時動態維度顯示為 `-1`，tensor 格式不顯示。  
> trtexec 旗標：`--profilingVerbosity`、`--dumpLayerInfo`、`--exportLayerInfo`

**Nsight Deep Learning Designer 視覺化**：
使用 `--exportLayerInfo` 匯出 `.trt.json`，於 Nsight DL Designer 開啟可視覺化計算圖。

## Optimizer Callbacks（建構進度監控）

監控 TRT 建構進度，適合互動式應用程式顯示進度回饋。

```cpp
// 實作 IProgressMonitor 介面
builderConfig->setProgressMonitor(&monitor);

// 介面方法：
// phaseStart(name, parentPhase, nbSteps)  — 新 phase 開始
// stepComplete(phaseVerbose, step)         — 每步完成；return false 可提前終止建構
// phaseFinish(phaseVerbose)               — phase 結束
```

## Preview Features（預覽功能）

新功能的漸進式引入機制，1-2 個版本後正式整合或移除。

**命名規則**：`<FEATURE_NAME>_XXYY`（XX = major，YY = minor，各兩位數）

```cpp
builderConfig->setPreviewFeature(PreviewFeature::xxx, true);
builderConfig->getPreviewFeature(PreviewFeature::xxx);
```

## Debug Tensors（中間值偵錯）

允許在 inference 執行時擷取中間 tensor 值，與「標記所有 tensor 為輸出」的差異：

| 特性 | markOutput | Debug Tensors |
|------|-----------|---------------|
| 需預先配置記憶體 | ✅ | ❌ |
| 可動態開關 | ❌ | ✅ |
| 效能影響 | 較大 | 關閉時最小 |
| Loop 中多次寫入 | — | 每次都觸發 |

### 建構期：標記 Debug Tensor

```cpp
// 方法 A：標記所有 unfused tensors（不阻礙 fusion 最佳化）
networkDefinition->markUnfusedTensorsAsDebugTensors();

// 方法 B：標記特定 tensor（可能阻礙 fusion）
networkDefinition->markDebug(&tensor);
```

### 執行期：定義 DebugListener

```cpp
class MyDebugListener : public IDebugListener {
    void processDebugTensor(
        void const* addr,       // 緩衝區指標
        TensorLocation location, // unfused 為 kHOST
        DataType type,
        Dims const& shape,
        char const* name,
        cudaStream_t stream     // 需用 stream 同步讀取
    ) override { ... }
};

executionContext->setDebugListener(&myListener);

// 執行前設定要監聽的 tensor
executionContext->setTensorDebugState(tensorName, true);
executionContext->setUnfusedTensorsDebugState(true);
executionContext->setAllTensorsDebugState(false);  // 全部關閉
```

> 資料以 Linear 格式儲存；4-bit 型別（kINT4）兩個元素打包成一個 byte。  
> trtexec 旗標：可設定 debug tensors 並以 NumPy / string / raw 格式輸出。

## 相關參考

- [[TRT1050-IL-Ch01-CAPIDocs]] — C++ API 推論執行流程
- [[TRT1050-PF-Ch07-AccuracyBuilder]] — Polygraphy 精度驗證
