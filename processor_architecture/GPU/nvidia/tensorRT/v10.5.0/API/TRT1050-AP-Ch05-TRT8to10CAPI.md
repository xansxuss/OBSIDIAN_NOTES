---
title: TensorRT 10.5.0 API — Ch05 從 TRT 8.x 遷移 C++ API 至 10.x
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/tensorrt-8x-to-10x-c-api.html
author:
published:
created: 2026-11-20
description: TensorRT 8.x → 10.x C++ API 遷移指南：enqueueV3、64 位元 Dims、新增與移除的 API 清單
categorization: AI_system/tensorRT
tags:
  - TensorRT
  - CPP
  - 遷移
  - enqueueV3
  - API
  - GPU推論
---

## 章節概覽

本章說明將 C++ 程式碼從 TensorRT 8.x 遷移至 10.x 的所有必要變更：

- `enqueueV2` → `enqueueV3` 移植（含完整程式碼對比）
- `Dims` 從 `int32_t` 改為 `int64_t`（ABI 破壞性變更）
- 10.x 新增 C++ API 清單
- 移除的 C++ API 與替代方案清單
- 移除的 C++ Plugin 與替代方案

---

## enqueueV2 → enqueueV3 遷移

### 核心差異

| 項目 | TensorRT 8.x | TensorRT 10.x |
|------|-------------|--------------|
| 推論函式 | `enqueueV2(bindings, stream, nullptr)` | `enqueueV3(stream)` |
| I/O 位址設定 | 透過 `bindings` 陣列（index-based） | 先呼叫 `setTensorAddress(name, ptr)` |
| 名稱取得方式 | `getBindingName(i)` | `getIOTensorName(i)` |
| Tensor 數量 | `getNbBindings()` | `getNbIOTensors()` |

> ⚠️ **注意**：10.x 完全移除 bindings 陣列傳入 enqueueV3 的方式，必須在呼叫前先 `setTensorAddress`。

### C++ 程式碼對比

**Before（TensorRT 8.x）**

```cpp
// 建立 RAII buffer 管理物件
samplesCommon::BufferManager buffers(mEngine);

auto context = SampleUniquePtr<nvinfer1::IExecutionContext>(
    mEngine->createExecutionContext());

// ... 準備輸入資料 ...

cudaStream_t stream;
CHECK(cudaStreamCreate(&stream));

buffers.copyInputToDeviceAsync(stream);

// 8.x：透過 bindings 陣列推論
if (!context->enqueueV2(buffers.getDeviceBindings().data(), stream, nullptr))
    return false;

buffers.copyOutputToHostAsync(stream);
CHECK(cudaStreamSynchronize(stream));
CHECK(cudaStreamDestroy(stream));
```

**After（TensorRT 10.x）**

```cpp
// 建立 RAII buffer 管理物件
samplesCommon::BufferManager buffers(mEngine);

auto context = SampleUniquePtr<nvinfer1::IExecutionContext>(
    mEngine->createExecutionContext());

// 10.x：先用名稱設定每個 I/O tensor 位址
for (int32_t i = 0, e = mEngine->getNbIOTensors(); i < e; i++)
{
    auto const name = mEngine->getIOTensorName(i);
    context->setTensorAddress(name, buffers.getDeviceBuffer(name));
}

// ... 準備輸入資料 ...

cudaStream_t stream;
CHECK(cudaStreamCreate(&stream));

buffers.copyInputToDeviceAsync(stream);

// 10.x：不傳 bindings，直接呼叫 enqueueV3
if (!context->enqueueV3(stream))
    return false;

buffers.copyOutputToHostAsync(stream);
CHECK(cudaStreamSynchronize(stream));
CHECK(cudaStreamDestroy(stream));
```

### 遷移步驟摘要

1. 在 `createExecutionContext()` 後加入迴圈：`getNbIOTensors()` + `getIOTensorName(i)` + `setTensorAddress(name, ptr)`
2. 將 `enqueueV2(bindings.data(), stream, nullptr)` 替換為 `enqueueV3(stream)`
3. 移除 `bindings` 相關取得邏輯（`getDeviceBindings()`）

---

## Dims 與 IShapeLayer：64 位元變更

> ⚠️ **ABI 破壞性變更**：直接對 `Dims` 做 bitwise copy 的程式碼必須更新。

| 項目 | 8.x | 10.x |
|------|-----|------|
| `Dims` 內部型別 | `int32_t` | `int64_t` |
| `IShapeLayer` 輸出型別 | `DataType::kINT32` | `DataType::kINT64` |
| 超出 int32 範圍的維度 | 允許（部分情況） | TensorRT 通常會拒絕 |

**如需 32 位元維度**：用 `ICastLayer` 將 `IShapeLayer` 輸出轉回 `DataType::kINT32`。

---

## 10.x 新增 C++ API

### 新增 Enum 值

| Enum | 新增值 |
|------|--------|
| `ActivationType` | `kGELU_ERF`, `kGELU_TANH` |
| `BuilderFlag` | `kREFIT_IDENTICAL`, `kSTRIP_PLAN`, `kWEIGHT_STREAMING`, `kSTRICT_NANS` |
| `Datatype` | `kINT4` |
| `LayerType` | `kPLUGIN_V3` |

### 新增 Type / Interface

| 新增項目 | 說明 |
|---------|------|
| `APILanguage` | 語言標識 |
| `Dims64` | 64 位元維度型別 |
| `ExecutionContextAllocationStrategy` | 執行上下文記憶體分配策略 |
| `IGpuAsyncAllocator` | 非同步 GPU 記憶體分配介面 |
| `IPluginV3` | 新版 Plugin 介面（取代 V2） |
| `IStreamReader` | 串流讀取介面 |
| `IVersionedInterface` | 版本化介面基底 |

### 新增方法（重要項目）

| 類別 | 新增方法 |
|------|---------|
| `IBuilderConfig` | `setMaxNbTactics()`, `getMaxNbTactics()` |
| `ICudaEngine` | `createRefitter()`, `getWeightStreamingBudget()`, `setWeightStreamingBudget()`, `isDebugTensor()` |
| `IExecutionContext` | `setDebugListener()`, `setAllTensorsDebugState()`, `updateDeviceMemorySizeForShapes()`, `setOuputTensorAddress()` |
| `IGpuAllocator` | `allocateAsync()`, `deallocateAsync()` |
| `INetworkDefinition` | `addPluginV3()`, `markDebug()`, `unmarkDebug()` |
| `IPluginRegistry` | `acquirePluginResource()`, `releasePluginResource()`, `getAllCreators()` |
| 全域函式 | `getInferLibBuildVersion()`, `getInferLibMajorVersion()` 等 |

---

## 移除的 C++ API 與替代方案

> ⚠️ 以下 API 在 10.x 已移除，使用會造成編譯或連結錯誤。

### 核心破壞性變更

| 移除的 API | 替代方案 |
|-----------|---------|
| `enqueueV2()` / `enqueue()` / `execute()` | `enqueueV3()` |
| `executeV2()` | `enqueueV3()` |
| `IBuilder::buildEngineWithConfig()` | `IBuilder::buildSerializedNetwork()` |
| 所有 `destroy()` 方法 | `delete ObjectName`（使用 C++ RAII） |
| `IFullyConnectedLayer` | `IMatrixMultiplyLayer` |
| `IRNNv2Layer` | `ILoop` |
| `IGpuAllocator::free()` | `IGpuAllocator::deallocate()` |

### Binding Index → Named Tensor 遷移

| 移除的 Binding API | 替代的 Named API |
|-------------------|----------------|
| `getNbBindings()` | `getNbIOTensors()` |
| `getBindingIndex(name)` | Name-based 方法直接使用名稱 |
| `getBindingName(i)` | `getIOTensorName(i)` |
| `getBindingDataType(i)` | `getTensorDataType(name)` |
| `getBindingDimensions(i)` | `getTensorShape(name)` |
| `getBindingFormat(i)` | `getTensorFormat(name)` |
| `getNbBindings()` | `getNbIOTensors()` |
| `bindingIsInput(i)` | `getTensorIOMode(name)` |
| `getProfileDimensions()` | `getProfileShape()` |

### IExecutionContext 遷移

| 移除 | 替代 |
|------|------|
| `setBindingDimensions(i, dims)` | `setInputShape(name, dims)` |
| `getBindingDimensions(i)` | `getTensorShape(name)` |
| `setInputShapeBinding()` | `setInputTensorAddress()` 或 `setTensorAddress()` |
| `getShapeBinding()` | `getTensorAddress()` 或 `getOutputTensorAddress()` |
| `setOptimizationProfile(i)` | `setOptimizationProfileAsync(i, stream)` |
| `getStrides(i)` | `getTensorStrides(name)` |

### 其他重要移除項目

| 移除項目 | 說明 / 替代 |
|---------|------------|
| `BuilderFlag::kSTRICT_TYPES` | 改用 `kREJECT_EMPTY_ALGORITHMS` + `kDIRECT_IO` + `kPREFER_PRECISION_CONSTRAINTS` |
| `BuilderFlag::kENABLE_TACTIC_HEURISTIC` | Builder optimization level 2 |
| `EngineCapability::kDEFAULT` | `EngineCapability::kSTANDARD` |
| `EngineCapability::kSAFE_DLA` | `EngineCapability::kDLA_STANDALONE` |
| `EngineCapability::kSAFE_GPU` | `EngineCapability::kSAFETY` |
| `IBuilderConfig::getMaxWorkspaceSize()` | `getMemoryPoolLimit(MemoryPoolType::kWORKSPACE)` |
| `IBuilderConfig::setMaxWorkspaceSize()` | `setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, ...)` |
| `ProfilingVerbosity::kVERBOSE` | `ProfilingVerbosity::kDETAILED` |
| `ProfilingVerbosity::kDEFAULT` | `ProfilingVerbosity::kLAYER_NAMES_ONLY` |
| `ResizeMode` | 改用 `InterpolationMode`（別名已移除） |
| `SliceMode` | 改用 `SampleMode`（別名已移除） |
| `NetworkDefinitionCreationFlag::kEXPLICIT_BATCH` | 10.0 已移除，不再需要 |
| `NetworkDefinitionCreationFlag::kEXPLICIT_PRECISION` | 明確精度支援已移除 |
| `INetworkDefinition::addConvolution()` | `addConvolutionNd()` |
| `INetworkDefinition::addPooling()` | `addPoolingNd()` |
| `INetworkDefinition::addPadding()` | `addPaddingNd()` |
| `INetworkDefinition::addFullyConnected()` | `addMatrixMultiply()` |
| `kNV_TENSORRT_VERSION_IMPL` | `NV_TENSORRT_VERSION_INT(major, minor, patch)` 巨集 |
| RNN 相關型別（`RNNDirection`、`RNNGateType` 等） | 全部移除，改用 `ILoop` |
| `PaddingMode::kCAFFE_ROUND_DOWN/UP` | Caffe 支援已移除 |

---

## 移除的 C++ Plugin 與替代方案

| 移除的函式 | 替代方案 |
|-----------|---------|
| `createAnchorGeneratorPlugin()` | `GridAnchorPluginCreator::createPlugin()` |
| `createBatchedNMSPlugin()` | `BatchedNMSPluginCreator::createPlugin()` |
| `createInstanceNormalizationPlugin()` | `InstanceNormalizationPluginCreator::createPlugin()` |
| `createNMSPlugin()` | `NMSPluginCreator::createPlugin()` |
| `createNormalizePlugin()` | `NormalizePluginCreator::createPlugin()` |
| `createPriorBoxPlugin()` | `PriorBoxPluginCreator::createPlugin()` |
| `createRegionPlugin()` | `RegionPluginCreator::createPlugin()` |
| `createReorgPlugin()` | `ReorgPluginCreator::createPlugin()` |
| `createRPNROIPlugin()` | `RPROIPluginCreator::createPlugin()` |
| `createSplitPlugin()` | `INetworkDefinition::addSlice()` |

> **統一模式**：所有 Plugin 創建改用 Creator 類別的 `createPlugin()` 方法，遵循 Plugin Registry 模式。

---

## 相關筆記

- [[TRT1050-AP-Ch04-TRT8to10PythonAPI]] — Python API 遷移（enqueueV3、named tensor）
- [[TRT1050-AP-Ch03-MigrationGuide]] — 遷移路徑總覽
- [[TRT1050-AP-Ch01-CAPI]] — C++ API 完整參考
- [[TRT1050-PF-Ch04-Optimization]] — Multi-Streaming 與 CUDA Graph 最佳化
