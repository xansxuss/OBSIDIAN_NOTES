---
title: TensorRT Engine Refitting（權重更新）
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/refitting-engines.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT Engine 無需重建即可更新權重：Refit 基本流程、Weight Stripping（瘦身 plan）、ONNX 自動 Refit、Fine-Grained Refit。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - Refitting
  - WeightStripping
  - ONNX
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT Engine Refitting（權重更新）

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/refitting-engines.html>
- **Refitting**：不重新建構 Engine，直接替換權重——適合微調或 A/B 測試場景

## 基本 Refit 流程

### 1. 建構時啟用 Refit

```cpp
config->setFlag(BuilderFlag::kREFIT);
builder->buildSerializedNetwork(network, config);
```

### 2. 建立 Refitter 並更新權重

```cpp
IRefitter* refitter = createInferRefitter(*engine, gLogger);

// 更新指定名稱的權重（host 記憶體）
Weights newWeights = ...;
refitter->setNamedWeights("Conv Layer Kernel Weight", newWeights);

// GPU 記憶體權重
refitter->setNamedWeights("Conv Layer Bias Weight", newBiasWeights, TensorLocation::kDEVICE);
```

> 用 `INetworkDefinition::setWeightsName()` 在建構期自訂名稱；ONNX parser 自動對應 ONNX 中的名稱。

### 3. 查詢缺少的權重

```cpp
int32_t n = refitter->getMissingWeights(0, nullptr);
std::vector<const char*> weightsNames(n);
refitter->getMissingWeights(n, weightsNames.data());

for (int32_t i = 0; i < n; ++i)
    refitter->setNamedWeights(weightsNames[i], Weights{...});
```

### 4. 執行 Refit

```cpp
bool success = refitter->refitCudaEngine();       // 同步
// 或
refitter->refitCudaEngineAsync(stream);            // 非同步

delete refitter;  // refit 完成後刪除
```

> Refit 後，原有的 `IExecutionContext` 仍可繼續使用。  
> `unsetNamedWeights()` 可取消先前設定，安全釋放權重記憶體。

## Weight Stripping（瘦身 Plan）

**目的**：縮小 plan 檔案大小（移除不影響最佳化的常數權重），發布時只需分發瘦身 plan + 原始模型。

### Builder Flags

| Flag | 說明 |
|------|------|
| `kSTRIP_PLAN` | 移除可 refit 的權重，縮小 plan 大小 |
| `kREFIT_IDENTICAL` | 假設 refit 時權重與建構時完全相同（預設配套） |
| `kREFIT` | 允許 refit 任意權重（較一般，彈性較高） |

```cpp
config->setFlag(BuilderFlag::kSTRIP_PLAN);
config->setFlag(BuilderFlag::kREFIT_IDENTICAL);
builder->buildSerializedNetwork(network, config);
```

### 客戶端首次啟動流程

```cpp
// 取得所有缺失權重並補回
int32_t n = refitter->getAllWeights(0, nullptr);
// setNamedWeights x n ...
refitter->refitCudaEngine();

// 重新序列化包含完整權重的 plan（移除 kEXCLUDE_WEIGHTS flag）
auto serConfig = cudaEngine->createSerializationConfig();
// serializationFlag &= ~kEXCLUDE_WEIGHTS
cudaEngine->serializeWithConfig(*serConfig);
```

> 若要讓重新序列化的 engine 仍可 refit，需加入 `kINCLUDE_REFIT` flag。

## 直接從 ONNX 自動 Refit

```cpp
IRefitter* refitter = createInferRefitter(*engine, gLogger);
IParserRefitter* parserRefitter = createParserRefitter(*refitter, gLogger);

bool result = parserRefitter->refitFromFile("path_to_onnx_model");
// ONNX 必須與建構 weight-stripped engine 時一致
refitter->refitCudaEngine();
```

## Weight Stripping + Lean Runtime（最小化發布包）

組合使用可將發布包減至：**瘦身 plan（無權重）+ ~40 MiB lean runtime**（模型權重已存在客戶端）：

```cpp
builderConfig.setFlag(BuilderFlag::kVERSION_COMPATIBLE);
builderConfig.setFlag(BuilderFlag::kEXCLUDE_LEAN_RUNTIME);
builderConfig.setFlag(BuilderFlag::kSTRIP_PLAN);
IHostMemory* plan = builder->buildSerializedNetwork(network, config);
```

```cpp
// 客戶端載入
runtime->loadRuntime("lean_runtime_path");
```

## Fine-Grained Refit（精細粒度 Refit）

**問題**：`kREFIT` 標記所有權重可 refit，會阻礙 Conv-GELU fusion 等最佳化。  
**解法**：只標記需要更新的特定權重。

```cpp
// 建構期標記指定權重
network->setWeightsName(Weights(weights), "conv1_filter");
network->markWeightsRefittable("conv1_filter");
assert(network->areWeightsMarkedRefittable("conv1_filter"));

// Builder Flag
config->setFlag(BuilderFlag::kREFIT_INDIVIDUAL);
builder->buildSerializedNetwork(network, config);
```

搭配 Weight Stripping：

```cpp
config->setFlag(BuilderFlag::kSTRIP_PLAN);
config->setFlag(BuilderFlag::kREFIT_INDIVIDUAL);
```

## 相關參考

- [[TRT1050-IL-Ch04-VersionCompatibility]] — Lean Runtime 說明
- [[TRT1050-AR-Ch02-Capabilities]] — Refitting 能力概覽
