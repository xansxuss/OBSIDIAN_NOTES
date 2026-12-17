---
title: TensorRT C++ API 使用指南
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/c-api-docs.html
author: NVIDIA Corporation
published: 
created: 2026-11-20
description: TensorRT C++ API 完整使用流程：建立 Builder、解析 ONNX、建構 Engine、推論執行。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - tensorRT
  - CppAPI
  - ONNX
  - nvidia
  - GPU
  - v10-5-0
  - InferenceLibrary
---

# TensorRT C++ API 使用指南

- 官方文件：<https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/c-api-docs.html>
- 標頭：`NvInfer.h`，命名空間 `nvinfer1`
- 介面類別以 `I` 開頭（如 `ILogger`、`IBuilder`）
- CUDA context：TensorRT 首次呼叫 CUDA 時自動建立；建議應用程式自行預先建立

## Build Phase（建構階段）

### 1. 建立 Logger

```cpp
class Logger : public ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cout << msg << std::endl;
    }
} logger;
```

### 2. 建立 Builder

```cpp
IBuilder* builder = createInferBuilder(logger);
```

### 3. 建立 NetworkDefinition

```cpp
// 強型別網路：加入 kSTRONGLY_TYPED flag
INetworkDefinition* network = builder->createNetworkV2(flag);
```

### 4a. 從 ONNX 匯入模型（推薦）

```cpp
#include "NvOnnxParser.h"
using namespace nvonnxparser;

IParser* parser = createParser(*network, logger);
parser->parseFromFile(modelFile, static_cast<int32_t>(ILogger::Severity::kWARNING));
// 錯誤處理
for (int32_t i = 0; i < parser->getNbErrors(); ++i)
    std::cout << parser->getError(i)->desc() << std::endl;
```

> ⚠️ Parser 擁有模型權重的記憶體，Builder 執行完成前不能刪除 Parser。

### 4b. 從 ONNX 匯入並覆蓋自訂權重

```cpp
parser->loadModelProto(modelData, modelSize);
parser->loadInitializer(name, data, dataSize);  // 可多次呼叫
parser->parseModelProto();
```

### 4c. 程式化手動建構網路

以 MNIST 範例為例：

```cpp
// Input → Convolution → Pooling → Shuffle → MatrixMultiply → ElementWise(bias) → ReLU → SoftMax
auto data   = network->addInput(INPUT_BLOB_NAME, datatype, Dims4{1,1,H,W});
auto conv1  = network->addConvolution(*data->getOutput(0), 20, DimsHW{5,5}, filter, bias);
auto pool1  = network->addPooling(*conv1->getOutput(0), PoolingType::kMAX, DimsHW{2,2});
// ... (Shuffle → MM → biasAdd → ReLU → SoftMax)
network->markOutput(*prob->getOutput(0));
```

> 注意：傳給 TensorRT layer 的權重存放於 host 記憶體。

### 5. 建立 BuilderConfig 並生成 Engine

```cpp
IBuilderConfig* config = builder->createBuilderConfig();
config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1U << 20);        // workspace 上限
config->setMemoryPoolLimit(MemoryPoolType::kTACTIC_SHARED_MEMORY, 48<<10); // shared memory 上限

IHostMemory* serializedModel = builder->buildSerializedNetwork(*network, *config);

// Builder 完成後可安全刪除
delete parser; delete network; delete config; delete builder;
// 儲存至磁碟後刪除序列化緩衝區
delete serializedModel;
```

> ⚠️ 序列化 engine 不可跨平台、跨 GPU 型號移植。

## Runtime Phase（推論階段）

### 1. 反序列化 Engine

**方法 A：直接讀入記憶體（小模型適用）**

```cpp
IRuntime* runtime = createInferRuntime(logger);
std::vector<char> modelData = readModelFromFile("model.plan");
ICudaEngine* engine = runtime->deserializeCudaEngine(modelData.data(), modelData.size());
```

**方法 B：IStreamReaderV2（大模型 / Weight Streaming 適用）**

```cpp
class MyStreamReaderV2 : public IStreamReaderV2 { /* 自訂實作 */ };
MyStreamReaderV2 readerV2("model.plan");
ICudaEngine* engine = runtime->deserializeCudaEngine(readerV2);
```

> IStreamReaderV2 支援 host/device 指標讀取、分塊讀取，可顯著降低 CPU 記憶體峰值，適合 GPUDirect 或 Weight Streaming 情境。

### 2. 建立 ExecutionContext 並執行推論

```cpp
IExecutionContext* context = engine->createExecutionContext();
// 一個 engine 可建多個 context，支援多路重疊推論

// 設定 I/O 緩衝區位址
context->setTensorAddress(INPUT_NAME,  inputBuffer);
context->setTensorAddress(OUTPUT_NAME, outputBuffer);

// 動態形狀：需額外設定輸入形狀
context->setInputShape(INPUT_NAME, inputDims);

// 非同步推論（依網路結構可能退化為同步）
context->enqueueV3(stream);
// cudaMemcpyAsync → enqueueV3 → cudaMemcpyAsync
// 以 CUDA event 或 stream sync 等待完成
```

> 導致同步執行的特性：Data-dependent shapes、DLA、loops、同步 plugin。

## 相關參考

- [[TRT1050-IL-Ch03-AdvancedFeatures]] — 強型別、精度控制、DLA、自訂 Plugin
- [[TRT1050-IL-Ch10-WeightStreaming]] — Weight Streaming 詳細說明
- [[TRT1050-IL-Ch12-QuantizedTypes]] — INT8/FP8/FP4 量化工作流
- [[TRT1050-AR-Ch02-Capabilities]] — Build/Runtime 兩階段架構概覽
