---
title: TensorRT 8.5.3 Developer Guide Ch03 - The C++ API
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第3章：以ONNX模型為例的C++ API流程，含Logger/Builder/network/engine建置與enqueueV2推論。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - developer-guide
  - v8-5-3
  - cpp
  - nvidia
---

# Ch03 The C++ API

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。

相關筆記：[[tensorRT]]、[[trtexec_help]]

## 本章重點

以「手上有一個 ONNX 模型」為前提，示範 C++ API 完整流程：**Build（建 engine）→ 還原 plan → 推論**，對應範例 `sampleOnnxMNIST`。標頭檔 `NvInfer.h`，命名空間 `nvinfer1`，介面類別以 `I` 開頭（`ILogger`、`IBuilder` 等）。

```cpp
#include "NvInfer.h"
using namespace nvinfer1;
```

## 3.1 Build 階段

### Logger 與 Builder

```cpp
class Logger : public ILogger
{
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)   // 只處理 warning 及更嚴重訊息
            std::cout << msg << std::endl;
    }
} logger;

IBuilder* builder = createInferBuilder(logger);
```

### 3.1.1 建立 network definition

- 用 ONNX parser 匯入模型時必須設定 `kEXPLICIT_BATCH`（TensorRT 8.x 標準做法，implicit batch 已棄用）。

```cpp
uint32_t flag = 1U << static_cast<uint32_t>(
    NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
INetworkDefinition* network = builder->createNetworkV2(flag);
```

### 3.1.2 用 ONNX parser 匯入模型

```cpp
#include "NvOnnxParser.h"
using namespace nvonnxparser;

IParser* parser = createParser(*network, logger);
parser->parseFromFile(modelFile, static_cast<int32_t>(ILogger::Severity::kWARNING));
for (int32_t i = 0; i < parser->getNbErrors(); ++i)
    std::cout << parser->getError(i)->desc() << std::endl;
```

- ⚠️ network definition 只持有權重指標，builder 跑完才複製進 engine；**在 builder 跑完之前不可刪除 parser**。

### 3.1.3 建立 engine

```cpp
IBuilderConfig* config = builder->createBuilderConfig();
config->setMaxWorkspaceSize(1U << 20);   // workspace 上限：1 MiB（8.5 用 setMaxWorkspaceSize，10.x 起改用 MemoryPoolLimit）

IHostMemory* serializedModel = builder->buildSerializedNetwork(*network, *config);

delete parser;
delete network;
delete config;
delete builder;
// 接著把 serializedModel 存檔，存完再 delete serializedModel
```

- workspace 上限限制單一 layer 可用暫存空間；預設為裝置全部 global memory。
- ⚠️ 序列化的 engine **不能跨平台**，且綁定建置時的 GPU 型號。

## 3.2 還原 plan（Deserialize）

```cpp
IRuntime* runtime = createInferRuntime(logger);
ICudaEngine* engine = runtime->deserializeCudaEngine(modelData, modelSize);
```

## 3.3 執行推論

```cpp
IExecutionContext* context = engine->createExecutionContext();
```

- 一個 engine 可建立多個 context；動態形狀時每個 optimization profile 只能有一個 context。
- TRT 8.5 用 **binding index** 為基礎的 API（`setTensorAddress`/`enqueueV3` 是 8.6+/10.x 才有的新式名稱 API）：

```cpp
int32_t inputIndex = engine->getBindingIndex(INPUT_NAME);
int32_t outputIndex = engine->getBindingIndex(OUTPUT_NAME);
void* buffers[2] = { inputBuffer, outputBuffer };

context->setBindingDimensions(inputIndex, inputDims);   // 僅動態形狀需要
context->enqueueV2(buffers, stream, nullptr);            // 在 CUDA stream 上啟動推論
```

- 可能造成同步行為的情況：資料相依的形狀、使用 DLA、loop、同步的 plugin。
- 通常在 kernel 前後用 `cudaMemcpyAsync()` 排入資料搬移；確認完成用 CUDA event 或 `cudaStreamSynchronize`。

## 相關筆記

- [[TRT853-DG-Ch02-TensorRTCapabilities]]
- [[TRT853-DG-Ch04-ThePythonAPI]]
