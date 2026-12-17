---
title: TensorRT 10.5.0 Developer Guide Ch03 - The C++ API
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#c_topics
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 3 章：以 ONNX 模型為例的 C++ API 流程（Build、還原 plan、推論）。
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

# 3. The C++ API

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#c_topics>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

以「手上有一個 ONNX 模型」為前提，示範 C++ API 的完整流程：**Build（建 engine）→ 還原 plan → 推論**。對應範例為 `sampleOnnxMNIST`。

- 標頭檔 `NvInfer.h`，命名空間 `nvinfer1`；介面類別都以 `I` 開頭（如 `ILogger`、`IBuilder`）。
- 若第一次呼叫 TensorRT 時還沒有 CUDA context，TensorRT 會自動建立；但建議自己先建立並設定好。
- 為了表現物件生命週期，本章範例不用智慧指標，但實務上建議用。

```cpp
#include "NvInfer.h"
using namespace nvinfer1;   // 之後可直接寫 IBuilder、ILogger 等
```

## 3.1 Build 階段

### Logger 與 Builder

建立 builder 前必須先提供 `ILogger`。下例只輸出警告以上的訊息，忽略資訊等級：

```cpp
class Logger : public ILogger
{
    // 覆寫 log()：severity 數值越小越嚴重
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)   // 只處理 warning 及更嚴重的訊息
            std::cout << msg << std::endl;
    }
} logger;

IBuilder* builder = createInferBuilder(logger);   // 建立 builder
```

### 3.1.1 建立 network definition

- 建立選項以旗標組合（OR）指定。
- 用 ONNX parser 匯入模型時，必須設定 `kEXPLICIT_BATCH`。
- 要把網路視為強型別，加上 `NetworkDefinitionCreationFlag::kSTRONGLY_TYPED`。

```cpp
INetworkDefinition* network = builder->createNetworkV2(flag);   // flag 為上述旗標的組合
```

### 3.1.2 用 ONNX parser 匯入模型

- parser API 在 `NvOnnxParser.h`，命名空間 `nvonnxparser`。

```cpp
#include "NvOnnxParser.h"
using namespace nvonnxparser;

IParser* parser = createParser(*network, logger);   // 解析結果會填進 network

// 讀取模型檔並處理錯誤
parser->parseFromFile(modelFile, static_cast<int32_t>(ILogger::Severity::kWARNING));
for (int32_t i = 0; i < parser->getNbErrors(); ++i)
    std::cout << parser->getError(i)->desc() << std::endl;
```

- 重點：network definition 只持有權重的指標，builder 之後才會把權重複製進 engine。經由 parser 建立的網路，權重記憶體由 parser 擁有，所以**在 builder 跑完之前不可刪除 parser**。

### 3.1.3 建立 engine

```cpp
IBuilderConfig* config = builder->createBuilderConfig();
```

- 重要設定之一是 workspace 上限：許多 layer 實作需要暫存空間，此參數限制單一 layer 可用的最大量；太小可能讓 TensorRT 找不到某層的實作。預設為裝置的全部 global memory，若同一張卡要建多個 engine 等情況就要限制。
- 另一個重要設定是 CUDA 後端可用的 shared memory 上限，TensorRT 與其他程式（如 DirectX）同時使用 GPU 時特別重要。

```cpp
config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1U << 20);            // workspace 上限：1 MiB
config->setMemoryPoolLimit(MemoryPoolType::kTACTIC_SHARED_MEMORY, 48 << 10); // tactic shared memory 上限：48 KiB

// 建置並序列化成 plan
IHostMemory* serializedModel = builder->buildSerializedNetwork(*network, *config);
```

- 序列化後的 engine 已含權重副本，所以 parser、network、config、builder 都可以釋放：

```cpp
delete parser;
delete network;
delete config;
delete builder;
// 接著把 serializedModel 存檔，存完再 delete serializedModel
```

注意事項：

- 序列化的 engine **不能跨平台**，而且綁定建置時的 GPU 型號。
- 建 engine 是離線流程，可能很久；加速技巧請看 Optimizing Builder Performance。

## 3.2 還原 plan（Deserialize）

```cpp
IRuntime* runtime = createInferRuntime(logger);   // runtime 同樣需要 logger

// modelData / modelSize：已讀入記憶體的 plan
ICudaEngine* engine = runtime->deserializeCudaEngine(modelData, modelSize);
```

## 3.3 執行推論

engine 只保存最佳化後的模型；推論時中間 activation 需要額外的狀態，由 `IExecutionContext` 管理：

```cpp
IExecutionContext* context = engine->createExecutionContext();
```

- 一個 engine 可建立多個 context，讓同一份權重支援多個重疊的推論工作。唯一例外：使用動態形狀時，每個 optimization profile 只能有一個 context，除非啟用 preview 功能 `kPROFILE_SHARING_0806`。
- 輸入輸出 buffer 用 `setTensorAddress(名稱, 位址)` 綁定（名稱就是你替輸入輸出 tensor 取的名字）；若 engine 使用動態形狀，還要設定輸入形狀：

```cpp
context->setTensorAddress(INPUT_NAME, inputBuffer);     // 綁定輸入 buffer
context->setTensorAddress(OUTPUT_NAME, outputBuffer);   // 綁定輸出 buffer
context->setInputShape(INPUT_NAME, inputDims);          // 僅動態形狀需要
context->enqueueV3(stream);                             // 在 CUDA stream 上啟動推論
```

- 網路是否非同步執行，取決於網路結構與功能。可能造成同步行為的有：資料相依的形狀（data-dependent shapes）、使用 DLA、loop、同步的 plugin。
- 通常會在 kernel 前後用 `cudaMemcpyAsync()` 排入資料搬移；要確認完成，使用 CUDA event 或等待 stream。

---
上一篇：[[TRT1050-DG-Ch02-TensorRTSCapabilities]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch04-ThePythonAPI]]
