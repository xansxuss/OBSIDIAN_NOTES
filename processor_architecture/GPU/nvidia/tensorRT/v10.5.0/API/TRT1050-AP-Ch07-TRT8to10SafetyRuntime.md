---
title: TensorRT 10.5.0 API — Ch07 從 TRT 8.x 遷移 Safety Runtime 至 10.x
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/api/tensorrt-8x-to-10x-safety-runtime.html
author:
published:
created: 2026-11-20
description: Safety Runtime C++ 程式碼從 TRT 8.x 遷移至 10.x：ITRTGraph 新物件模型、TypedArray I/O、executeAsync 替代 enqueueV3
categorization: AI_system/tensorRT
tags:
  - TensorRT
  - Safety
  - CPP
  - 遷移
  - ITRTGraph
  - 功能安全
---

## 章節概覽

TensorRT Safety Runtime 專為功能安全關鍵應用設計，10.x 版本對物件模型進行重大改寫。

> ⚠️ **重大變更**：
> - 命名空間從 `nvinfer1::safe` → `nvinfer2::safe`
> - 物件模型大幅變更：`IRuntime` / `ICudaEngine` / `IExecutionContext` 整合為單一 `ITRTGraph` 物件
> - I/O tensor 記憶體需包裝在 `TypedArray` 物件中
> - `enqueueV3` 替換為 `executeAsync` + `sync()`

---

## 物件模型對比

| 8.x 物件 | 10.x 物件 | 說明 |
|---------|---------|------|
| `nvinfer1::safe::IRuntime` | `nvinfer2::safe::ITRTGraph` | 整合為單一圖物件 |
| `nvinfer1::safe::ICudaEngine` | （整合進 ITRTGraph） | 引擎反序列化 |
| `nvinfer1::safe::IExecutionContext` | （整合進 ITRTGraph） | 執行上下文 |
| — | `TypedArray` | 強型別 I/O tensor 包裝器 |
| — | `TensorDescriptor` | 完整 tensor 屬性描述 |

---

## 完整遷移步驟

### 步驟 1：載入引擎並建立執行物件

**Before（TensorRT 8.x）**

```cpp
using namespace nvinfer1::safe;
auto infer = createInferRuntime(logger);
infer->setErrorRecorder(recorder.get());
auto engine = infer->deserializeCudaEngine(enginebuffer.data(), enginebufferSize);
// 再從 engine 建立 context
auto context = engine->createExecutionContext();
```

**After（TensorRT 10.x）**

```cpp
using namespace nvinfer2::safe;
ITRTGraph *graph = nullptr;
ErrorCode code = createTRTGraph(
    /* ITRTGraph *& */  graph,
    /* Engine buffer */ buffer.data(),
    /* Buffer size */   buffer.size(),
    /* ISafeRecorder& */ recorder,
    /* trtManagedScratch */ true,   // true = TRT 自動管理 scratch memory
    /* ISafeMemAllocator* */ allocator  // nullptr = 使用內建分配器
);
```

**`createTRTGraph` 參數說明：**

| 參數 | 說明 |
|------|------|
| `trtManagedScratch = true` | TRT 自動管理 scratch memory（等同 8.x 的 `createExecutionContext`） |
| `trtManagedScratch = false` | 使用者自行管理 scratch memory（等同 `createExecutionContextWithoutDeviceMemory`） |
| `allocator` | 自訂記憶體分配器（實作 `ISafeMemAllocator`），`nullptr` 使用內建 |

### 步驟 2：查詢 I/O Tensor 屬性

**Before（TensorRT 8.x）**

```cpp
int32_t nb = engine->getNbIOTensors();
char const* inputName  = engine->getIOTensorName(inputIndex);
char const* outputName = engine->getIOTensorName(outputIndex);
Dims inputDims  = engine->getTensorShape(inputName);
Dims outputDims = engine->getTensorShape(outputName);
DataType inputType  = engine->getTensorDataType(inputName);
DataType outputType = engine->getTensorDataType(outputName);
```

**After（TensorRT 10.x）**

```cpp
int64_t nb;
ErrorCode code = graph->getNbIOTensors(nb);

char const* inputName;
code = graph->getIOTensorName(inputName, inputIndex);

TensorDescriptor inputDescriptor;
code = graph->getIOTensorDescriptor(inputDescriptor, inputName);

TensorDescriptor outputDescriptor;
code = graph->getIOTensorDescriptor(outputDescriptor, outputName);
```

#### TensorDescriptor 結構

`TensorDescriptor` 包含 tensor 所有需要的屬性：

```cpp
struct TensorDescriptor {
    AsciiChar const* tensorName{nullptr};  // Tensor 名稱
    PhysicalDims shape{-1, {}};            // 實際（編譯後）形狀
    PhysicalDims stride{-1, {}};           // 每個元素的步幅
    DataType dataType{DataType::kFLOAT};   // 資料型別
    uint64_t bytesPerComponent{0U};        // 每個分量的位元組數
    uint64_t componentsPerVector{1U};      // 向量化長度（非向量化為 1）
    int64_t vectorizedDim{-1};             // 向量化維度索引（-1 為非向量化）
    uint64_t sizeInBytes{0U};              // tensor 總位元組數（直接用於分配）
    TensorIOMode ioMode{...};              // 輸入 / 輸出模式
    MemoryPlacement memPlacement{...};     // GPU / CPU / CPU_PINNED
    PhysicalDims strideOrder{-1, {}};      // 維度記憶體排列順序
    Dims userShape{-1, {}};               // 使用者原始指定形狀（向量化前）
};
```

> **注意**：`sizeInBytes` 直接提供 tensor 所需記憶體大小，無需手動計算。

**向量化 Tensor 範例（NHWC8 格式，userShape=[1,10,3,4]）：**

| 屬性 | 值 | 說明 |
|------|-----|------|
| `userShape` | `[1,10,3,4]` | 原始 NCHW 形狀 |
| `componentsPerVector` | `8` | NHWC8 每個向量 8 個元素 |
| `vectorizedDim` | `1`（C 維度） | 向量化的維度 |
| `shape`（實際） | `[1,2,8,3,4]` | C 維度拆分（ceil(10/8)=2，每組 8） |
| `stride` | `[192,8,1,64,16]` | 實際步幅 |

### 步驟 3：Scratch Memory 管理（僅 trtManagedScratch=false 時）

**8.x（無 scratch memory context）**

```cpp
auto context = engine->createExecutionContextWithoutDeviceMemory();
size_t size = engine->getDeviceMemorySize();
void* mem;
cudaMalloc(&mem, size);
context->setDeviceMemory(mem);
```

**10.x（trtManagedScratch=false 時）**

```cpp
size_t size;
ErrorCode code = graph->getScratchMemorySize(size);
void* mem;
cudaMalloc(&mem, size);
code = graph->setScratchMemory(mem);
```

### 步驟 4：設定 I/O Tensor 位址

**Before（TensorRT 8.x）**

```cpp
context->setInputTensorAddress(inputName, inDataPtr);
context->setOutputTensorAddress(outputName, outDataPtr);
```

**After（TensorRT 10.x）**

```cpp
// 10.x：I/O tensor 記憶體需包裝為強型別 TypedArray
TypedArray inputData(inDataPtr, inSize);
ErrorCode code = graph->setInputTensorAddress(inputName, inputData);

TypedArray outputData(outDataPtr, outSize);
graph->setOutputTensorAddress(outputName, outputData);
```

> **TypedArray** 強制型別安全：記憶體位址必須搭配正確的大小資訊。

### 步驟 5：執行推論

**Before（TensorRT 8.x）**

```cpp
context->enqueueV3(stream);
cudaStreamSynchronize(stream);
```

**After（TensorRT 10.x）**

```cpp
// executeAsync 非同步執行
ErrorCode code = graph->executeAsync(stream);
// sync() 同時處理 CUDA stream 同步與額外收尾工作
code = graph->sync();
```

> `sync()` 不只是 `cudaStreamSynchronize`，還執行 Safety Runtime 額外的完成工作。

---

## 移除的 Safety C++ API（Binding → Named）

| 移除的 API | 替代 API |
|-----------|---------|
| `safe::ICudaEngine::getNbBindings()` | `safe::ICudaEngine::getNbIOTensors()` |
| `safe::ICudaEngine::getBindingIndex()` | Name-based 方法 |
| `safe::ICudaEngine::getBindingName()` | Name-based 方法 |
| `safe::ICudaEngine::bindingIsInput()` | `safe::ICudaEngine::tensorIOMode()` |
| `safe::ICudaEngine::getBindingDataType()` | `safe::ICudaEngine::getTensorDataType()` |
| `safe::ICudaEngine::getBindingDimensions()` | `safe::ICudaEngine::getTensorShape()` |
| `safe::ICudaEngine::getBindingFormat()` | `safe::ICudaEngine::getTensorFormat()` |
| `safe::ICudaEngine::getBindingBytesPerComponent()` | `safe::ICudaEngine::getTensorBytesPerComponent()` |
| `safe::ICudaEngine::getBindingComponentsPerElement()` | `safe::ICudaEngine::getTensorComponentsPerElement()` |
| `safe::ICudaEngine::getBindingVectorizedDim()` | `safe::ICudaEngine::getTensorVectorizedDim()` |

---

## 相關筆記

- [[TRT1050-AP-Ch03-MigrationGuide]] — 遷移路徑總覽
- [[TRT1050-AP-Ch05-TRT8to10CAPI]] — 標準 C++ API 遷移（非 Safety）
- [[TRT1050-AP-Ch04-TRT8to10PythonAPI]] — Python API 遷移
