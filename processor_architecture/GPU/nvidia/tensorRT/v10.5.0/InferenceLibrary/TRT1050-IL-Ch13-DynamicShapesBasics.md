---
title: TensorRT 10.5.0 – Dynamic Shapes: Core Concepts
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/dynamic-shapes-basics.html
author: 
published: 
created: 2026-11-20
description: TensorRT Dynamic Shapes 核心概念：執行期維度指定、Named Dimensions、Optimization Profiles 設定，以及動態輸出記憶體管理策略。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - dynamic-shapes
  - optimization-profile
  - inference
  - nvidia
---

# Dynamic Shapes: Core Concepts

## 指定執行期維度

建構網路時，用 `-1` 代表執行期才確定的維度：

```cpp
// 建構期：最後兩個維度為執行期維度
networkDefinition.addInput("foo", DataType::kFLOAT, Dims3(3, -1, -1));

// 執行期：設定實際維度
context.setInputShape("foo", Dims{3, {3, 150, 250}});
```

- `engine.getTensorShape("foo")` → 返回 `{3, -1, -1}`（建構期形狀）
- `context.getTensorShape("foo")` → 返回 `{3, 150, 250}`（執行期實際形狀）

**驗證輸出形狀一致性：**
```cpp
nvinfer1::Dims outDims = context->getTensorShape("bar");
if (outDims.nbDims == -1) {
    // 無效輸出，可能由不一致的輸入形狀造成
}
```
若輸出維度依賴輸入資料（如 `INonZeroLayer`），對應維度會返回 `-1`。

---

## Named Dimensions（具名維度）

為維度命名的兩大好處：
1. 錯誤訊息更可讀（顯示 `m` 而非 `#2 (SHAPE foo)`）
2. **相同名稱的維度隱式相等**，讓最佳化器生成更高效的 engine，並在執行期偵測不匹配

```cpp
tensor.setDimensionName(2, "m");   // 設定第 3 個維度名稱
tensor.getDimensionName(2);         // 取得名稱
```

> ONNX 匯入時，Parser 自動使用 ONNX 檔案中的維度名稱。若兩個動態維度應相等，匯出 ONNX 時需指定相同名稱。

---

## IAssertionLayer 維度約束

當兩個動態維度在執行期保證相等，但無法靜態推導時，可用 `IAssertionLayer` 傳達約束：

```cpp
// 範例：A 的第一維 = B 的第一維 + 1
auto shapeA = n.addShape(*A)->getOutput(0);
auto firstDimOfA = n.addSlice(*shapeA, Dims{1,{0}}, Dims{1,{1}}, Dims{1,{1}})->getOutput(0);
auto shapeB = n.addShape(*B)->getOutput(0);
auto firstDimOfB = n.addSlice(*shapeB, Dims{1,{0}}, Dims{1,{1}}, Dims{1,{1}})->getOutput(0);
auto one = n.addConstant(Dims{1,{1}}, Weights{DataType::kINT32, &oneStorage, 1})->getOutput(0);
auto firstDimOfBPlus1 = n.addElementWise(*firstDimOfB, *one, ElementWiseOperation::kSUM)->getOutput(0);
auto areEqual = n.addElementWise(*firstDimOfA, *firstDimOfBPlus1, ElementWiseOperation::kEQUAL)->getOutput(0);
n.addAssertion(*areEqual, "oops");
```
若違反約束，TensorRT 在執行期拋出錯誤。

---

## Optimization Profiles（最佳化設定檔）

使用動態維度時，建構期**至少需建立一個 Optimization Profile**，描述：
- **min**：允許的最小維度
- **opt**：自動調整器（auto-tuner）最佳化的目標維度
- **max**：允許的最大維度

```cpp
IOptimizationProfile* profile = builder.createOptimizationProfile();
profile->setDimensions("foo", OptProfileSelector::kMIN, Dims3(3,100,200));
profile->setDimensions("foo", OptProfileSelector::kOPT, Dims3(3,150,250));
profile->setDimensions("foo", OptProfileSelector::kMAX, Dims3(3,200,300));
config->addOptimizationProfile(profile);
```

**執行期切換 Profile：**
```cpp
context.setOptimizationProfileAsync(0, stream);  // 推薦（非同步版本）
// 注意：同步版 setOptimizationProfile 已棄用，可能在 enqueueV3 造成 GPU 記憶體複製
```

> ⚠️ 注意：MIN=OPT=MAX 時，某些 tactic 才可用；三值不同時，這些 tactic 會被停用。
> 每個 `IExecutionContext` 必須使用獨立的 Optimization Profile。

---

## 動態形狀輸出（Dynamically Shaped Output）

若輸出形狀在執行前無法確定，需使用 `IOutputAllocator`：

```cpp
class MyOutputAllocator : nvinfer1::IOutputAllocator {
public:
    void* reallocateOutput(const char* tensorName, void* currentMemory,
                           uint64_t size, uint64_t alignment) override {
        outputPtr = /* 分配記憶體 */;
        return outputPtr;
    }
    void notifyShape(const char* tensorName, Dims const& dims) override {
        outputDims = dims;  // 儲存實際輸出維度
    }
    Dims outputDims{};
    void* outputPtr{nullptr};
};

// 使用方式
context->setOutputAllocator(name, allocator.get());
```

**五種記憶體分配策略：**

| 策略 | 說明 | 優缺點 |
|------|------|--------|
| A | 延遲分配，待尺寸確定後再配置 | 安全但需等待 |
| B | 依 `getMaxOutputSize()` 上限預配置 | 保證不失敗，但可能過度配置 |
| C | 預配置固定大小；溢出則返回 nullptr | 需估算合理上限 |
| D | 預配置 + 超出時動態擴充 | 動態增長 |
| E | A + D 組合：延遲分配 + 重用 + 超出擴充 | 最靈活（推薦） |

---

## 多 Optimization Profile 的繫結索引（bindingIndex）

> ✅ 使用 `enqueueV3` 的用戶可跳過此節（name-based API 不需加後綴）

使用舊版 `enqueueV2` 時，多個 profile 的 I/O tensor 命名規則：
- Profile 0：直接用名稱（如 `foo`）
- Profile K（K>0）：名稱加後綴 `[profile K]`（如 `foo [profile 3]`）

---

## 相關參考

- [[TRT1050-IL-Ch14-DynamicShapesAdvanced]] — 進階主題（Layer 擴充、Shape Tensors）
- [[TRT1050-AR-Ch02-Capabilities]] — Dynamic Shapes 能力概覽
