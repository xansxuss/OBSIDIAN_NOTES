---
title: TensorRT 10.5.0 – Dynamic Shapes: Advanced Topics
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/dynamic-shapes-advanced.html
author: 
published: 
created: 2026-11-20
description: TensorRT Dynamic Shapes 進階主題：層擴充、Execution/Shape Tensor 分類規則、Shape Tensor I/O 邊界處理，以及動態形狀 INT8 校正設定。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - dynamic-shapes
  - shape-tensor
  - INT8
  - calibration
  - inference
  - nvidia
---

# Dynamic Shapes: Advanced Topics

## 層對動態形狀的擴充支援

| 層 | 動態形狀擴充 |
|----|-------------|
| `IShapeLayer` | 輸出 1D tensor，包含輸入 tensor 的維度（如輸入 `[2,3,5,7]` → 輸出 `{2,3,5,7}`） |
| `IResizeLayer` | 可選第二輸入，指定輸出的目標維度 |
| `IShuffleLayer` | 可選第二輸入，指定第二次轉置前的 reshape 維度 |
| `ISliceLayer` | 可選第 2/3/4 輸入，分別指定 start、size、stride |
| `IConcatenationLayer`、`IElementWiseLayer`、`IGatherLayer`、`IIdentityLayer`、`IReduceLayer` | 可計算形狀並產生 shape tensor |

範例：將 tensor Y reshape 為與 X 相同的維度：
```cpp
auto* reshape = networkDefinition.addShuffle(Y);
reshape.setInput(1, networkDefinition.addShape(X)->getOutput(0));
```

---

## 動態形狀的層限制

以下限制源自層的權重固定大小：
- `IConvolutionLayer` / `IDeconvolutionLayer`：channel 維度必須是**建構期常數**
- **INT8**：channel 維度必須是建構期常數
- 接受形狀輸入的層（`IResizeLayer`、`IShuffleLayer`、`ISliceLayer`）：額外的形狀輸入必須與 Optimization Profile 的 min/max 維度相容

> TensorRT 會自動透過網路層推導形狀，只有無法自動推導為建構期常數的部分才需手動設定。

---

## Execution Tensor vs Shape Tensor

TensorRT 採用**兩階段乒乓執行策略（Ping-Pong Execution）**：
1. 在 CPU 計算 tensor 形狀，直到遇到需要 GPU 結果的形狀
2. 將工作串流至 GPU，直到工作完成或遇到未知形狀 → 若遇未知形狀，同步後返回步驟 1

**Shape Tensor 定義：**
- 與形狀計算相關的 tensor
- 型別必須為 `Int32`、`Int64`、`Float` 或 `Bool`
- 形狀必須在建構期可確定
- 元素數量 ≤ 64

> ⚠️ 若 TensorRT 需要 shape tensor 但該 tensor 被分類為 execution tensor，執行期會從 GPU 複製到 CPU，造成**同步開銷**。

### 型別推導代數（Type Inference Algebra）

```
E = Execution Tensor，S = Shape Tensor，t = 多型（E 或 S）

IActivationLayer:        E → E
IElementWiseLayer:       t × t → t
IShuffleLayer (2輸入):   t × S → t
IConstantLayer:          → t
IShapeLayer:             t1 → t2       （最靈活，E↔S 皆可）
IFillLayer:              S → t  或  S × t × t → t
IResizeLayer (1輸入):    E → E
IResizeLayer (2輸入):    E × S → E
ISliceLayer (1-4輸入):   t [× S × S × S] → t
IAssertionLayer:         S →（無輸出）
其他所有層:               E × ... → E × ...
```

**檢查方式：**
```cpp
tensor.isShapeTensor();     // true 表示為 shape tensor
tensor.isExecutionTensor(); // true 表示為 execution tensor
// 注意：需在完整建構網路後才呼叫，結果可能因後續用途改變
```

---

## Shape Tensor I/O（進階）

當網路輸入/輸出是 shape tensor 時的額外要求：

**建構期：** 使用 `IOptimizationProfile::setShapeValues()` 提供 min/max/opt **值**（不是維度）

**執行期：** 使用 `IExecutionContext::setTensorAddress()` 指定 shape tensor 值的位置

```cpp
// 標記網路輸出為 shape tensor（TensorRT 無法自動推導輸出是否為 shape tensor）
networkDefinition.markOutputForShapes(outputTensor);

// 執行期確認
engine.isShapeInferenceIO(tensorName);
```

**限制：**
- 網路邊界的 shape tensor 型別必須是 `Int32` 或 `Int64`（不可用 `Float`/`Bool`）
- Bool 的替代方案：用 Int32（0/1）+ `IIdentityLayer` 轉換

**多引擎組合應用：**
建構子網路 C → B → A 時，可用 `ITensor::isShapeTensor()` 判斷 C 的輸入是否為 shape tensor，並用 `markOutputForShapes()` 標記 B 的對應輸出，以此類推。

---

## INT8 校正與動態形狀

動態形狀網路執行 INT8 校正時，**必須設定校正用 Optimization Profile**：

```cpp
// 建立校正 Profile（校正使用 kOPT 值，校正輸入資料尺寸需與 kOPT 一致）
IOptimizationProfile* calibProfile = builder.createOptimizationProfile();
// ... 設定 min/opt/max ...
config->setCalibrationProfile(calibProfile);  // kMIN/kMAX 會被 kOPT 覆蓋
```

- `IBuilderConfig::getCalibrationProfile()`：查詢當前校正 Profile（未設定則返回 `nullptr`）
- 校正器的 `getBatchSize()` 在動態形狀網路中**必須返回 1**
- 未設定校正 Profile 時，自動使用第一個 Optimization Profile

---

## 相關參考

- [[TRT1050-IL-Ch13-DynamicShapesBasics]] — 動態形狀核心概念、Optimization Profiles
- [[TRT1050-IL-Ch11-QuantizedTypes]] — INT8 量化工作流程
