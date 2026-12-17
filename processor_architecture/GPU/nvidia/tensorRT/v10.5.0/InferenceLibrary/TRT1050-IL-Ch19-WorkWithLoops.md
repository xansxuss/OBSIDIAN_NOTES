---
title: TensorRT 10.5.0 – Working with Loops
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-loops.html
author: 
published: 
created: 2026-11-20
description: TensorRT Loop API：ITripLimitLayer/IIteratorLayer/IRecurrenceLayer/ILoopOutputLayer 組成方式、形式語意，以及取代棄用 IRNNv2Layer 的方法。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - loop
  - RNN
  - IRecurrenceLayer
  - dynamic-shapes
  - nvidia
---

# Working with Loops

TensorRT 支援 Loop 結構，適用於循環神經網路（RNN/LSTM）等遞迴網路。

> ⚠️ Loop API 目前只支援 **FP32** 和 **FP16** 精度。

---

## Loop 邊界層（Boundary Layers）

| 層 | 用途 |
|---|---|
| `ITripLimitLayer` | 指定迴圈次數（計數 或 while 條件）|
| `IIteratorLayer` | 逐步迭代輸入 tensor（掃描軸）|
| `IRecurrenceLayer` | 定義遞迴（上一輪輸出作為下一輪輸入）|
| `ILoopOutputLayer` | 指定 loop 輸出（最終值 / 拼接 / 逆序）|

所有邊界層繼承自 `ILoopBoundaryLayer`，可透過 `getLoop()` 取得關聯的 `ILoop` 物件。

---

## 建立 Loop 步驟

```cpp
ILoop* loop = network->addLoop();
```

### 1. ITripLimitLayer — 控制迭代次數

```cpp
// 計數迴圈：執行 t 次（t 為 0D INT32 tensor）
loop->addTripLimit(t, TripLimit::kCOUNT);

// While 迴圈：條件為 false 時停止（t 為 0D Bool tensor）
loop->addTripLimit(t, TripLimit::kWHILE);
```

> 一個 Loop 最多各一個 kCOUNT 和 kWHILE。

---

### 2. IIteratorLayer — 迭代輸入 tensor

```cpp
loop->addIterator(t);            // 迭代 axis=0
loop->addIterator(t, axis);      // 指定 axis
loop->addIterator(t, axis, true); // reverse=true → 逆序迭代
```

**範例（axis=0 的 2×3 矩陣）：**
- 第 1 次迭代輸出：`{2, 3, 5}`
- 第 2 次迭代輸出：`{4, 6, 8}`

---

### 3. IRecurrenceLayer — 遞迴定義

第一輸入：初始值（來自 loop 外部）；第二輸入：下次輸出值（通常來自 loop 內部）。

**C++ 類比（`i = j; i += k`）：**

```cpp
IRecurrenceLayer* iRec = loop->addRecurrence(j);  // 初始值 j
ITensor* i = iRec->getOutput(0);
ITensor* iNext = network->addElementWise(*i, *k,
    ElementWiseOperation::kADD)->getOutput(0);
iRec->setInput(1, *iNext);  // 下次值 = i + k
```

> 第二輸入是 TensorRT 中唯一允許的 back edge（反向邊）。

---

### 4. ILoopOutputLayer — 指定輸出

| 模式 | 說明 |
|------|------|
| `kLAST_VALUE` | 輸出最後一次迭代的值（input 必須是 IRecurrenceLayer 輸出）|
| `kCONCATENATE` | 拼接所有迭代的輸出（需第二輸入：指定新維度長度的 INT32 shape tensor）|
| `kREVERSE` | 同 kCONCATENATE，但輸出逆序 |

```cpp
// 拼接輸出，並設定輸出維度長度
ILoopOutputLayer* out = loop->addLoopOutput(t, LoopOutput::kCONCATENATE, axis);
out->setInput(1, lengthTensor);  // 長度 >= 實際迭代次數
```

---

## 形式語意（Formal Semantics）

TensorRT 採用 **應用式語意（Applicative Semantics）**，每次迭代對應 lazy sequence 的一個元素：

| 層 | 輸出序列 |
|----|---------|
| `IIteratorLayer(X)` | `⟨X[0], X[1], X[2], ...⟩` |
| `IRecurrenceLayer(X, Y)` | `⟨X, Y₀, Y₁, Y₂, ...⟩` |
| 普通層 `F(X, Y)` | `⟨f(X₀,Y₀), f(X₁,Y₁), ...⟩`（逐元素應用）|

Loop 外的 tensor 在 loop 內視為常數序列（replication）。

---

## 巢狀 Loop（Nested Loops）

TensorRT 從資料流推斷巢狀關係，若 Loop B 使用 Loop A 內部定義的值，則 B 嵌套於 A。  
若兩個 loop 互相使用對方的內部值，TensorRT 拒絕此網路（非法巢狀）。

---

## 限制

- **記憶體：** 若 loop 中有多個動態維度，記憶體按所有動態維度的最大值分配。
  - 例：`[4,x,y]` 和 `[6,y]` → 分配為 `[4,max(x,y),max(x,y)]` 和 `[6,max(x,y)]`
- kLAST_VALUE 的輸入必須是 IRecurrenceLayer 的輸出。
- 僅支援 FP32 / FP16。

---

## 取代 IRNNv2Layer

`IRNNv2Layer` 在 TRT 7.2.1 棄用，TRT 10.0 移除。請改用 Loop API 實作 RNN/LSTM，可參考官方範例 `sampleCharRNN`（`SampleCharRNNLoop::addLSTMCell`）。

---

## 相關參考

- [[TRT1050-IL-Ch20-WorkWithConditionals]] — Conditional（if/else）結構
- [[TRT1050-IL-Ch13-DynamicShapesBasics]] — 動態形狀基礎
