---
title: TensorRT 10.5.0 – Working with Conditionals
source: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-conditionals.html
author: 
published: 
created: 2026-11-20
description: TensorRT Conditional（if-then-else）API：IConditionLayer/IIfConditionalInputLayer/IIfConditionalOutputLayer 用法、條件執行策略（Lazy vs Eager），以及巢狀與限制。
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/InferenceLibrary
tags:
  - TensorRT
  - conditional
  - if-else
  - IIfConditional
  - control-flow
  - nvidia
---

# Working with Conditionals

TensorRT 支援 **if-then-else** 控制流，透過 `IIfConditional` 實作網路子圖的條件執行。

---

## Conditional 邊界層

| 層 | 用途 |
|---|---|
| `IConditionLayer` | 代表謂詞（Predicate），決定執行 true 或 false 分支 |
| `IIfConditionalInputLayer` | 為 true/false 分支各自的輸入（可選）|
| `IIfConditionalOutputLayer` | Conditional 的輸出，類似 SSA Φ 函數（選擇 true 或 false 分支輸出）|

**組成規則：**
- 必須恰好有 **1** 個 `IConditionLayer`
- 可以有 **0 或多個** `IIfConditionalInputLayer`
- 至少 **1** 個 `IIfConditionalOutputLayer`

---

## 建立 Conditional

```cpp
// 建立 if-conditional 物件
IIfConditional* simpleIf = network->addIfConditional();

// 設定謂詞（0D Bool tensor，可由網路動態計算）
auto cond = network->addInput("cond", DataType::kBOOL, Dims{0});
IConditionLayer* condition = simpleIf->setCondition(*cond);

// 建立條件輸入（x 為網路中的某 tensor）
IIfConditionalInputLayer* inputX = simpleIf->addInput(*x);

// 建立輸出（input0=true分支輸出, input1=false分支輸出）
IIfConditionalOutputLayer* outputLayer = simpleIf->addOutput(
    *trueSubgraph->getOutput(0),
    *falseSubgraph->getOutput(0));
```

---

## 條件執行策略

| 策略 | 說明 |
|------|------|
| **Lazy Evaluation（條件執行）** | 只執行需要的分支（IIfConditionalInputLayer 劃定邊界內的層）|
| **Eager Evaluation（謂詞執行）** | 兩個分支都執行，只選擇其中一個輸出（類似 `ISelectLayer`）|

**IIfConditionalInputLayer 擺放位置決定執行模式：**

| 情形 | 效果 |
|------|------|
| 圖 A：I1 放在分支入口 | T1/T2/T3 都在 true 分支中，Lazy 執行 |
| 圖 B：I1 放在 T1 之後 | T1 移出分支，Eager 執行；T2/T3 Lazy 執行 |
| 圖 C：移除 I1 | T2/T3 移出分支，全部 Eager 執行；條件成立時僅複製輸出 |

> 若完全不加 IIfConditionalInputLayer，行為等同 `ISelectLayer`（全 Eager）。

---

## 限制

- **True/False 分支輸出數量必須相同**
- **每個對應輸出的型別（dtype）和形狀（shape）必須相同**（比 ONNX 規範更嚴格，ONNX 允許不同形狀）
- 兩個分支之間不可有 cross-edge（true 分支輸出不能依賴 false 分支的層，反之亦然）
- Conditional 沒有輸出時屬 ill-formed（無效）

---

## 巢狀（Nesting）

- Conditional 分支可以嵌套其他 Conditional 或 Loop
- Loop 也可以嵌套 Conditional（參見 [[TRT1050-IL-Ch19-WorkWithLoops]]）
- 巢狀關係從資料流推斷（若 Conditional B 使用 Loop A 內部定義的值，則 B 嵌套於 A）

---

## 範例：PyTorch 匯出含 Conditional 的 ONNX

```python
@torch.jit.script
def sum_even(items):
    s = torch.zeros(1, dtype=torch.float)
    for c in items:
        if c % 2 == 0:   # Conditional 嵌套於 Loop
            s += c
    return s

# 匯出 ONNX（需 opset_version=13 以上）
torch.onnx.export(ExampleModel(), (items,), "example.onnx",
                  opset_version=13, do_constant_folding=True)
```

---

## 相關參考

- [[TRT1050-IL-Ch19-WorkWithLoops]] — Loop 結構
- [[TRT1050-IL-Ch13-DynamicShapesBasics]] — 動態形狀
