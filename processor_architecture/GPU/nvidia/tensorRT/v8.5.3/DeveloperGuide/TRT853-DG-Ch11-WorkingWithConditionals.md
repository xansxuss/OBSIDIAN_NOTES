---
title: TensorRT 8.5.3 Developer Guide Ch11 - Working with Conditionals
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第11章：if-then-else條件邊界層（Condition/IfConditionalInput/Output）、條件式與判斷式執行、巢狀與限制。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - Conditional
  - developer-guide
  - v8-5-3
---

# Ch11 Working with Conditionals

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。舊版無此章節檔案，本篇為全新補齊。

相關筆記：[[tensorRT]]、[[TRT853-DG-Ch10-WorkingWithLoops]]

## 本章重點

TensorRT 支援 if-then-else 條件流程控制，用來實作網路子圖的條件式執行。

## 11.1 定義條件結構

由**條件邊界層（conditional boundary layers）**定義 if-conditional：

| 邊界層 | 功能 |
|--------|------|
| `IConditionLayer` | 代表判斷式（predicate），決定執行 true 分支（then）或 false 分支（else） |
| `IIfConditionalInputLayer` | 指定條件分支的輸入 |
| `IIfConditionalOutputLayer` | 指定條件結構的輸出 |

- 每個邊界層都繼承 `IIfConditionalBoundaryLayer`，可用 `getConditional()` 取得對應的 `IIfConditional`。
- 一個條件結構必須**剛好一個** `IConditionLayer`、零個以上 `IIfConditionalInputLayer`、至少一個 `IIfConditionalOutputLayer`。

```text
If condition is true then:
    output = trueSubgraph(trueInputs);
Else
    output = falseSubgraph(falseInputs);
Emit output
```

- 兩個分支都必須定義，概念類似許多語言的三元運算子。

```cpp
IIfConditional* simpleIf = network->addIfConditional();

// 建立同時是網路輸入的條件判斷式
auto cond = network->addInput("cond", DataType::kBOOL, Dims{0, {}});
IConditionLayer* condition = simpleIf->setCondition(*cond);
```

- `IIfConditional::setCondition` 接收一個 0D 布林純量 tensor，可由網路前面的 layer 動態算出。

### IIfConditionalInputLayer

- 抽象化分支子圖的單一輸入，輸出可同時餵給兩個分支；then 與 else 分支的輸入**不必**相同型別與形狀。此 layer 是選用的，用來控制哪些 layer 屬於分支（見 11.2）。

```cpp
IIfConditionalInputLayer* inputX = simpleIf->addInput(*x);
```

### IIfConditionalOutputLayer

- 抽象化條件結構的單一輸出，有兩個輸入：true 子圖輸出（索引 0）與 false 子圖輸出（索引 1）。角色類似傳統 SSA 控制流程圖的 Φ（Phi）函式節點。

```cpp
IIfConditionalOutputLayer* outputLayer = simpleIf->addOutput(
    *trueSubgraph->getOutput(0),
    *falseSubgraph->getOutput(0));
```

- 條件結構內部僅限使用 Layers For Flow-Control Constructs 列出的 layer 類型。

## 11.2 條件式執行

- **條件式執行（conditional execution，惰性求值）**：分支 layer 只在其輸出值被需要時才執行，只會執行 true 或 false 其中一個分支。
- **判斷式執行（predicated execution，積極求值）**：兩個分支都執行，依判斷式的值只讓其中一個分支的輸出餵給後續 layer。
- 可用 `IIfConditionalInputLayer` 的放置位置控制哪些 layer 積極執行、哪些惰性執行：從每個條件輸出往回追溯，資料相依於至少一個 `IIfConditionalInputLayer` 輸出的 layer 視為條件結構內部，惰性求值。若條件結構完全沒有加入 input layer，所有分支 layer 都會積極執行，類似 `ISelectLayer`。

## 11.3 巢狀與迴圈

- 條件分支可巢狀其他條件結構與迴圈；迴圈也可巢狀條件結構。TensorRT 由資料流推斷巢狀關係：若條件 B 使用迴圈 A 內部定義的值，B 視為巢狀在 A 內。
- true 分支與 false 分支的 layer 之間**不可有交叉邊**：一個分支的輸出不可相依於另一個分支的 layer。
- 迴圈細節見 [[TRT853-DG-Ch10-WorkingWithLoops]]。

## 11.4 限制

- true / false 兩個子圖分支的輸出 tensor 數量必須相同，且每個輸出 tensor 的型別與形狀都必須相同（比 ONNX 規格更嚴格：ONNX 允許輸出形狀不同）。

## 11.5 簡單範例

依條件對兩個 tensor 執行不同的算術運算：

```text
condition = true
If condition is true:
    output = x + y
Else:
    output = x - y
```

```cpp
auto x = n.addInput("x", DataType::kFLOAT, Dims{1, {5}});
auto y = n.addInput("y", DataType::kFLOAT, Dims{1, {5}});
ITensor* cond = /* 0D 布林 tensor，見上文 setCondition 說明 */;

auto* simpleIf = n.addIfConditional();
simpleIf->setCondition(*cond);

// 加入 input layer 標示進入 true / false 分支的邊界
auto xIn = simpleIf->addInput(*x)->getOutput(0);
auto yIn = simpleIf->addInput(*y)->getOutput(0);

auto* trueSubgraph  = n.addElementWise(*xIn, *yIn, ElementWiseOperation::kSUM)->getOutput(0);
auto* falseSubgraph = n.addElementWise(*xIn, *yIn, ElementWiseOperation::kSUB)->getOutput(0);
auto* output = simpleIf->addOutput(*trueSubgraph, *falseSubgraph)->getOutput(0);
n.markOutput(*output);
```

- 常見應用：把 PyTorch script 化模型（含 `if`/`for`）匯出成 ONNX 後，parser 會將其轉為巢狀的迴圈 + 條件結構。

## 相關筆記

- [[TRT853-DG-Ch09-ExtendingTensorRTWithCustomLayers]]
- [[TRT853-DG-Ch10-WorkingWithLoops]]
- [[TRT853-DG-Ch12-WorkingWithDLA]]
