---
title: TensorRT 10.5.0 Developer Guide Ch12 - Working with Conditionals
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#work-with-conditionals
author: NVIDIA Corporation
published: 
created: 2026-11-13
description: TensorRT 10.5.0 Developer Guide 第 12 章：if-conditional 邊界層、條件式執行、巢狀與限制。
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

# 12. Working with Conditionals

> 官方頁面：<https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1050/developer-guide/index.html#work-with-conditionals>（TensorRT 10.5.0，取自官方存檔）；章號與官方一致；官方 PDF `TensorRT-Developer-Guide.pdf` 未能取得（官方站已移除舊版，Wayback 無完整存檔），故此資料夾無 PDF。本篇為繁體中文濃縮重點版，完整內容請見官方頁面。

相關筆記：[[tensorRT]]、[[trtexec_help]]、[[TensorRT_reference]]

## 本章重點

TensorRT 支援 if-then-else 條件流程控制，用來實作網路子圖的條件式執行。

## 12.1 定義條件結構

由**條件邊界層（conditional boundary layers）**定義 if-conditional：

| 邊界層 | 功能 |
|--------|------|
| `IConditionLayer` | 代表判斷式（predicate），決定執行 true 分支（then）或 false 分支（else） |
| `IIfConditionalInputLayer` | 指定條件分支的輸入 |
| `IIfConditionalOutputLayer` | 指定條件結構的輸出 |

- 每個邊界層都繼承 `IIfConditionalBoundaryLayer`，可用 `getConditional()` 取得對應的 `IIfConditional`；同一個 `IIfConditional` 的邊界層屬於同一個條件結構。
- 一個條件結構必須**剛好一個** `IConditionLayer`、零個以上 `IIfConditionalInputLayer`、至少一個 `IIfConditionalOutputLayer`。
- `IIfConditional` 依動態布林輸入對子圖做條件式執行：由純量布林判斷式 `condition` 與兩個分支子圖組成：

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
```

- `IIfConditional::setCondition` 接收條件 tensor：一個 0D 布林純量，可由網路前面的 layer 動態算出。`IConditionLayer` 只有一個輸入（條件）、沒有輸出，供條件實作內部使用。

```cpp
// 建立同時是網路輸入的條件判斷式
auto cond = network->addInput("cond", DataType::kBOOL, Dims{0});
IConditionLayer* condition = simpleIf->setCondition(*cond);
```

- TensorRT 不支援以子圖抽象實作條件分支，而是用 `IIfConditionalInputLayer` 與 `IIfConditionalOutputLayer` 定義條件結構的邊界。
- **`IIfConditionalInputLayer`**：抽象化分支子圖的單一輸入，其輸出可同時餵給兩個分支；then 與 else 分支的輸入**不必**相同型別與形狀，各分支可獨立包含零個以上輸入。此 layer 是選用的，用來控制哪些 layer 屬於分支（見 12.2）；若某分支的所有輸出都不相依於任何 `IIfConditionalInputLayer`，該分支為空分支。

```cpp
// x 為網路中任意 tensor
IIfConditionalInputLayer* inputX = simpleIf->addInput(*x);
```

- **`IIfConditionalOutputLayer`**：抽象化條件結構的單一輸出，有兩個輸入：true 子圖的輸出（索引 0）與 false 子圖的輸出（索引 1），可視為執行期才決定的最終輸出的佔位符。條件結構的所有輸出都必須來自 `IIfConditionalOutputLayer`；沒有輸出的條件結構不影響網路其餘部分，被視為不良定義（ill-formed）。其角色類似傳統 SSA 控制流程圖的 Φ（Phi）函式節點，語意為選擇 true 子圖或 false 子圖的輸出。

```cpp
// trueSubgraph、falseSubgraph 代表網路子圖
IIfConditionalOutputLayer* outputLayer = simpleIf->addOutput(
    *trueSubgraph->getOutput(0),
    *falseSubgraph->getOutput(0));
```

- 條件結構內部僅限使用 Layers For Flow-Control Constructs 列出的 layer 類型。

## 12.2 條件式執行

- **條件式執行（conditional execution，惰性求值 lazy evaluation）**：分支 layer（屬於條件子圖的 layer）只在其輸出值被需要時才執行，只會執行 true 或 false 其中一個分支。
- **判斷式執行（predicated execution，積極求值 eager evaluation）**：兩個分支都執行，依判斷式的值只讓其中一個分支的輸出餵給後續 layer。
- 可用 `IIfConditionalInputLayer` 指定哪些 layer 積極執行、哪些惰性執行：從每個條件輸出往回追溯，資料相依於至少一個 `IIfConditionalInputLayer` 輸出的 layer 視為條件結構內部，惰性求值。極端情況下若條件結構完全沒有加入 `IIfConditionalInputLayer`，所有 layer 都會積極執行，類似 `ISelectLayer`。
- 圖 17 的三種放置方式：
  - **A**：true 分支有三個 layer（T1、T2、T3），條件為 `true` 時才惰性執行。
  - **B**：input layer I1 放在 T1 之後，T1 被移出 true 分支，在評估條件結構前就積極執行。
  - **C**：移除 I1，T3 移到條件結構外；T2 的輸入重新配置以形成合法網路，T2 也移出 true 分支。條件為 `true` 時條件結構不計算任何東西（輸出已被積極算出，但仍會把條件相關輸入複製到輸出）。

## 12.3 巢狀與迴圈

- 條件分支可巢狀其他條件結構與迴圈；迴圈也可巢狀條件結構。與迴圈巢狀相同，TensorRT 由資料流推斷巢狀關係：若條件 B 使用迴圈 A 內部定義的值，B 視為巢狀在 A 內。
- true 分支與 false 分支的 layer 之間**不可有交叉邊**：一個分支的輸出不可相依於另一個分支的 layer。
- 迴圈細節見 [[TRT1050-DG-Ch11-WorkingWithLoops]]。

## 12.4 限制

- true / false 兩個子圖分支的輸出 tensor 數量必須相同，且每個輸出 tensor 的型別與形狀都必須相同。
- 這比 ONNX 規格更嚴格：ONNX 要求兩個子圖輸出數量與輸出型別相同，但允許輸出形狀不同。

## 12.5 條件結構範例

### 12.5.1 簡單的 if-conditional

範例：依條件對兩個 tensor 執行不同的算術運算。

```text
condition = true
If condition is true:
    output = x + y
Else:
    output = x - y
```

```cpp
ITensor* addCondition(INetworkDefinition& n, bool predicate)
{
    // 條件值是常數 int32 輸入再轉成布林，因為 TensorRT 不支援布林常數 layer
    static const Dims scalarDims = Dims{0, {}};
    static float constexpr zero{0};
    static float constexpr one{1};
    float* const val = predicate ? &one : &zero;
    ITensor* cond =
        n.addConstant(scalarDims, DataType::kINT32, val, 1})->getOutput(0);
    auto* cast = n.addIdentity(cond);
    cast->setOutputType(0, DataType::kBOOL);
    cast->getOutput(0)->setType(DataType::kBOOL);
    return cast->getOutput(0);
}

IBuilder* builder = createInferBuilder(gLogger);
INetworkDefinition& n = *builder->createNetworkV2(0U);
auto x = n.addInput("x", DataType::kFLOAT, Dims{1, {5}});
auto y = n.addInput("y", DataType::kFLOAT, Dims{1, {5}});
ITensor* cond = addCondition(n, true);
auto* simpleIf = n.addIfConditional();
simpleIf->setCondition(*cond);

// 加入 input layer 標示進入 true / false 分支的邊界
x = simpleIf->addInput(*x)->getOutput(0);
y = simpleIf->addInput(*y)->getOutput(0);

auto* trueSubgraph = n.addElementWise(*x, *y, ElementWiseOperation::kSUM)->getOutput(0);
auto* falseSubgraph = n.addElementWise(*x, *y, ElementWiseOperation::kSUB)->getOutput(0);
auto* output = simpleIf->addOutput(*trueSubgraph, *falseSubgraph)->getOutput(0);
n.markOutput(*output);
```

（官方原文 `addConstant(...)` 該行的大括號有排版問題，此處保留原樣，實際撰寫時請補上 `Weights{...}` 的正確寫法。）

### 12.5.2 從 PyTorch 匯出

下例示範把 script 化的 PyTorch 程式匯出成 ONNX；`sum_even` 內是「巢狀在迴圈中的 if-conditional」：

```python
import torch.onnx
import torch
import tensorrt as trt
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
EXPLICIT_BATCH = 1 << (int)(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

@torch.jit.script
def sum_even(items):
    s = torch.zeros(1, dtype=torch.float)
    for c in items:          # 迴圈
        if c % 2 == 0:       # 迴圈內的條件
            s += c
    return s

class ExampleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, items):
        return sum_even(items)

def build_engine(model_file):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(EXPLICIT_BATCH)
    config = builder.create_builder_config()
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(model_file, 'rb') as model:
        assert parser.parse(model.read())
        return builder.build_engine(network, config)

def export_to_onnx():
    items = torch.zeros(4, dtype=torch.float)
    example = ExampleModel()
    torch.onnx.export(example, (items), "example.onnx", verbose=False,
                      opset_version=13, enable_onnx_checker=False,
                      do_constant_folding=True)

export_to_onnx()
build_engine("example.onnx")
```

---
上一篇：[[TRT1050-DG-Ch11-WorkingWithLoops]]｜索引：[[tensorRT/v10.5.0/DeveloperGuide/_index|索引]]｜下一篇：[[TRT1050-DG-Ch13-WorkingWithDLA]]
