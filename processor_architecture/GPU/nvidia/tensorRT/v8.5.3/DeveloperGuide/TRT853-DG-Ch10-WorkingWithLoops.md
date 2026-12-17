---
title: TensorRT 8.5.3 Developer Guide Ch10 - Working with Loops
source: https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-853/pdf/TensorRT-Developer-Guide.pdf
author: NVIDIA Corporation
published: 2024-04-01
created: 2026-12-12
description: TensorRT 8.5.3 Developer Guide第10章：迴圈邊界層（TripLimit/Iterator/Recurrence/LoopOutput）、形式語意、巢狀迴圈與取代IRNNv2Layer。
categorization: processor_architecture/GPU/nvidia/tensorRT/v8.5.3/DeveloperGuide
tags:
  - TensorRT
  - Loop
  - developer-guide
  - v8-5-3
---

# Ch10 Working with Loops

> 官方 PDF：`TensorRT-Developer-Guide.pdf`（PG-08540-001_v8.5.3）；章號與官方一致。舊版無此章節檔案，本篇為全新補齊。

相關筆記：[[tensorRT]]、[[TRT853-DG-Ch09-ExtendingTensorRTWithCustomLayers]]、[[TRT853-DG-Ch11-WorkingWithConditionals]]

## 本章重點

TensorRT 支援類迴圈（loop-like）結構，適用於遞迴網路：可掃描（scan）輸入 tensor、以遞迴方式定義 tensor，並有「scan outputs」與「last value」兩種輸出形式。

## 10.1 定義迴圈

迴圈由**迴圈邊界層（loop boundary layers）**定義：

| 邊界層 | 功能 |
|--------|------|
| `ITripLimitLayer` | 指定迴圈迭代次數 |
| `IIteratorLayer` | 讓迴圈逐次走訪（iterate）一個 tensor |
| `IRecurrenceLayer` | 指定遞迴定義 |
| `ILoopOutputLayer` | 指定迴圈的輸出 |

- 每個邊界層都繼承 `ILoopBoundaryLayer`，可用 `getLoop()` 取得對應的 `ILoop`；同一個 `ILoop` 的邊界層屬於同一個迴圈。
- 迴圈不變（loop-invariant）的 tensor 可直接在迴圈內使用。資料只能經由 `ILoopOutputLayer` 離開迴圈；唯一允許的回邊（back edge）是 `IRecurrenceLayer` 的第二個輸入。
- 一個迴圈可有多個 `IIteratorLayer`、`IRecurrenceLayer`、`ILoopOutputLayer`，但最多兩個 `ITripLimitLayer`。沒有 `ILoopOutputLayer` 的迴圈沒有輸出，會被 TensorRT 最佳化掉。
- 定義方式：先用 `INetworkDefinition::addLoop` 建立 `ILoop`，再加入邊界層與內部層。

### ITripLimitLayer

- `loop->addTripLimit(t, TripLimit::kCOUNT)`：`t` 為 0D INT32 tensor，指定迭代次數（counted loop）。
- `loop->addTripLimit(t, TripLimit::kWHILE)`：`t` 為 0D Bool tensor，指定是否繼續迭代（while loop），通常是 `IRecurrenceLayer` 的輸出或其衍生計算。
- 每種限制最多一個。

### IIteratorLayer

- `loop->addIterator(t)`：沿 `t` 的軸 0 走訪。例：輸入為 2×3 矩陣（第一列 2 3 5、第二列 4 6 8），第一次迭代輸出 `{2,3,5}`，第二次為 `{4,6,8}`。
- `loop->addIterator(t, axis)`：沿指定軸走訪（`axis=1` 時每次迭代取出一欄）。
- `loop->addIterator(t, axis, reverse)`：`reverse=true` 時以反向順序輸出。

### ILoopOutputLayer

三種輸出形式：

- `loop->addLoopOutput(t, LoopOutput::kLAST_VALUE)`：輸出 `t` 的最後一個值，`t` 必須是 `IRecurrenceLayer` 的輸出。
- `loop->addLoopOutput(t, LoopOutput::kCONCATENATE, axis)`：輸出每次迭代輸入 `t` 的串接。
- `loop->addLoopOutput(t, LoopOutput::kREVERSE, axis)`：類似，但順序反向。
- `kCONCATENATE` 與 `kREVERSE` 需要第二個輸入：一個 0D INT32 shape tensor，指定新輸出維度的長度；以 `ILoopOutputLayer::setInput(1, u)` 設定。

### IRecurrenceLayer

- 第一個輸入指定初始輸出值（必須來自迴圈外部），第二個輸入指定下一個輸出值（通常來自迴圈內部）。

```cpp
ILoop* loop = n.addLoop();
IRecurrenceLayer* iRec = loop->addRecurrence(j);   // 初始值 j
ITensor* i = iRec->getOutput(0);
ITensor* iNext = n.addElementWise(*i, *k,
    ElementWiseOperation::kADD)->getOutput(0);     // i + k
iRec->setInput(1, *iNext);                         // 回邊：下一個值
```

- `IRecurrenceLayer` 的第二個輸入是 TensorRT 唯一允許回邊的地方；移除這類輸入後，剩下的網路必須是無環的。

## 10.2 形式語意（Formal Semantics）

- TensorRT 採**應用式（applicative）語意**：除了 engine 的輸入輸出，沒有可見的副作用。
- 形式語意以 tensor 的**惰性序列（lazy sequence）**為基礎：迴圈每次迭代對應序列的一個元素。
- `IIteratorLayer(X)` 的輸出為 `⟨X[0], X[1], X[2], ...⟩`。
- `IRecurrenceLayer(X, Y)` 的輸出為 `⟨X, Y0, Y1, Y2, ...⟩`。
- `ILoopOutputLayer` 依 `LoopOutput` 種類：`kLAST_VALUE` 輸出 `Xn`；`kCONCATENATE` 輸出 `X0...Xn-1` 的串接（必要時補齊到指定長度）；`kREVERSE` 類似但方向相反。
- n 由迴圈的 `ITripLimitLayer` 決定：counted loop 為迭代次數；while loop 為使判斷式為 false 的最小 n。

## 10.3 巢狀迴圈

- TensorRT 由資料流推斷迴圈的巢狀關係：若迴圈 B 使用迴圈 A 內部定義的值，B 就視為巢狀在 A 內。
- 若迴圈沒有乾淨地巢狀，TensorRT 會拒絕該網路。

## 10.4 限制

- 迴圈若參照超過一個動態維度，可能耗用意外多的記憶體：迴圈內的記憶體配置會把所有動態維度都當成其中的最大值。
- `kLAST_VALUE` 的 `ILoopOutputLayer` 輸入必須是 `IRecurrenceLayer` 的輸出。
- 迴圈 API 只支援 FP32 與 FP16 精度。

## 10.5 用迴圈取代 `IRNNv2Layer`

- `IRNNv2Layer` 自 TensorRT 7.2.1 起已棄用；請改用迴圈 API 組合出遞迴子網路。範例見 `sampleCharRNN` 的 `SampleCharRNNLoop::addLSTMCell`。
- 迴圈 API 可表達一般的遞迴網路，不限於 `IRNNLayer` 與 `IRNNv2Layer` 預先做好的 cell。

## 相關筆記

- [[TRT853-DG-Ch09-ExtendingTensorRTWithCustomLayers]]
- [[TRT853-DG-Ch11-WorkingWithConditionals]]
