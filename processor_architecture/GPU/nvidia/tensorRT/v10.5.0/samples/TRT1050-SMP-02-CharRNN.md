---
title: TensorRT 10.5 Samples 原始碼解析 - sampleCharRNN
source: /opt/nvidia/TensorRT/samples/sampleCharRNN/sampleCharRNN.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT Layer API逐層手刻LSTM字元級RNN範例，用ILoop/addIterator/addRecurrence/addLoopOutput手動組出LSTM cell的四道gate運算
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - RNN
  - LSTM
  - ILoop
---

# sampleCharRNN 原始碼解析

> 檔案：`sampleCharRNN.cpp`。示範**不透過 ONNX/框架解析器，直接用 TensorRT Layer API 逐層手刻一個 LSTM 網路**——這是理解 TensorRT `ILoop`（迴圈結構，用於支援 RNN 這類具備時間遞迴特性的網路）API 最具體的範例。網路經過字元級（char-level，而非詞級）RNN 訓練於 Tiny Shakespeare 資料集，示範如何用 TensorRT 原生層組件重建 LSTM 的內部數學運算。

## 一、`ILoop`——TensorRT 原生支援遞迴結構的迴圈 API

```cpp
nvinfer1::ILoop* sequenceLoop = network->addLoop();
sequenceLoop->addTripLimit(*sequenceSize, nvinfer1::TripLimit::kCOUNT);

nvinfer1::ITensor* input = sequenceLoop->addIterator(*inputTensors.data)->getOutput(0);
nvinfer1::IRecurrenceLayer* hidden = sequenceLoop->addRecurrence(*inputTensors.hidden);
nvinfer1::IRecurrenceLayer* cell = sequenceLoop->addRecurrence(*inputTensors.cell);
```
`network->addLoop()` 建立一個迴圈結構（本身不是一般意義上的 for 迴圈程式碼，而是 TensorRT 計算圖中的一種特殊子圖，對應到引擎執行期會重複執行固定或動態次數）：
- **`addTripLimit(sequenceSize, kCOUNT)`**：以「計數」模式設定迴圈執行次數（即序列長度），另一種模式 `kWHILE` 則依條件張量動態決定何時停止。
- **`addIterator(data)`**：把一個完整序列張量（例如整個輸入序列）包裝成「每次迭代取出序列中的下一個元素」的來源，是把靜態資料送入迴圈逐步消費的機制。
- **`addRecurrence(初始值)`**：建立一個「遞迴層」——這正是 RNN 的核心：每次迭代的輸出會成為下一次迭代的輸入（透過下方 `setInput(1, ...)` 設定回授邊），`IRecurrenceLayer` 在第一次迭代時用建構時傳入的初始值，之後每次迭代改用上一輪算出的值。

## 二、手刻 LSTM 的四道 Gate 運算——完全用基礎層組件表達數學公式

```cpp
nvinfer1::ITensor* mmInput = network->addMatrixMultiply(*input, kVECTOR, *params.inputWeights, kTRANSPOSE)->getOutput(0);
nvinfer1::ITensor* mmHidden = network->addMatrixMultiply(*hidden->getOutput(0), kVECTOR, *params.recurrentWeights, kTRANSPOSE)->getOutput(0);
nvinfer1::ITensor* mm = network->addElementWise(*mmInput, *mmHidden, kSUM)->getOutput(0);
nvinfer1::ITensor* bias = network->addElementWise(*params.inputBias, *params.recurrentBias, kSUM)->getOutput(0);
nvinfer1::ITensor* gatesICFO = network->addElementWise(*mm, *bias, kSUM)->getOutput(0);
```
LSTM 的標準數學公式 `gates = W_x·x + W_h·h + b_x + b_h`（輸入與隱藏狀態各自矩陣乘法後相加，再加上偏置）在這裡完全展開成四個獨立的 TensorRT 層呼叫——這正是「手刻」的意涵：沒有任何內建的 LSTM 層把這串運算封裝起來，開發者必須自己用 `MatrixMultiply`＋`ElementWise` 組合出數學上等價的計算圖。

```cpp
const auto isolateGate = [&](nvinfer1::ITensor& gates, int gateIndex) -> nvinfer1::ITensor* {
  nvinfer1::ISliceLayer* slice = network->addSlice(gates, {gateIndex * hiddenSize}, {hiddenSize}, {1});
  return addReshape(network, *slice->getOutput(0), {1, {hiddenSize}});
};
nvinfer1::ITensor* i = network->addActivation(*isolateGate(gatesICFO, 0), kSIGMOID)->getOutput(0);
nvinfer1::ITensor* c = network->addActivation(*isolateGate(gatesICFO, 1), kTANH)->getOutput(0);
nvinfer1::ITensor* f = network->addActivation(*isolateGate(gatesICFO, 2), kSIGMOID)->getOutput(0);
nvinfer1::ITensor* o = network->addActivation(*isolateGate(gatesICFO, 3), kSIGMOID)->getOutput(0);
```
`gatesICFO`（命名已暗示四個 gate 的順序：Input/Cell/Forget/Output）是把四個 gate 的計算結果**串接在同一個張量裡**（長度為 `4×hiddenSize`），`isolateGate()` 用 `ISliceLayer` 依索引切出對應段落再 reshape 回單一 gate 的形狀——這種「批次計算後再切片」而非「四個 gate 各自獨立計算」的寫法，是常見的效能優化手法（一次較大的矩陣乘法通常比四次較小的矩陣乘法更有效率，充分利用 GPU 平行度）。四個 gate 各自套用對應的標準 LSTM 啟動函式（input/forget/output gate 用 Sigmoid，cell candidate 用 Tanh）。

```cpp
nvinfer1::ITensor* C = network->addElementWise(
    network->addElementWise(*f, *cell->getOutput(0), kPROD)->getOutput(0),   // f * C_{t-1}
    network->addElementWise(*i, *c, kPROD)->getOutput(0),                     // i * C~_t
    kSUM)->getOutput(0);                                                      // C_t = f*C_{t-1} + i*C~_t
nvinfer1::ITensor* H = network->addElementWise(*o,
    network->addActivation(*C, kTANH)->getOutput(0), kPROD)->getOutput(0);   // H_t = o * tanh(C_t)

cell->setInput(1, *C);     // 遞迴回授：這一輪算出的 cell state 成為下一輪的輸入
hidden->setInput(1, *H);   // 遞迴回授：這一輪算出的 hidden state 成為下一輪的輸入
```
標準 LSTM 的 cell state／hidden state 更新公式（`C_t = f⊙C_{t-1} + i⊙C̃_t`、`H_t = o⊙tanh(C_t)`）逐項對應到 `addElementWise(..., kPROD/kSUM)` 呼叫；關鍵的**遞迴閉環**在 `cell->setInput(1, *C)`／`hidden->setInput(1, *H)`——`IRecurrenceLayer` 有兩個輸入槽：槽 0 是初始值（建構時傳入），槽 1 是「每輪迭代的新值」，這裡把本輪算出的 `C`/`H` 接回槽 1，讓下一輪迭代讀到的 `hidden->getOutput(0)`/`cell->getOutput(0)` 正是上一輪的結果——這就是 RNN 遞迴依賴在 TensorRT 計算圖中的具體實現方式。

## 三、`addLoopOutput`——決定迴圈的輸出收集方式

```cpp
nvinfer1::ILoopOutputLayer* outputLayer = sequenceLoop->addLoopOutput(*H, nvinfer1::LoopOutput::kCONCATENATE);
outputLayer->setInput(1, *params.maxSequenceSize);
nvinfer1::ITensor* hiddenOut = sequenceLoop->addLoopOutput(*hidden->getOutput(0), nvinfer1::LoopOutput::kLAST_VALUE)->getOutput(0);
nvinfer1::ITensor* cellOut = sequenceLoop->addLoopOutput(*cell->getOutput(0), nvinfer1::LoopOutput::kLAST_VALUE)->getOutput(0);
```
`LoopOutput::kCONCATENATE`（把每一輪迭代的輸出**串接**成一個完整序列，`setInput(1, maxSequenceSize)` 指定串接後的長度上限）用於需要「每個時間步都要輸出」的場景（例如本範例的字元輸出序列）；`LoopOutput::kLAST_VALUE`（只取**最後一輪**的值）用於只需要「迴圈跑完後的最終狀態」的場景（例如本範例把最終 hidden/cell state 作為下一次呼叫 `addLSTMCell()` 的初始狀態，見下）——同一個 `ILoop` 可以同時有多個不同收集模式的輸出，依各自用途選用。

## 四、`SampleCharRNNLoop::addLSTMLayers()`——堆疊多層 LSTM Cell

README 的 Changelog 提到「2024年1月移除了舊的 `RNNv2Layer` 實作，改為完全使用 `ILoop`」，顯示 TensorRT 的 RNN 支援經歷過 API 世代交替：早期版本有專用的 `RNNv2Layer` 直接內建 LSTM/GRU 運算，新版本則統一改用更通用、更靈活的 `ILoop`／`IRecurrenceLayer` 組合手刻（犧牲一些便利性換取更大的彈性與對新架構的適應力）。`addLSTMLayers()` 呼叫多次 `addLSTMCell()`（每次對應一層 LSTM），上一層的輸出 `H`/`C` 作為下一層的輸入，疊出範例描述的「兩層堆疊 LSTM」架構。

## 五、與其他範例/文件的關係

- `ILoop`/`IRecurrenceLayer`/`ILoopOutputLayer` 的官方概念說明見既有 TensorRT 10.5.0 Developer Guide「Working with Loops」章節（`TRT1050-DG-Ch11-WorkingWithLoops.md`）。
- Layer API 手動建構網路（而非 ONNX 解析）的基礎模式，另見本系列 [[TRT1050-SMP-01-AlgorithmSelector]]（該範例走 ONNX 解析路徑，可對照兩種網路建構方式的差異）。

## 相關筆記

- [[TRT1050-SMP-01-AlgorithmSelector]]
