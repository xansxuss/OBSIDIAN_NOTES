---
title: cuDNN Samples 解析 - RNN_v8.0（RNN/LSTM/GRU cuDNN v8新版API）
source: cudnn_samples_v9/RNN_v8.0/RNN_example.cu
author: NVIDIA
published:
created: 2026-12-11
description: cuDNN v8新版RNN API，統一處理RNN(ReLU/Tanh)/LSTM/GRU三種循環神經網路cell類型，含動態建構cudnnBuildRNNDynamic、權重/暫存空間大小查詢、雙向/多層/dropout等進階設定
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDNN
tags:
  - NVIDIA
  - cuDNN
  - RNN
  - LSTM
  - GRU
  - sample-code
---

# RNN_v8.0——RNN/LSTM/GRU cuDNN v8 新版 API

> 延續 [[cuDNN-03-multiHeadAttention]] 對序列模型加速 API 的介紹，本範例是 cuDNN 對**循環神經網路（RNN）**家族——涵蓋最基本的 RNN、LSTM（長短期記憶網路）、GRU（門控循環單元）——提供的統一加速 API，且特別是改版後的 v8 版本（函式名稱帶 `_v8` 後綴），相較舊版 API 做了介面簡化與彈性提升。

## 一、單一描述符統一三種 Cell 類型：`cellMode`

```c
typedef enum {
    cellMode = CUDNN_RNN_RELU;  // 單閘(single-gate)RNN,搭配ReLU啟用函式
    cellMode = CUDNN_RNN_TANH;  // 單閘RNN,搭配Tanh啟用函式
    cellMode = CUDNN_LSTM;      // 四閘(four-gate) LSTM,無peephole連接
    cellMode = CUDNN_GRU;       // 三閘(three-gate) GRU
} cudnnRNNMode_t;
```
README 清楚說明了這四種 cell 類型在「閘（gate）」數量上的差異：基本 RNN 只有一個運算閘（直接套用啟用函式）；LSTM 有四個閘（遺忘閘、輸入閘、候選值、輸出閘，用以解決長序列梯度消失問題）；GRU 則是 LSTM 的簡化版（三個閘，合併了部分 LSTM 的閘控邏輯，參數量較少但表達力通常相近）。cuDNN 用同一組 API 搭配不同的 `cellMode` 列舉值統一處理這三種架構，應用程式不需要為每種 cell 類型分別呼叫不同的函式家族。

## 二、描述符設定：`cudnnSetRNNDescriptor_v8`

```cpp
cudnnErrCheck(cudnnSetRNNDescriptor_v8(rnnDesc,
    algorithm, cellMode, biasMode, dirMode, inputMode,
    dataType, mathPrecision, mathType,
    inputSize, hiddenSize, projSize, numLayers, dropoutDesc, auxFlags));
```
一個描述符涵蓋了 RNN 的完整超參數空間：`dirMode`（單向/雙向，雙向 RNN 會同時從序列頭尾兩個方向各跑一次再合併結果，常見於非自迴歸任務如命名實體辨識）、`numLayers`（堆疊層數）、`projSize`（LSTM 專屬的輸出投影維度，用於在不增加隱藏狀態維度的前提下調整輸出維度，降低參數量）、`algorithm`（`CUDNN_RNN_ALGO_STANDARD`/`PERSIST_STATIC`/`PERSIST_DYNAMIC` 三種底層實作策略，對小隱藏層維度的場景 `PERSIST` 系列演算法透過把權重常駐在晶片上快取可以有效提升效能）。

## 三、動態建構：`cudnnBuildRNNDynamic`

```cpp
cudnnErrCheck(cudnnBuildRNNDynamic(cudnnHandle, rnnDesc, miniBatch));
```
這是 v8 版 API 相較舊版的一個重要改進：舊版 cuDNN RNN API 要求在建立描述符時就固定批次大小（miniBatch），一旦應用程式需要處理不同批次大小的輸入（例如推論服務中請求的批次大小會隨流量動態變化），就必須重新建立整個描述符；v8 版把「批次大小」獨立成 `cudnnBuildRNNDynamic` 這個單獨步驟，讓同一個已設定好其他超參數的 `rnnDesc` 可以針對不同的 `miniBatch` 快速重新建構，而不需要重設整組超參數。

## 四、緩衝區大小查詢：權重空間 + 暫存空間

```cpp
cudnnErrCheck(cudnnGetRNNWeightSpaceSize(cudnnHandle, rnnDesc, &weightSpaceSize));
cudnnErrCheck(cudnnGetRNNTempSpaceSizes(cudnnHandle, rnnDesc, fwdMode, xDesc, &workSpaceSize, &reserveSpaceSize));
```
延續 cuDNN 一貫的「先查詢所需緩衝區大小，應用程式自行配置後再執行實際運算」設計模式（對照 [[cuDNN-01-conv_sample]] 的 `cudnnGetConvolutionForwardWorkspaceSize`、[[cuDNN-03-multiHeadAttention]] 的 `cudnnGetMultiHeadAttnBuffers`）——`weightSpaceSize` 是所有層、所有閘的權重矩陣總大小，`workSpaceSize`/`reserveSpaceSize` 則依 `fwdMode`（推論或訓練）而有不同需求，訓練模式需要額外的 `reserveSpace` 保留前向傳播的中間結果供反向傳播使用。

## 五、三大核心運算 API

```cpp
cudnnErrCheck(cudnnRNNForward(cudnnHandle, rnnDesc, fwdMode, devSeqLengths,
    xDesc, x, yDesc, y, hDesc, hx, hy, cDesc, cx, cy,
    weightSpaceSize, weightSpace, workSpaceSize, workSpace, reserveSpaceSize, reserveSpace));

cudnnErrCheck(cudnnRNNBackwardData_v8(cudnnHandle, rnnDesc, devSeqLengths, ...));
// 註解特別提醒: cudnnRNNBackwardWeights 是用"累加(add)"的方式寫入dw緩衝區,而非覆寫——
// 這代表呼叫前dw緩衝區必須先歸零,否則累積多次呼叫的結果會疊加出錯誤的梯度值
// cudnnRNNBackwardWeights adds to the data in dw.
cudnnErrCheck(cudnnRNNBackwardWeights_v8(cudnnHandle, rnnDesc, devSeqLengths, ...));
```
`cy`（cell state 輸出，僅 LSTM 有）與 `hy`（hidden state 輸出，所有 cell 類型共通）的區分在程式碼的條件判斷中隨處可見（`if (cellMode == CUDNN_LSTM)` 才處理 cell state 相關邏輯）——這反映了 LSTM 相較 RNN/GRU 多了一條獨立的「細胞狀態」資訊通道，是它能有效保留長期記憶的架構關鍵。`cudnnRNNBackwardWeights` 的「累加而非覆寫」這個設計細節容易被忽略但實務上很重要：多層/多個時間步共享同一份權重時，反向傳播本就需要把各個時間步對該權重的梯度貢獻加總起來，所以 API 設計上直接做累加語意，但也要求呼叫端自行負責緩衝區歸零的初始化責任。

## 六、正確性驗證：checksum 比對

README 提供 `golden_1.txt`~`golden_4.txt` 四組不同超參數組合（涵蓋 RNN/LSTM/GRU 等不同 `cellMode`）的預期 checksum 結果與對應的 GFLOPS 效能數據，搭配 `compare.py` 腳本自動比對——這是比 [[cuDNN-03-multiHeadAttention]] 的 numpy/autograd 逐元素比對更輕量的驗證方式（只比對輸出張量的單一 checksum 總和，而非完整的張量內容），適合快速的迴歸測試，但無法像完整比對那樣精確定位錯誤發生在輸出的哪個位置。

## 相關筆記

- [[cuDNN-01-conv_sample]]（cuDNN 一貫的「查詢緩衝區大小 → 應用程式配置記憶體 → 執行運算」設計模式起點）
- [[cuDNN-03-multiHeadAttention]]（cuDNN 對 Transformer 注意力機制的對應專用 API，可與本篇的 RNN/LSTM/GRU API 對照理解兩代序列建模架構在底層加速設計上的差異與相似之處）
