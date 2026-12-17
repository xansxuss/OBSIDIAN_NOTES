---
title: cuDNN Samples 解析 - multiHeadAttention（Transformer多頭注意力機制專用API）
source: cudnn_samples_v9/multiHeadAttention/multiHeadAttention.cpp
author: NVIDIA
published:
created: 2026-12-11
description: cuDNN針對Transformer架構提供的多頭注意力機制(Multi-Head Attention)硬體加速API，含SeqData序列資料描述符、前向/反向資料/反向權重三大API，並附numpy/autograd參考模型比對正確性
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDNN
tags:
  - NVIDIA
  - cuDNN
  - Transformer
  - MultiHeadAttention
  - sample-code
---

# multiHeadAttention——Transformer 多頭注意力機制專用 API

> 與 [[cuDNN-01-conv_sample]]、[[cuDNN-02-mnistCUDNN]] 針對卷積神經網路（CNN）的 API 不同，本範例展示的是 cuDNN 針對 **Transformer 架構的核心運算——多頭注意力機制（Multi-Head Attention）**——提供的一整套專用 API，讓這個運算複雜、牽涉多個矩陣乘法與 Softmax 的機制能直接交給硬體加速，而不需要應用程式自行用多次矩陣乘法 API 拼湊。

## 一、注意力描述符：`cudnnSetAttnDescriptor`

```cpp
CHECK_CUDNN_ERR(cudnnSetAttnDescriptor(attn_desc,
    attnMode, nHeads, smScaler, dataType, computePrec, mathType,
    attnDropoutDesc, postDropoutDesc,
    qSize, kSize, vSize, qProjSize, kProjSize, vProjSize, oProjSize,
    qoMaxSeqLength, kvMaxSeqLength, maxBatchSize, maxBeamSize));
```
這個描述符一次性設定了多頭注意力機制的所有超參數：`nHeads`（注意力頭數）、Q/K/V 的原始維度與投影後維度（`qSize`/`kSize`/`vSize`/`qProjSize`/`kProjSize`/`vProjSize`/`oProjSize`，對應 Transformer 論文中的 $d_{model}$、每個頭的維度切分）、`smScaler`（Softmax 前的縮放係數，對應論文中的 $1/\sqrt{d_k}$）、序列長度上限與批次/beam search 大小上限。用一個結構化描述符封裝所有超參數，而非讓應用程式手動組裝一連串矩陣運算，正是 cuDNN 把整個注意力機制當成一個「專用層」提供硬體加速的設計精髓。

## 二、`cudnnGetMultiHeadAttnBuffers`——查詢所需緩衝區大小

```cpp
CHECK_CUDNN_ERR(cudnnGetMultiHeadAttnBuffers(handle, attn_desc, &maxWeights, &maxWkspace, &maxReserve));
```
與卷積 API 的 `cudnnGetConvolutionForwardWorkspaceSize` 同樣的設計慣例：cuDNN 不會自己配置記憶體，而是先讓應用程式查詢這個運算所需的三種緩衝區大小——`maxWeights`（Q/K/V/O 投影矩陣權重）、`maxWkspace`（運算過程中間暫存空間）、`maxReserve`（訓練時反向傳播需要保留的中間結果，推論時可省略，對應程式碼中傳入 `NULL` 的分支）——再由應用程式自行配置好記憶體後傳入實際運算函式。

## 三、序列資料描述符：`cudnnSetSeqDataDescriptor`

```cpp
CHECK_CUDNN_ERR(cudnnSetSeqDataDescriptor(qDesc, dataType, 4, dimA, axes, seqLengthArraySize, seqLengthArray, NULL));
// 分別為 Q、K、V、O 四種序列資料各自建立對應的描述符
```
這個描述符專門用來描述「批次中每個序列可能有不同長度」這個 NLP/序列模型常見的情境（例如一個 batch 裡有不同長度的句子，需要 padding 或 packing）——`seqLengthArray` 記錄每個序列的實際長度，讓底層運算能正確處理變長序列而不浪費算力在 padding 部分上，`axes` 參數則指定張量各維度（batch/beam/seq/feature）在記憶體中的排列順序。

## 四、三大核心運算 API

```cpp
// 前向(推論與訓練共用)
CHECK_CUDNN_ERR(cudnnMultiHeadAttnForward(handle, attn_desc, currIdx, loWinIdx, hiWinIdx,
    devSeqLengthsQO, devSeqLengthsKV, qDesc, queries, residuals, kDesc, keys, vDesc, values,
    oDesc, out, weightSizeInBytes, weights, workSpaceSizeInBytes, workSpace, reserveSizeInBytes, reserveSpace));

// 反向傳播對輸入資料的梯度(訓練用)
CHECK_CUDNN_ERR(cudnnMultiHeadAttnBackwardData(handle, ...));

// 反向傳播對權重的梯度(訓練用)
CHECK_CUDNN_ERR(cudnnMultiHeadAttnBackwardWeights(handle, ...));
```
`currIdx` 參數值得特別注意：當設為 `-1` 代表一次處理整個序列（適合訓練或非自迴歸推論），若設為非負整數則代表只處理序列中的單一時間步（適合自迴歸生成場景，如語言模型逐字生成時每次只需計算新加入的那個 token 對應的注意力輸出，不需要重算整個序列）——程式碼中可以看到在 `currIdx = -1` 與逐步呼叫 `currIdx = %d`（迴圈中遞增）兩種呼叫方式都有示範，對應「一次性編碼」與「自迴歸逐步生成」這兩種 Transformer 推論場景的不同需求。

## 五、正確性驗證：numpy/autograd 參考模型

```
-attnFileDump1   // 把所有輸入/輸出/權重資料存成 q.dat/wk.dat 等文字格式檔案
# 之後用 attn_ref.py（基於 autograd 自動微分套件的 numpy 參考實作）讀入這些檔案,
# 分別計算前向輸出與(若-attnTrain1)反向的dgrad/wgrad,與cuDNN API的輸出結果自動比對
```
這是本範例在正確性驗證上值得學習的做法：準備一個完全獨立、不依賴 cuDNN/CUDA 的 Python 參考實作（用 `autograd` 套件自動微分，而非手動推導反向傳播公式，降低參考實作本身出錯的機率），把硬體加速 API 的輸出結果拿去跟這個「保證正確但慢」的參考實作比對——這是驗證任何硬體加速數值運算 kernel（不只是 cuDNN）正確性的標準方法論，相較肉眼檢查或少量人工計算更可靠。

## 相關筆記

- [[cuDNN-01-conv_sample]]（卷積層的 `cudnnGetConvolutionForwardWorkspaceSize`，與本篇 `cudnnGetMultiHeadAttnBuffers` 的「先查詢緩衝區大小再配置」設計慣例一致）
- [[cuDNN-04-RNN]]（cuDNN 針對另一類序列模型——循環神經網路——提供的專用 API，可與本篇的 Transformer 注意力機制對照理解兩代序列建模技術在底層加速 API 設計上的差異）
