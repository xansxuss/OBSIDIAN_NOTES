---
title: cuDNN Samples 筆記索引
source: cudnn_samples_v9/
author: NVIDIA
published:
created: 2026-12-11
description: cuDNN v9官方Samples全部4篇範例筆記總覽，涵蓋卷積/完整LeNet推論/Transformer多頭注意力/RNN-LSTM-GRU
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDNN
tags:
  - NVIDIA
  - cuDNN
  - index
---

# cuDNN Samples 筆記索引

本目錄整理 `/mnt/storage_1/extracted/cudnn_samples_v9/` 下官方提供的全部 4 支範例程式。

## 完成狀態總覽

| 筆記 | 涵蓋範例 | 核心主題 | 狀態 |
|---|---|---|---|
| [[cuDNN-01-conv_sample]] | conv_sample | 卷積前向/反向資料/反向權重三大API、Tensor Core、NCHW/NHWC/NCHW_VECT_C格式、int8量化、演算法效能基準測試 | ✅ 已完成 |
| [[cuDNN-02-mnistCUDNN]] | mnistCUDNN | 完整LeNet網路前向推論(卷積+池化+全連接+ReLU+LRN+Softmax)、FP16三種轉換方式、cudnnFindConvolutionForwardAlgorithm最快演算法搜尋 | ✅ 已完成 |
| [[cuDNN-03-multiHeadAttention]] | multiHeadAttention | Transformer多頭注意力機制專用API、SeqData變長序列描述符、numpy/autograd參考模型比對 | ✅ 已完成 |
| [[cuDNN-04-RNN]] | RNN_v8.0 | RNN/LSTM/GRU統一v8新版API、動態批次建構cudnnBuildRNNDynamic、權重/暫存空間查詢 | ✅ 已完成 |

**合計：4/4 篇範例已全數整理完成。**

## 跨筆記核心觀察

- **「查詢緩衝區大小 → 應用程式自行配置記憶體 → 執行實際運算」是貫穿整個 cuDNN API 的設計慣例**：卷積的 `cudnnGetConvolutionForwardWorkspaceSize`、多頭注意力的 `cudnnGetMultiHeadAttnBuffers`、RNN 的 `cudnnGetRNNWeightSpaceSize`/`cudnnGetRNNTempSpaceSizes` 都遵循同一套模式——cuDNN 本身不負責記憶體配置策略，把這個決定權交還給應用程式（或更上層的深度學習框架記憶體管理器）。
- **「先建立描述符、設定參數，再呼叫運算函式」的物件導向風格**：`cudnnCreateTensorDescriptor`/`cudnnSetConvolutionDescriptor`/`cudnnSetAttnDescriptor`/`cudnnSetRNNDescriptor_v8` 等，把張量形狀、運算超參數等中繼資料從實際運算邏輯中抽離，讓同一組底層運算函式能處理任意形狀與設定組合。
- **混合精度策略的一致作法**：無論是 mnistCUDNN 的 FP16 儲存+FP32 累加，或是 RNN/multiHeadAttention 的 `mathPrecision`/`computePrec` 參數，都體現「用較低精度節省記憶體頻寬與加速運算，但關鍵的累加步驟維持較高精度以避免誤差累積」這個深度學習硬體加速的共通原則。
- **CNN（conv_sample/mnistCUDNN）與序列模型（multiHeadAttention/RNN）在 API 設計哲學上的對照**：CNN 系列範例展示的是「逐層呼叫通用運算 API，應用程式自行串接網路拓撲」；序列模型系列則是 cuDNN 把整個複雜機制（注意力/循環閘控）包裝成單一專用層級的 API，應用程式只需提供超參數與資料，不需理解內部如何拆解成基礎矩陣運算——這反映了 cuDNN 隨著深度學習架構演進，逐漸從「基礎運算元加速函式庫」往「特定架構專用加速層」擴展的發展脈絡。

## 相關筆記

- [[CUDA125-SMP-4Libraries-04-NPPFamily]]（NPP 影像濾波 API，可與本篇卷積/池化等 API 對照理解「傳統影像處理」vs.「深度學習層」在 cuDNN/NPP 兩套函式庫間的設計差異）
- `Sample_code/TensorRT/`（TensorRT 範例筆記，TensorRT 推論引擎底層常依賴 cuDNN 作為部分層的執行後端）
