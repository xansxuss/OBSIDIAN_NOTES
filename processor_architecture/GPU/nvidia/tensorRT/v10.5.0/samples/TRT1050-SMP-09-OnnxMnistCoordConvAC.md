---
title: TensorRT 10.5 範例解析 - sampleOnnxMnistCoordConvAC
source: /opt/nvidia/TensorRT/samples/sampleOnnxMnistCoordConvAC/sampleOnnxMnistCoordConvAC.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT範例，示範initLibNvInferPlugins()載入官方內建CoordConvAC_TRT外掛解析ONNX自訂層，CoordConv層原理與PyTorch正規化前處理對齊
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - ONNX
  - CoordConv
  - BuiltinPlugin
---

# sampleOnnxMnistCoordConvAC 原始碼解析

> 檔案：`sampleOnnxMnistCoordConvAC.cpp`＋`README.md`。與 [[TRT1050-SMP-08-OnnxMNIST]] 幾乎相同的 MNIST 分類骨架，差異在於本篇的 ONNX 模型含有一個 TensorRT **官方內建外掛**（而非像 [[TRT1050-SMP-07-NonZeroPlugin]] 需要自己實作）才能支援的自訂層——`CoordConv`，是理解「如何讓 ONNX 解析器辨識並載入 TensorRT 官方外掛庫」的範例。

## 一、`CoordConv` 層原理——座標通道增強卷積

CoordConv（Uber AI Labs 2018 年提出的技術）是對標準卷積層的簡單但有效改進：在輸入張量的通道維度**額外附加兩個通道**，分別存放每個像素位置的 x 座標與 y 座標（正規化後的相對座標值）——標準卷積運算本質上是**平移不變**的（卷積核在圖上滑動時看不到自己目前在圖上哪個絕對位置，只關心局部像素內容），而某些任務（物件偵測框座標回歸、需要關心空間位置本身的任務）會因此受限；CoordConv 讓卷積層額外獲得「目前在圖上哪裡」的資訊，常用於分類、偵測、分割等多種網路架構的早期層。

## 二、`CoordConvAC_TRT`——TensorRT 官方內建外掛

```cpp
#if !TRT_WINML
    initLibNvInferPlugins(&sample::gLogger, "");
#endif
```
`initLibNvInferPlugins()` 是 TensorRT 官方提供、用來**初始化並註冊所有官方內建外掛**（包含 `CoordConvAC_TRT`，原始碼位於 TensorRT OSS 儲存庫的 `plugin/coordConvACPlugin/`）到全域 `PluginRegistry` 的 API——這與 [[TRT1050-SMP-07-NonZeroPlugin]] 需要自己撰寫 `NonZeroPluginCreator` 並手動 `registerCreator()` 的流程形成對比：當自訂層是 TensorRT **官方已經實作並內建**的外掛時，應用程式只需呼叫這一行初始化函式，ONNX 解析器在解析模型檔案時遇到對應的自訂運算子節點，就能自動從全域註冊表中找到並插入對應的外掛層，使用者完全不需要自己實作 `IPluginV2`/`IPluginV3` 介面——`TRT_WINML` 巨集的條件判斷是因為 Windows ML 執行環境有自己的外掛管理機制，不需要（或不支援）這個初始化呼叫。

## 三、`PYTORCH_NORMALIZE_MEAN`/`STD`——訓練框架正規化前處理的對齊

```cpp
const float PYTORCH_NORMALIZE_MEAN = 0.1307;
const float PYTORCH_NORMALIZE_STD = 0.3081;
...
hostDataBuffer[i] = ((1.0 - float(fileData[i] / 255.0)) - PYTORCH_NORMALIZE_MEAN) / PYTORCH_NORMALIZE_STD;
```
對照 [[TRT1050-SMP-08-OnnxMNIST]] 單純把像素值正規化到 `[0,1]` 後反轉，本篇多了一步**標準化**（減去平均值、除以標準差）——這兩個數值（`0.1307`/`0.3081`）正是 PyTorch 官方 MNIST 範例訓練腳本中 `transforms.Normalize((0.1307,), (0.3081,))` 使用的統計值（MNIST 訓練集全體像素的平均值與標準差）。這段程式碼點出一個推論部署的重要實務原則：**推論時的前處理必須與訓練時完全一致**——模型訓練時用了什麼正規化/標準化公式，推論應用端的前處理程式碼就必須採用完全相同的公式與參數，否則即使模型本身正確載入，輸入資料分佈與訓練時不一致也會導致預測失準；本篇特別把這兩個常數獨立定義並加註解說明其來源，正是為了讓後續維護者清楚這組「魔術數字」的出處與重要性。

## 四、與其他範例的關係

- 基礎骨架（`Builder`→`Network`→`Config`→`Parser`→`Engine`）、Softmax 後處理、PGM/ASCII 視覺化邏輯完整說明見 [[TRT1050-SMP-08-OnnxMNIST]]（本篇與其逐行對應，只新增上述兩處差異）。
- 自行實作（而非使用官方內建）外掛的完整流程對照見 [[TRT1050-SMP-07-NonZeroPlugin]]。

## 相關筆記

- [[TRT1050-SMP-08-OnnxMNIST]]
- [[TRT1050-SMP-07-NonZeroPlugin]]
