---
title: TensorRT 10.5 Samples 原始碼解析 - sampleDynamicReshape
source: /opt/nvidia/TensorRT/samples/sampleDynamicReshape/sampleDynamicReshape.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT動態輸入尺寸範例，用兩段式網路(前處理Resize引擎+固定尺寸ONNX MNIST推論引擎)串接處理任意解析度輸入，示範OptimizationProfile設定
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - DynamicShapes
  - OptimizationProfile
  - ONNX
---

# sampleDynamicReshape 原始碼解析

> 檔案：`sampleDynamicReshape.cpp`。示範 TensorRT **動態輸入尺寸**（Dynamic Shapes）支援：原始 ONNX MNIST 模型只接受固定 28×28 輸入，本範例額外建立一個「前處理引擎」，接受**任意解析度**的輸入並用 `Resize` 層縮放成模型期望的固定尺寸，兩個引擎串接即可讓整個推論流程支援可變輸入大小。

## 一、兩段式網路架構——前處理引擎 + 固定尺寸推論引擎

```cpp
auto preprocessorNetwork = makeUnique(builder->createNetworkV2(0));
auto input = preprocessorNetwork->addInput("input", DataType::kFLOAT, Dims4{-1, 1, -1, -1});
auto resizeLayer = preprocessorNetwork->addResize(*input);
resizeLayer->setOutputDimensions(mPredictionInputDims);
preprocessorNetwork->markOutput(*resizeLayer->getOutput(0));
```
`Dims4{-1, 1, -1, -1}`——維度值 `-1` 代表「這個維度在建構期未知，執行期才指定」，本例批次大小、高度、寬度三個維度都設為動態（只有通道數固定為 1），`addResize()` 建立一個可以把任意輸入尺寸縮放到 `mPredictionInputDims`（即第二個網路期望的固定尺寸）的層——這個前處理網路本身是一個獨立、極簡的 TensorRT 引擎，職責單一：接收任何尺寸的輸入，輸出固定尺寸的張量。第二個網路則直接用 ONNX 解析器載入標準 MNIST 模型（不需任何修改）。

## 二、`IOptimizationProfile`——動態維度的建構期必要宣告

```cpp
auto profile = builder->createOptimizationProfile();
profile->setDimensions(input->getName(), OptProfileSelector::kMIN, Dims4{1, 1, 1, 1});
profile->setDimensions(input->getName(), OptProfileSelector::kOPT, Dims4{1, 1, 28, 28});
profile->setDimensions(input->getName(), OptProfileSelector::kMAX, Dims4{1, 1, 56, 56});
preprocessorConfig->addOptimizationProfile(profile);
```
凡是網路中含有動態維度（`-1`）的輸入，建構引擎時**必須**提供至少一組 `IOptimizationProfile`，宣告該維度的最小值（`kMIN`）、最常見/最佳化目標值（`kOPT`，TensorRT 主要針對這個尺寸做效能優化）、最大值（`kMAX`）——執行期提供的實際輸入尺寸必須落在 `[kMIN, kMAX]` 範圍內，否則推論會失敗；這組範圍同時也限制了引擎能處理的尺寸上下界，範圍設得越大，建構出的引擎通用性越高但可能犧牲部分效能最佳化空間。

## 三、校正用的獨立 Profile——`setCalibrationProfile`

```cpp
auto profileCalib = builder->createOptimizationProfile();
const int calibBatchSize{256};
profileCalib->setDimensions(input->getName(), OptProfileSelector::kMIN, Dims4{calibBatchSize, 1, 28, 28});
profileCalib->setDimensions(input->getName(), OptProfileSelector::kOPT, Dims4{calibBatchSize, 1, 28, 28});
profileCalib->setDimensions(input->getName(), OptProfileSelector::kMAX, Dims4{calibBatchSize, 1, 28, 28});
preprocessorConfig->setCalibrationProfile(profileCalib);
```
若以 INT8 模式建構，INT8 校正（calibration）過程需要跑固定批次大小的校正資料集來統計每層的動態範圍，這與「執行期允許動態尺寸」的一般推論用途profile 目的不同——因此額外用 `setCalibrationProfile()` 指定一組**三個維度（min/opt/max）都相同、固定為 256 批次**的專用 Profile，僅供校正階段使用，與 `addOptimizationProfile()` 加入的執行期一般 Profile 是兩個獨立機制。

## 四、與其他範例/文件的關係

- 動態尺寸與 `IOptimizationProfile` 概念的官方完整說明見既有 TensorRT 10.5.0 Developer Guide「Working with Dynamic Shapes」章節（`TRT1050-DG-Ch09-WorkingWithDynamicShapes.md`）。
- 兩段式引擎串接（前處理+主推論）的設計模式，與 DeepStream 管線中常見的「`nvdspreprocess`+`nvinfer`」拓撲在概念上相通：都是把輸入正規化從主模型的職責中切分出來，成為獨立、可重用的模組。

## 相關筆記

- [[TRT1050-SMP-02-CharRNN]]
