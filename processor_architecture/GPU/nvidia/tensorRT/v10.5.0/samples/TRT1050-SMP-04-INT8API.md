---
title: TensorRT 10.5 Samples 原始碼解析 - sampleINT8API
source: /opt/nvidia/TensorRT/samples/sampleINT8API/sampleINT8API.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT不經校正器(calibrator)的INT8推論範例，手動用ITensor::setDynamicRange與ILayer::setPrecision/setOutputType設定每張量動態範圍與逐層精度
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - INT8
  - Quantization
  - MixedPrecision
---

# sampleINT8API 原始碼解析

> 檔案：`sampleINT8API.cpp`。示範 TensorRT **不透過 INT8 校正器（calibrator）**、而是**手動提供每個張量的動態範圍**來執行 INT8 推論——適用於已經用量化感知訓練（QAT）或其他方式自行取得每層動態範圍數值的場景，不需要額外跑一輪校正資料集。

## 一、跳過校正器——直接啟用 INT8 模式

```cpp
if (!builder->platformHasFastInt8()) return false;
builder->setFlag(BuilderFlag::kINT8);
builder->setInt8Calibrator(nullptr);   // 不提供校正器
```
一般 INT8 流程需要 `IInt8Calibrator` 跑一輪代表性資料集，統計每層輸出的數值分布範圍才能決定量化尺度（scale）；本範例直接把校正器設為 `nullptr`，改由使用者自行提供動態範圍——若兩者都提供，手動設定的動態範圍會**覆蓋**校正器算出的結果。

## 二、`ITensor::setDynamicRange()`——逐張量手動指定量化範圍

```cpp
// 讀取外部檔案（key=tensor名稱, value=動態範圍數值）
readPerTensorDynamicRangeValue();

// 設定輸入張量的動態範圍
network->getInput(i)->setDynamicRange(-tensorMap.at(input_name), tensorMap.at(input_name));

// 設定每一層輸出張量的動態範圍
network->getLayer(i)->getOutput(j)->setDynamicRange(-tensorMap.at(name), tensorMap.at(name));
```
INT8 量化的核心是把浮點數值範圍 `[-range, range]` 線性映射到 INT8 的 `[-127, 127]`，`setDynamicRange()` 就是直接告訴 TensorRT 這個 `range` 值是多少——範例對稱設定成 `(-value, value)`，代表假設數值分布以 0 為中心；這些動態範圍值的來源（本範例從外部文字檔讀入）通常是訓練時統計得到，或來自量化感知訓練過程中學到的量化參數。

## 三、`ILayer::setPrecision()`/`setOutputType()`——逐層強制指定精度

```cpp
auto layer = network->getLayer(i);
layer->setPrecision(nvinfer1::DataType::kINT8);
for (int j=0; j<layer->getNbOutputs(); ++j) {
  layer->setOutputType(j, nvinfer1::DataType::kFLOAT);
}
```
`setPrecision()` 指定該層**運算**偏好使用的精度（例如強制某一層用 INT8 計算），`setOutputType()` 則可以獨立指定該層**輸出張量**的資料型別（即使運算本身是 INT8，輸出仍可以要求轉換回 FLOAT）——兩者分開設定，讓使用者能精確控制網路中哪些層用高精度（例如數值敏感的第一層/最後一層，常見的混合精度策略）、哪些層用低精度換取速度，常用於偵錯混合精度推論時逐層降級找出精度損失的根源。

## 四、`setStrictTypeConstraints`——精度設定是否被嚴格遵守

```cpp
builder->setStrictTypeConstraints(true);
```
預設情況下，即使手動呼叫了 `setPrecision()`，TensorRT 的建構器仍可能基於效能考量選用不符合指定精度的層實作（找不到對應精度版本，或非指定精度版本效能明顯更好時）；開啟 `setStrictTypeConstraints(true)` 後，只要存在符合指定精度（型別限制）的層實作，就強制使用它，即使效能較差——若完全沒有符合限制的實作可用，TensorRT 仍會退回選用其他可用版本（不會直接建構失敗），此旗標主要用於偵錯與精度驗證場景，而非一般生產部署。

## 五、適用場景與限制

- INT8 推論需要 GPU 運算能力（compute capability）6.1 以上才支援。
- 範例鎖定 ResNet-50 等影像分類 ONNX 模型，但手動動態範圍/精度設定 API 本身是通用的，可套用於任何網路架構。
- 相較校正器方式，手動設定的優點是不需要額外的校正資料集與校正執行時間，缺點是動態範圍數值的準確性完全仰賴使用者自行提供（校正器至少依實際資料統計得出）。

## 相關筆記

- [[TRT1050-SMP-03-DynamicReshape]]
