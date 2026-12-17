---
title: TensorRT 10.5 範例解析 - sampleOnnxMNIST
source: /opt/nvidia/TensorRT/samples/sampleOnnxMNIST/sampleOnnxMNIST.cpp
author: NVIDIA
published:
created: 2026-12-11
description: TensorRT官方Hello World範例，ONNX解析器parseFromFile()建構MNIST手寫數字分類引擎，PGM讀取、Softmax後處理、FP16/BF16/INT8建構旗標
categorization: processor_architecture/GPU/nvidia/tensorRT/v10.5.0/samples
tags:
  - TensorRT
  - tensorrt-10.5.0
  - sample-code
  - ONNX
  - MNIST
  - HelloWorld
---

# sampleOnnxMNIST 原始碼解析

> 檔案：`sampleOnnxMNIST.cpp`＋`README.md`。官方標題為「TensorRT 的 Hello World」——是 TensorRT ONNX 工作流程**最基礎、最標準**的範例，前面幾篇範例（[[TRT1050-SMP-05-IOFormats]]、[[TRT1050-SMP-06-NamedDimensions]]、[[TRT1050-SMP-07-NonZeroPlugin]]）都以本篇的「ONNX 解析→建構引擎→推論」骨架為基礎，額外疊加各自的進階主題。

## 一、標準五步驟骨架——後續範例共用的建構流程

```cpp
auto builder = SampleUniquePtr<IBuilder>(createInferBuilder(logger));
auto network = SampleUniquePtr<INetworkDefinition>(builder->createNetworkV2(0));
auto config = SampleUniquePtr<IBuilderConfig>(builder->createBuilderConfig());
auto parser = SampleUniquePtr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, logger));
parser->parseFromFile(onnxFile, severity);
...
SampleUniquePtr<IHostMemory> plan{builder->buildSerializedNetwork(*network, *config)};
mEngine = deserializeCudaEngine(plan->data(), plan->size());
```
這五個物件（`Builder`→`NetworkDefinition`→`BuilderConfig`→`Parser`→`Engine`）的建立順序，是本系列幾乎每一篇範例都遵循的標準樣板——先建立空的網路定義容器，用 ONNX 解析器把模型檔案「灌入」網路定義，再交給建構器依設定編譯成最終引擎。

## 二、`FP16`/`BF16`/`INT8` 三種精度旗標並列

```cpp
if (mParams.fp16) { config->setFlag(BuilderFlag::kFP16); }
if (mParams.bf16) { config->setFlag(BuilderFlag::kBF16); }
if (mParams.int8) { config->setFlag(BuilderFlag::kINT8); samplesCommon::setAllDynamicRanges(network.get(), 127.0F, 127.0F); }
```
本篇是系列中**首次同時展示三種精度旗標**的範例：`kFP16`（半精度浮點）、`kBF16`（Brain Float16，與 FP16 同樣是 16 位元但指數位元更多、尾數位元更少，犧牲精度換取更大的數值範圍，在訓練/推論穩定性上常優於 FP16，是較新一代 GPU 架構支援的格式）、`kINT8`（搭配 `setAllDynamicRanges()` 統一設定簡化版動態範圍，與 [[TRT1050-SMP-04-INT8API]] 展示的「逐張量精細設定」API 相對，是最簡化的全域統一範圍設定方式）——三者可以各自獨立開啟，`config->setFlag()` 可疊加多個旗標讓建構器自行決定每層使用哪種精度（`kFP16`/`kBF16`/`kINT8` 旗標只是「允許」使用該精度，不是強制整個網路都用該精度）。

## 三、PGM 格式讀取與 ASCII 視覺化

```cpp
readPGMFile(locateFile(std::to_string(mNumber) + ".pgm", mParams.dataDirs), fileData.data(), inputH, inputW);
sample::gLogInfo << (" .:-=+*#%@"[fileData[i] / 26]) << (((i + 1) % inputW) ? "" : "\n");
...
hostDataBuffer[i] = 1.0 - float(fileData[i] / 255.0);
```
- **PGM**（Portable GrayMap，一種極簡單的純文字/二進位灰階影像格式，常用於測試資料因其格式簡單不需額外函式庫解碼）：`readPGMFile()` 讀出每個像素的 8 位元灰階值（0~255）。
- **ASCII 視覺化**：`" .:-=+*#%@"[fileData[i] / 26]` 是一個巧妙的技巧——把 0~255 的像素值除以 26（約略對應 10 個字元的梯度），索引到一個「由淺到深」排列的字元字串（空白→句點→冒號→...→`@`），在終端機上用純文字字元的視覺密度模擬灰階深淺，讓使用者不需圖形界面就能在終端機直接「看到」輸入的手寫數字大致形狀。
- **正規化與反轉**：`1.0 - float(fileData[i] / 255.0)`——先把像素值正規化到 `[0,1]` 區間，再用 `1.0 -` 反轉（MNIST 原始資料通常是黑底白字，PGM 讀出的灰階值與模型訓練時期望的慣例可能相反，需要反轉對齊）。

## 四、`verifyOutput()`——手動 Softmax 與信心度驗證

```cpp
float sum{0.0F};
for (int i = 0; i < outputSize; i++) { output[i] = exp(output[i]); sum += output[i]; }
for (int i = 0; i < outputSize; i++)
{
    output[i] /= sum;
    val = std::max(val, output[i]);
    if (val == output[i]) idx = i;
}
return idx == mNumber && val > 0.9F;
```
網路本身輸出的是**未正規化的 logits**（原始分數，`Plus214_Output_0` 這個輸出層名稱顯示模型最後一層只是加法/全連接層，沒有內建 Softmax），應用端手動計算 **Softmax**（`exp(x)` 後除以總和，把任意實數分數轉換成總和為 1 的機率分佈）——這是許多分類模型的標準做法：把 Softmax 留給推論應用端計算而非烘焙進模型本身，可以讓模型在某些部署情境下（如只需要 argmax 最大值索引，不需要真正機率值時）省去額外運算。驗證邏輯要求預測類別（`idx`，機率最大值的索引）必須等於實際選中的數字（`mNumber`），且信心度必須超過 90%（`val > 0.9F`）才算成功。

## 五、與其他範例的關係

- 本篇是系列範例建構流程的共用骨架基礎；格式/精度進階主題見 [[TRT1050-SMP-05-IOFormats]]（`setAllowedFormats()`）、[[TRT1050-SMP-04-INT8API]]（逐張量動態範圍設定）。
- 使用相同 MNIST 測試資料與 PGM 讀取邏輯的範例見 [[TRT1050-SMP-07-NonZeroPlugin]]。

## 相關筆記

- [[TRT1050-SMP-05-IOFormats]]
- [[TRT1050-SMP-04-INT8API]]
- [[TRT1050-SMP-07-NonZeroPlugin]]
