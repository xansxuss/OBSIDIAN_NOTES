---
title: cuDNN Samples 解析 - conv_sample（卷積前向/反向 API 與演算法效能基準測試）
source: cudnn_samples_v9/conv_sample/conv_sample.cpp
author: NVIDIA
published:
created: 2026-12-11
description: cuDNN卷積層最核心的三個API(前向/反向資料/反向權重)使用範例，含Tensor Core啟用、NCHW/NHWC/NCHW_VECT_C張量格式、int8量化卷積與cudnnFindConvolutionForwardAlgorithm效能基準測試
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDNN
tags:
  - NVIDIA
  - cuDNN
  - Convolution
  - TensorCore
  - sample-code
---

# conv_sample——卷積前向/反向 API 與演算法效能基準測試

> 這是 cuDNN 官方範例中最基礎、也是實務上最常被直接參考的一篇——幾乎所有深度學習框架（PyTorch/TensorFlow 的 CUDA 後端）底層呼叫 cuDNN 做卷積運算時，走的都是本篇範例展示的這三個核心 API。

## 一、卷積三大核心 API

```cpp
// 1. 前向推論(Inference/Forward Pass)
checkCudnnErr(cudnnConvolutionForward(handle_, &alpha, inputTensorDesc, inputData,
    filterDesc, filterData, convDesc, algo, workSpace, workSpaceSize, &beta, outputTensorDesc, outputData));

// 2. 反向傳播對輸入資料的梯度(Backward Data / dgrad，訓練時反向傳到上一層需要)
checkCudnnErr(cudnnConvolutionBackwardData(handle_, &alpha, filterDesc, filterData,
    diffTensorDesc, diffData, convDesc, algo, workSpace, workSpaceSize, &beta, gradTensorDesc, gradData));

// 3. 反向傳播對卷積權重的梯度(Backward Filter / wgrad，訓練時更新本層權重需要)
checkCudnnErr(cudnnConvolutionBackwardFilter(handle_, &alpha, inputTensorDesc, inputData,
    diffTensorDesc, diffData, convDesc, algo, workSpace, workSpaceSize, &beta, gradFilterDesc, gradFilterData));
```
一個完整的卷積層在訓練時需要同時用到這三個方向的運算：前向算出輸出、`BackwardData` 把誤差梯度往回傳給上一層、`BackwardFilter` 算出本層權重該如何更新；純推論場景則只需要 `cudnnConvolutionForward`。本範例透過命令列參數 `-dgrad`/`-wgrad`（省略則預設跑前向）切換測試哪一個方向，方便單獨驗證或效能比較任一方向的運算。

## 二、描述符（Descriptor）建立流程

```cpp
cudnnCreateTensorDescriptor(&cudnnIdesc);       // 輸入張量描述符(N,C,H,W)
cudnnCreateFilterDescriptor(&cudnnFdesc);       // 卷積核(濾波器)描述符(K,C,R,S)
cudnnCreateTensorDescriptor(&cudnnOdesc);       // 輸出張量描述符
cudnnCreateConvolutionDescriptor(&cudnnConvDesc); // 卷積參數描述符(padding/stride/dilation)
```
cuDNN 所有運算都遵循「先建立描述符、設定參數、再呼叫實際運算函式」的固定模式——這組 `cudnnCreateXxxDescriptor()`/`cudnnSetXxxDescriptor()` 的配對，在 cuDNN API 設計中隨處可見，描述符把張量的維度、資料型態、記憶體佈局等中繼資料從實際運算函式中抽離出來，讓同一組運算函式可以處理任意形狀與格式的張量。

## 三、啟用 Tensor Core（`cudnnSetConvolutionMathType`）

```cpp
checkCudnnErr(cudnnSetConvolutionMathType(cudnnConvDesc, CUDNN_TENSOR_OP_MATH));
```
透過命令列 `-mathType1` 啟用，把卷積運算導向 GPU 的 Tensor Core 硬體單元（Volta 架構起開始提供），相較一般 CUDA Core 做浮點乘加，Tensor Core 專門加速混合精度（FP16 輸入/FP32 累加）矩陣乘法運算，在相容的張量格式/資料型態組合下能大幅提升卷積吞吐量——這是深度學習框架能在支援 Tensor Core 的 GPU 上自動獲得數倍加速的底層機制來源。

## 四、張量格式與量化資料型態支援

```
-dataType0: FLOAT(FP32)  -dataType1: HALF(FP16)  -dataType2: INT8x4  -dataType3: INT8x32
-filterFormat0: CUDNN_TENSOR_NCHW(預設)
-filterFormat1: CUDNN_TENSOR_NHWC
-filterFormat2: CUDNN_TENSOR_NCHW_VECT_C(切換為int8x4/int8x32量化卷積測試)
```
本範例完整涵蓋了 cuDNN 支援的資料精度光譜：從一般訓練用的 FP32/FP16，到推論部署常見的 INT8 量化（`NCHW_VECT_C` 格式把 C 維度打包成 4 或 32 個 int8 的向量化記憶體佈局，以利用 INT8 SIMD 指令加速）。README 中也提供了實際對應常見卷積神經網路層（如 ResNet 的 bottleneck 結構 `-c2048 -h7 -w7 -k512 -r1 -s1`）的參數組合範例，可直接作為效能基準測試的起點。

## 五、Strided 卷積的 Fold 技巧（`-fold`）

README 提及：「`-fold` 參數對 strided（步幅大於1）的卷積情境很有用，範例中選用 FFT 演算法僅為示範目的，但此技巧同樣適用於其他演算法」——這指的是 cuDNN 內部可以把輸入資料按步幅「折疊（fold）」重新排列，讓 strided 卷積轉換成等效的 stride=1 卷積搭配預先的資料重排，在某些演算法實作下可以提升快取利用率與吞吐量。

## 六、NCHW ↔ NC/32HW32（量化格式）張量轉換

```
-transformFromNCHW   // 把一般NCHW資料轉換成NC/32H32W格式(32個channel打包成一組,利於int8向量化運算)
-transformToNCHW     // 反向轉換回NCHW
```
這兩組命令列選項示範了 cuDNN 提供的張量格式轉換工具函式，用於在一般訓練/除錯慣用的 NCHW 格式，與推論部署時為了啟用量化加速所需的特殊記憶體佈局格式之間互相轉換——這對需要把一個用 FP32/NCHW 訓練好的模型轉換部署成 INT8 量化推論的工作流程非常實用。

## 相關筆記

- [[cuDNN-02-mnistCUDNN]]（完整網路前向推論範例，實際串接本篇介紹的卷積 API 與池化/全連接/Softmax 等其他層）
- CUDA125-SMP-4Libraries-04-NPPFamily（NPP 的 boxFilterNPP 等濾波器範例，可對照一般影像濾波 vs. 深度學習卷積層在 API 設計上的異同）
