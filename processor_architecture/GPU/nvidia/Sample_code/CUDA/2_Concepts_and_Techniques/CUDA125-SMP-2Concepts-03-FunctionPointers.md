---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/FunctionPointers
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/FunctionPointers/FunctionPointers_kernels.cu, FunctionPointers.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 用裝置端函式指標表(function pointer table)在host端動態選擇Sobel/Box濾波器與Threshold點運算，cudaMemcpyFromSymbol取出裝置端位址
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - FunctionPointers
  - ImageProcessing
  - Sobel
---

# 2_Concepts_and_Techniques/FunctionPointers 原始碼解析

> 檔案：`FunctionPointers_kernels.cu`（裝置端濾波器實作與函式指標機制）＋ `FunctionPointers.cpp`（host端：OpenGL顯示 Sobel 邊緣偵測效果）。這是 [[CUDA125-SMP-0Intro-27-simpleSeparateCompilation]] 介紹過的「裝置端函式指標」手法的**進階實戰應用**——用一張函式指標表讓 host 端程式能在執行期動態切換不同的影像濾波演算法，而不需要為每種濾波器各寫一份重複的 kernel。

## 一、函式指標型別與全域函式表——比對照 simpleSeparateCompilation 更完整的模式

```cuda
typedef unsigned char (*blockFunction_t)(unsigned char, unsigned char, ..., int, int);  // 區塊型濾波器(Sobel/Box)
typedef unsigned char (*pointFunction_t)(unsigned char, float);                          // 點運算濾波器(Threshold)

__device__ unsigned char ComputeSobel(unsigned char ul, ...) { ... }   // Sobel邊緣偵測
__device__ unsigned char ComputeBox(unsigned char ul, ...) { ... }     // Box模糊濾波
__device__ unsigned char Threshold(unsigned char in, float thresh) { ... }  // 閾值二值化

__device__ blockFunction_t pComputeSobel = ComputeSobel;   // 裝置端全域變數，持有函式位址
__device__ blockFunction_t pComputeBox = ComputeBox;
__device__ pointFunction_t pComputeThreshold = Threshold;
```
每個濾波器演算法各自實作成一個普通的 `__device__` 函式，接著宣告對應型別的**裝置端全域變數**（`pComputeSobel`/`pComputeBox`/`pComputeThreshold`），把函式位址存進去——這一步本身在裝置端編譯期完成（裝置端程式碼能直接取用自己範圍內函式的位址）。

## 二、cudaMemcpyFromSymbol——把裝置端函式位址「搬運」回host端

```cpp
blockFunction_t h_blockFunction_table[LAST_BLOCK_FILTER];
cudaMemcpyFromSymbol(&h_blockFunction_table[SOBEL_FILTER], pComputeSobel, sizeof(blockFunction_t));
cudaMemcpyFromSymbol(&h_blockFunction_table[BOX_FILTER], pComputeBox, sizeof(blockFunction_t));

pointFunction_t h_pointFunction_table[LAST_POINT_FILTER];
cudaMemcpyFromSymbol(&h_pointFunction_table[THRESHOLD_FILTER], pComputeThreshold, sizeof(pointFunction_t));
```
這是本範例最關鍵的一步：**裝置端的函式位址本身對 host 端程式碼而言是不透明的數值**（host 端無法直接知道裝置端某個函式編譯後實際位於哪個位址），`cudaMemcpyFromSymbol()` 把這個裝置端符號（`pComputeSobel` 等全域變數）的內容，複製一份到 host 端的一般陣列 `h_blockFunction_table[]` 中——host 端現在手上握有一份「函式索引(enum) → 裝置端函式位址」的對照表，但自己完全不需要理解這些位址的實際意義，只需要原封不動地再把它們當成參數傳回裝置端。

## 三、函式指標作為 kernel 參數傳遞——host 端動態選擇

```cuda
__global__ void SobelTex(Pixel *pSobelOriginal, unsigned int Pitch, int w, int h,
                         float fScale, blockFunction_t blockOperation,
                         pointFunction_t pPointOperation, cudaTextureObject_t tex) {
  unsigned char pix00 = tex2D<unsigned char>(tex, ...);
  // ...
  unsigned char result = (*blockOperation)(pix00, pix01, ..., w, h);  // 透過函式指標呼叫，執行期決定究竟呼叫哪個裝置函式
  if (pPointOperation != NULL) {
    tmp = (*pPointOperation)(tmp, 150.0);   // 可選的後處理點運算
  }
}
```
```cpp
// host端：依使用者選擇的濾波器類型，從表中取出對應函式指標，當成一般參數傳給kernel
blockFunction_t blockOperation = h_blockFunction_table[g_SobelDisplayMode];
pointFunction_t pPointOp = h_pointFunction_table[pointOperation];
SobelTex<<<ih, 384>>>(odata, iw, iw, ih, fScale, blockOperation, pPointOp, tex);
```
`SobelTex` kernel 本身只寫一次，但透過 `blockOperation`／`pPointOperation` 這兩個函式指標參數，在**執行期**由 host 端決定要套用 Sobel 邊緣偵測還是 Box 模糊，以及是否加上 Threshold 二值化後處理——這避免了為每一種濾波器組合都各自寫一份幾乎相同的 kernel（只有中間那行濾波運算不同），是函式指標在「策略模式（Strategy Pattern）」上的經典 CUDA 應用。

## 四、與 simpleSeparateCompilation 的對照——同一技巧的不同使用情境

[[CUDA125-SMP-0Intro-27-simpleSeparateCompilation]] 中的 `dMultiplyByTwoPtr`／`dMultiplyByFivePtr` 示範的是「kernel 內部直接宣告裝置端函式指標變數」，選擇邏輯寫死在裝置端程式碼裡；本篇進一步把「選擇哪個函式」這個決策**搬到 host 端**，讓同一個通用的 kernel 外殼能依據 host 端傳入的函式指標參數，動態切換內部實際執行的運算——兩篇合觀完整呈現裝置端函式指標技巧從「裝置端寫死選擇」到「host 端動態傳遞選擇」的使用情境光譜。

## 相關筆記

- [[CUDA125-SMP-0Intro-27-simpleSeparateCompilation]]（裝置端函式指標的基礎語法：typedef + extern __device__ + 動態派送）
- [[CUDA125-SMP-0Intro-15-simpleTexture]]（本篇SobelTex沿用的Texture Object API：cudaTextureObject_t與tex2D取樣）
