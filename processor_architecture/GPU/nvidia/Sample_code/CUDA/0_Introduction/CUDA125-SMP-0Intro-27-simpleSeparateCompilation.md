---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleSeparateCompilation
source: cuda-samples-12.5/Samples/0_Introduction/simpleSeparateCompilation/simpleSeparateCompilation.cu, simpleDeviceLibrary.cu/cuh
author: NVIDIA
published:
created: 2026-12-11
description: 示範CUDA 5.0+的分離編譯(separate compilation)/裝置端連結，__device__函式跨.cu檔宣告，以及裝置端函式指標在kernel中的動態呼叫
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - SeparateCompilation
  - DeviceLinking
  - DeviceFunctionPointer
---

# 0_Introduction/simpleSeparateCompilation 原始碼解析

> 檔案：`simpleSeparateCompilation.cu`（主程式）＋ `simpleDeviceLibrary.cu`／`.cuh`（裝置端函式庫）。示範 CUDA 5.0 引入的 **分離編譯（separate compilation）與裝置端連結（device linking）**——讓 `__device__` 函式可以定義在**不同的 `.cu` 檔案**中，個別編譯成目標檔後，由一個額外的**裝置端連結（device link）**步驟組合在一起，取代早期 CUDA 要求所有 `__device__`／`__global__` 相關程式碼必須位於同一個編譯單元（translation unit）的限制。

## 一、裝置端函式庫——跨檔案的 __device__ 函式宣告

```cuda
// simpleDeviceLibrary.cuh（標頭檔，宣告函式原型）
extern __device__ float multiplyByTwo(float number);
extern __device__ float divideByTwo(float number);
```
```cuda
// simpleDeviceLibrary.cu（實作，獨立編譯的檔案）
__device__ float multiplyByTwo(float number) { return number * 2.0f; }
__device__ float divideByTwo(float number) { return number * 0.5f; }
```
在分離編譯機制出現之前，`__device__` 函式的呼叫端與定義端**必須位於同一個 `.cu` 檔案**（CUDA 編譯模型早期假設每個檔案獨立內聯/編譯所有裝置端程式碼）；有了分離編譯後，`simpleDeviceLibrary.cu` 可以單獨編譯成一份「裝置端函式庫」目標檔，`.cuh` 標頭檔中用 `extern __device__` 宣告函式原型供其他 `.cu` 檔案引用——這讓裝置端程式碼也能像一般 C/C++ 程式碼一樣，依功能切分成多個檔案、多個模組獨立維護與編譯，是撰寫大型 CUDA 程式（多人協作、裝置端函式庫重用）的必要基礎設施。

## 二、裝置端函式指標——動態選擇要套用的運算

```cuda
typedef float (*deviceFunc)(float);   // 裝置端函式指標型別

// 在裝置記憶體中建立指向這兩個跨檔案__device__函式的指標變數：
__device__ deviceFunc dMultiplyByTwoPtr = multiplyByTwo;
__device__ deviceFunc dDivideByTwoPtr = divideByTwo;

__global__ void transformVector(float *v, deviceFunc f, uint size) {
  uint tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < size) {
    v[tid] = (*f)(v[tid]);   // 透過函式指標間接呼叫
  }
}
```
`transformVector` kernel 不直接寫死呼叫 `multiplyByTwo` 或 `divideByTwo`，而是接收一個**函式指標參數** `f`，在 kernel 內部透過 `(*f)(v[tid])` 間接呼叫——這代表同一份 `transformVector` kernel 程式碼，可以透過傳入不同的函式指標，在**執行期**切換要套用哪種運算，而不需要為每種運算各寫一個 kernel。範例中先在裝置記憶體建立兩個全域變數 `dMultiplyByTwoPtr`／`dDivideByTwoPtr`，分別持有指向兩個跨檔案 `__device__` 函式的位址；host 端程式再用 `cudaMemcpyFromSymbol()`（從裝置端的這些全域指標變數讀出實際的函式位址值到 host 變數）取得可以傳給 kernel 的函式指標，據此動態決定要對向量套用「乘以二」還是「除以二」。這種模式類似 C 語言中用函式指標實作的策略模式（strategy pattern），只是場景搬到了裝置端。

## 三、分離編譯的建置流程差異

一般單一 `.cu` 檔案的建置流程是 `nvcc` 一步直接產生可執行檔；啟用分離編譯後，建置流程多了一道**裝置端連結（device link）**步驟：每個 `.cu` 檔案先各自編譯成含有裝置端目標碼的中繼目標檔（`nvcc -dc`，`-dc` 代表 `--device-c`，產生可供裝置端連結的目標檔），再用 `nvcc -dlink` 把這些目標檔中的裝置端符號（如本範例中跨檔案的 `__device__` 函式）解析、連結成一份最終的裝置端目標碼，才繼續走一般的主機端連結流程產生可執行檔——這個額外步驟由官方 `Makefile`／CMake 建置腳本自動處理，使用者通常不需要手動介入，但理解其存在有助於排查「跨檔案呼叫 `__device__` 函式時出現連結錯誤（undefined reference）」這類問題。

## 相關筆記

- [[CUDA125-SMP-0Intro-24-cppIntegration]]（跨檔案連結概念的host端對照：extern "C" 解決的是host端C++名稱修飾問題，本篇解決的是裝置端程式碼跨檔案連結的問題，兩者性質不同但精神相通）
