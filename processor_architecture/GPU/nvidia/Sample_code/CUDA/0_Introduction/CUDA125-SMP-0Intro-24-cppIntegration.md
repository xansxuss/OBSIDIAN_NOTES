---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/cppIntegration
source: cuda-samples-12.5/Samples/0_Introduction/cppIntegration/cppIntegration.cu, main.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 示範.cu檔與一般.cpp檔用extern "C"跨語言連結邊界協作，以及CUDA內建int2向量型別的使用，CPU端gold reference驗證模式
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CppIntegration
  - ExternC
  - VectorTypes
  - GoldReference
---

# 0_Introduction/cppIntegration 原始碼解析

> 檔案：`cppIntegration.cu`（CUDA 部分）＋ `cppIntegration_gold.cpp`（CPU 參考實作）＋ `main.cpp`（一般 C++ 進入點）。示範如何把 CUDA 程式碼整合進**既有的、以一般 C++ 檔案為主的專案**中——用 `extern "C"` 跨越 `.cpp` 與 `.cu` 檔案之間的連結邊界，並透過 CPU 端的「黃金參考（gold reference）」實作驗證 GPU 運算結果的正確性，是撰寫可測試、可驗證 CUDA 程式的標準模式。

## 一、檔案職責切分——main.cpp／cppIntegration.cu／_gold.cpp 三方協作

```
main.cpp              — 一般 C++ 進入點（int main()），不含任何CUDA專屬語法
cppIntegration.cu      — 含有 __global__ kernel 與呼叫它們的 runTest()，用nvcc編譯
cppIntegration_gold.cpp — 純CPU、純C++實作的「正確答案」參考函式，用一般C++編譯器編譯
```
這種切分讓**一般 C++ 編譯器完全不需要知道 CUDA 語法**（`main.cpp` 中只看得到一般函式呼叫，看不到 `__global__`／`<<<...>>>`），只有 `.cu` 檔案需要 `nvcc` 處理——這是把 CUDA 加速模組嵌入既有大型 C++ 專案、同時把 CUDA 相依性侷限在少數檔案內的常見手法，與 [[CUDA125-SMP-0Intro-23-simpleMPI]] 中「MPI 與 CUDA 程式碼分離」的精神類似：都是用檔案邊界隔離不同工具鏈的程式碼。

## 二、extern "C"——跨越 C++ 名稱修飾（name mangling）的邊界

```cuda
// cppIntegration.cu 中：
extern "C" void computeGold(char *reference, char *idata, const unsigned int len);
extern "C" bool runTest(const int argc, const char **argv, char *data, int2 *data_int2, unsigned int len);
```
```cpp
// main.cpp 中：
extern "C" bool runTest(const int argc, const char **argv, char *data, int2 *data_int2, unsigned int len);
...
bool result = runTest(argc, (const char **)argv, data, data_int2, len);  // 直接當一般函式呼叫
```
C++ 編譯器預設會對函式名稱做**名稱修飾（name mangling）**——把函式簽章（參數型別、所屬命名空間等資訊）編碼進符號名稱中，以支援函式多載（overloading）。問題是：**如果 `.cpp` 檔案與 `.cu` 檔案各自獨立編譯成目標檔，兩邊編譯器對同一個函式名稱做的名稱修飾可能不一致**（尤其當兩邊用的是不同版本的編譯器，如一般 `g++` 與 `nvcc` 底層呼叫的 host 編譯器）。`extern "C"` 這個宣告告訴編譯器：「這個函式用 C 語言的連結慣例（無名稱修飾）」——只要**呼叫端**（`main.cpp`）與**定義端**（`cppIntegration.cu`）都用 `extern "C"` 宣告同一個函式原型，連結器（linker）就能在不同目標檔之間正確找到對應的符號，無論兩邊各自用什麼編譯器編譯。

## 三、CUDA 內建向量型別——int2

```cuda
__global__ void kernel2(int2 *g_data) {
  const unsigned int tid = threadIdx.x;
  int2 data = g_data[tid];      // 一次讀取兩個int (.x 與 .y)
  g_data[tid].x = data.x - data.y;
}
```
`int2` 是 CUDA 內建的向量型別之一（同系列還有 `int3`/`int4`/`float2`/`float4`等），本質是一個含有 `.x`／`.y`（`int2`）或更多分量的結構體，但編譯器會盡可能把它編譯成**單一次記憶體交易（transaction）**讀取多個分量，而非分開多次讀取——在記憶體頻寬受限的場合，用向量型別一次搬運多筆相鄰資料，能比多次個別存取更有效利用記憶體頻寬（類似概念也出現在影像/訊號處理中常見的「每個執行緒處理4個像素」最佳化手法）。本範例單純示範在一般 C++ 檔案的函式簽章中也能正常使用這些 CUDA 內建型別（`int2 *data_int2` 參數同時出現在 `main.cpp` 與 `.cu` 檔案中），只要相關標頭檔（`vector_types.h`，通常透過 `cuda_runtime.h` 間接引入）被正確引用即可。

## 四、Gold Reference——CPU 端驗證模式

```cpp
// cppIntegration_gold.cpp：純CPU、純C++實作同樣的運算邏輯
extern "C" void computeGold(char *reference, char *idata, const unsigned int len) {
  for (unsigned int i = 0; i < len; ++i) reference[i] = idata[i] - 10;  // 與GPU kernel邏輯一致
}
```
`computeGold()`／`computeGold2()` 用簡單、直觀、容易驗證正確性的 CPU 迴圈實作出與 GPU kernel **邏輯完全相同**的運算，產生一份「正確答案」（gold reference）；`runTest()` 中會把 GPU 運算結果與這份 CPU 計算出的參考結果逐一比對，確認兩者一致才算測試通過。這是撰寫任何 GPU 加速程式時的標準驗證模式——先用簡單、信得過的序列實作建立正確性基準，再拿平行化後的 GPU 版本與之比對，能快速抓出平行化過程中引入的邏輯錯誤（索引算錯、競爭條件等）。

## 相關筆記

- [[CUDA125-SMP-0Intro-23-simpleMPI]]（跨工具鏈檔案切分的類似精神）
- `foundation/programming_language/C_CPP/CPP/namespace`（既有筆記，名稱修飾相關背景）
