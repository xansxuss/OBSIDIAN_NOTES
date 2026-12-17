---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/c++11_cuda
source: cuda-samples-12.5/Samples/0_Introduction/c++11_cuda/c++11_cuda.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範裝置端程式碼使用C++11特性：lambda運算式、範本函式子(functor template)、auto型別推導、range-based for，並對照Thrust函式庫的device端count_if
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - Cpp11
  - DeviceLambda
  - Thrust
  - TemplateFunctor
---

# 0_Introduction/c++11_cuda 原始碼解析

> 檔案：`c++11_cuda.cu`。示範 CUDA **裝置端程式碼（`__device__`/`__global__` 函式內部）也能使用 C++11 的現代語言特性**——lambda 運算式、`auto` 型別推導、range-based for 迴圈、範本函式子（template functor）——並非只有 host 端 C++ 程式碼才能享受這些特性。任務是統計一段文字中字母 x/y/z/w 出現的頻率，分別用「手寫 kernel + lambda」與「呼叫 Thrust 函式庫的 `count_if`」兩種方式實作，兩者得到相同結果。

## 一、裝置端 Lambda 運算式

```cuda
__global__ void xyzw_frequency(int *count, char *text, int n) {
  const char letters[]{'x', 'y', 'z', 'w'};

  count_if(count, text, n, [&](char c) {        // ← 這是一個裝置端lambda
    for (const auto x : letters)
      if (c == x) return true;
    return false;
  });
}
```
`[&](char c) { ... }` 是一個 **C++11 lambda 運算式**，在這裡直接寫在 `__global__` kernel 內部，當作一個「判斷某字元是否為 x/y/z/w 其中之一」的匿名函式物件（functor），傳給下面介紹的 `count_if` 範本函式。`[&]` 是**依參照（by-reference）捕獲**外部作用域的變數（這裡捕獲了 `letters` 陣列），讓 lambda 內部能直接存取外層宣告的區域變數，不需要手動透過參數傳遞——這是一般 host 端 C++11 程式設計中常見的寫法，本範例證明裝置端程式碼同樣完整支援。

## 二、範本函式子——count_if 範本函式

```cuda
template <typename T, typename Predicate>
__device__ void count_if(int *count, T *data, int n, Predicate p) {
  for (auto i : grid_stride_range(0, n)) {
    if (p(data[i])) atomicAdd(count, 1);     // p是呼叫端傳入的判斷式(本例是上面的lambda)
  }
}
```
`count_if` 是一個**範本函式**，`Predicate p` 的實際型別在呼叫時由編譯器自動推導（這裡會被推導成上面那個 lambda 的匿名型別）——`p(data[i])` 呼叫這個判斷式，若回傳真就用 [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]] 介紹過的 `atomicAdd` 安全遞增計數器（多執行緒同時寫入同一計數器，需要原子操作避免競爭條件）。這種「把『要做什麼判斷』當成參數傳入，而不是寫死邏輯」的設計模式（高階函式／策略模式），讓 `count_if` 可以重複用在任何判斷邏輯上，只要重新傳入不同的 lambda 或函式子即可，不需重寫迴圈與原子遞增的樣板程式碼。

## 三、grid_stride_range——用 range-based for 包裝 Grid-Stride Loop

```cuda
template <typename T>
__device__ step_range<T> grid_stride_range(T begin, T end) {
  begin += blockDim.x * blockIdx.x + threadIdx.x;
  return range(begin, end).step(gridDim.x * blockDim.x);
}
// 使用處：
for (auto i : grid_stride_range(0, n)) { ... }
```
grid-stride loop（網格跨步迴圈：每個執行緒從自己的全域索引開始，以「整個 grid 的執行緒總數」為步伐跳著處理資料，讓資料量超過 grid 總執行緒數時仍能正確覆蓋全部元素，見 [[CUDA125-SMP-0Intro-08-simpleMultiGPU]] 中 `reduceKernel` 的類似寫法）原本需要手寫 `for (int i = tid; i < n; i += stride)` 這種迴圈；本範例用一個自訂的 `range`／`step_range` 工具類別（`range.hpp`，範例自帶的小型輔助標頭檔）把這個慣用模式包裝成可以直接用 **range-based for**（`for (auto i : ...)`）語法表達的物件，讓程式碼讀起來更貼近「對這個範圍內的每一個 i 做些什麼」的自然語意，而非關注底層迴圈計數器的遞增細節。

## 四、與 Thrust 函式庫的對照——同一任務的另一種實作

```cuda
__global__ void xyzw_frequency_thrust_device(int *count, char *text, int n) {
  const char letters[]{'x', 'y', 'z', 'w'};
  *count = thrust::count_if(thrust::device, text, text + n, [=](char c) {
    for (const auto x : letters)
      if (c == x) return true;
    return false;
  });
}
```
`thrust::count_if` 是 Thrust（CUDA 官方提供、仿照 C++ 標準庫 STL 演算法風格設計的平行運算函式庫）內建的演算法，`thrust::device` 執行策略讓它直接在 GPU 上平行執行這個計數——這裡傳入的 lambda 改用 `[=]`（依值捕獲，而非 `[&]` 依參照捕獲：因為 Thrust 演算法可能在多個執行緒間複製這個判斷式使用，依值捕獲更安全）。這一版與手寫的 `xyzw_frequency`（透過自訂 `count_if` + `grid_stride_range` + `atomicAdd` 手動實作）做相同的事，host 端程式會分別呼叫兩個版本並比較結果是否一致——藉由對照「手寫平行歸約邏輯」與「呼叫現成平行演算法函式庫」兩種途徑，展示當任務夠通用時，直接使用 Thrust 這類函式庫往往比手寫 kernel 更簡潔，但理解手寫版本的實作細節仍有助於掌握底層運作原理、應付函式庫無法直接滿足的客製化需求。

## 相關筆記

- [[CUDA125-SMP-0Intro-30-simpleAtomicIntrinsics]]（atomicAdd 安全遞增計數器）
- [[CUDA125-SMP-0Intro-08-simpleMultiGPU]]（grid-stride loop 的手寫慣用寫法對照）
