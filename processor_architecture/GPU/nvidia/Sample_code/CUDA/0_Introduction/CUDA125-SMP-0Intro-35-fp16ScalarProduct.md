---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/fp16ScalarProduct
source: cuda-samples-12.5/Samples/0_Introduction/fp16ScalarProduct/fp16ScalarProduct.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範half2半精度浮點向量型別的兩種運算寫法(內建intrinsic函式vs原生運算子重載)，單指令同時處理兩個FP16元素的向量化計算
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - FP16
  - half2
  - VectorizedCompute
---

# 0_Introduction/fp16ScalarProduct 原始碼解析

> 檔案：`fp16ScalarProduct.cu`。示範 CUDA 對 **FP16 半精度浮點數**的裝置端支援（`<cuda_fp16.h>`），計算兩個向量的內積（scalar/dot product），並用**兩種風格**實作完全相同的運算：一是呼叫明確命名的 **intrinsic 函式**（如 `__hfma2`），二是直接用**原生運算子重載**（`a[i] * b[i] + value`）——兩者編譯後效果等價，但撰碼時的可讀性與明確程度不同。

## 一、half／half2——半精度浮點與其向量化型別

`half` 是 16 位元的 IEEE 754 半精度浮點數型別（相較於一般常用的 32 位元 `float`，記憶體用量減半，部分硬體上運算吞吐量也更高，常用於深度學習推論等對精度要求較寬鬆的場景）；`half2` 則是把兩個 `half` 打包成一個 32 位元的向量型別（概念類似 [[CUDA125-SMP-0Intro-24-cppIntegration]] 介紹過的 `int2`，但這裡的打包有特殊意義：許多 NVIDIA GPU 的硬體 FP16 運算單元是以「一次處理兩個 FP16 值」為原生吞吐量單位，`half2` 讓一個運算指令能同時完成兩個 FP16 元素的計算，是一種**向量化（vectorization）**手段，充分利用硬體頻寬，而非只是為了打包方便。

## 二、Intrinsic 函式版本——明確表達運算意圖

```cuda
__global__ void scalarProductKernel_intrinsics(half2 const *const a, half2 const *const b,
                                               float *const results, size_t const size) {
  half2 value = __float2half2_rn(0.f);           // 0.0f轉換成half2型別的累加初始值
  for (...) {
    value = __hfma2(a[i], b[i], value);           // half2版本的FMA：value = a[i]*b[i] + value，一次算兩組
  }
  ...
  reduceInShared_intrinsics(shArray);              // 用__hadd2做shared memory歸約
  ...
  half2 result = shArray[0];
  float f_result = __low2float(result) + __high2float(result);  // 拆出half2的兩個分量，轉成float相加
}
```
`__hfma2(a, b, c)` 是「half2 版本的融合乘加（fused multiply-add）」：計算 `a*b+c`，一次處理兩組 FP16 數值，且融合乘加通常比分開的乘法再加法有更高的數值精度與效能（減少一次捨入誤差，也常對應到硬體的單一 FMA 指令）。`__hadd2` 同理是 half2 版本的加法；`__float2half2_rn()` 把一個 `float` 轉成「兩個分量相同」的 `half2`（`_rn` 代表 round-to-nearest 捨入模式）；`__low2float()`/`__high2float()` 則是把 `half2` 的兩個分量（低位/高位）各自轉回 `float`，供最終的純量加總使用。這些以 `__h` 開頭的函式都是 CUDA 針對 FP16 運算明確命名的 intrinsic 函式家族，呼叫端一看函式名稱就能清楚知道發生了哪種精度轉換與運算。

## 三、原生運算子版本——C++ 運算子重載風格

```cuda
__global__ void scalarProductKernel_native(half2 const *const a, half2 const *const b,
                                           float *const results, size_t const size) {
  half2 value(0.f, 0.f);                   // 建構子直接給兩個分量
  for (...) {
    value = a[i] * b[i] + value;            // 直接用*與+運算子，可讀性更接近一般數學式
  }
  ...
  reduceInShared_native(shArray);           // 內部一樣用v[]+v[]，而非__hadd2
  ...
  half2 result = shArray[0];
  float f_result = (float)result.y + (float)result.x;  // 直接用C風格轉型取代__low2float/__high2float
}
```
`cuda_fp16.h` 標頭檔同時提供了 `half`/`half2` 的 **C++ 運算子重載版本**（`operator*`、`operator+`，底層實作通常直接呼叫對應的 intrinsic 函式）——讓程式碼可以寫得像一般數學運算式一樣直觀（`a[i] * b[i] + value`），不需要明確寫出 `__hfma2` 這類函式名稱。這種「同一組底層硬體指令，提供兩種呼叫介面」的設計，類似許多函式庫同時提供底層 C API 與高階 C++ 包裝介面的慣例——`_intrinsics` 版本適合需要精確控制每一步運算細節（例如確保用到融合乘加而非分開的乘加）的場合，`_native` 版本則讓一般開發情境下的程式碼更簡潔易讀。

## 四、兩階段歸約——shared memory 內樹狀歸約

```cuda
if (threadIdx.x < 64) v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 64]);
__syncthreads();
if (threadIdx.x < 32) v[threadIdx.x] = __hadd2(v[threadIdx.x], v[threadIdx.x + 32]);
__syncthreads();
... // 持續減半，直到只剩1個元素
```
`reduceInShared_intrinsics`/`_native` 是標準的「折半歸約（halving reduction）」寫法：每一輪只有前一半的執行緒繼續工作，把自己負責的元素與「對面那一半」的對應元素相加，範圍逐輪減半，直到只剩下 1 個元素——概念與 [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]] 的二元樹歸約相同，但這裡用最基本的 `if (threadIdx.x < N) + __syncthreads()` 手動寫法實作，而非透過 Cooperative Groups API，兩篇合觀可對比「手動管理執行緒範圍」與「用現代 API 包裝」兩種歸約程式的撰寫風格演進。

## 相關筆記

- [[CUDA125-SMP-0Intro-24-cppIntegration]]（int2 向量型別，與 half2 同屬「打包多個資料共用一次記憶體/運算指令」的設計概念）
- [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]]（二元樹歸約的另一種現代API寫法對照）
