---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleTemplates
source: cuda-samples-12.5/Samples/0_Introduction/simpleTemplates/simpleTemplates.cu, sharedmem.cuh
author: NVIDIA
published:
created: 2026-12-11
description: 解決「extern __shared__動態shared memory無法直接搭配模板參數型別」的經典技巧：用模板特化包裝類別取代直接宣告
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CppTemplate
  - DynamicSharedMemory
  - TemplateSpecialization
---

# 0_Introduction/simpleTemplates 原始碼解析

> 檔案：`simpleTemplates.cu`（模板化的 kernel）＋ `sharedmem.cuh`（解決方案核心所在）。是 [[CUDA125-SMP-0Intro-26-template]] 的模板化版本：同一份 kernel 邏輯要能同時處理 `float`、`int` 等不同型別，自然會想用 C++ 模板 `template <class T>`；但這樣做會立刻撞上一個 CUDA 特有的限制——**動態 shared memory 的 `extern __shared__` 宣告語法不能直接搭配模板參數型別使用**。本範例示範官方給出的標準解法：用一個「模板特化包裝類別」繞過這個限制。

## 一、問題所在——extern __shared__ 遇上模板參數會編譯失敗

```cuda
template<class T>
__global__ void foo(T* g_idata, T* g_odata) {
  extern __shared__ T sdata[];   // ← 這樣寫會編譯錯誤！
  ...
}
```
[[CUDA125-SMP-0Intro-26-template]] 介紹過，`extern __shared__ float sdata[]` 這種動態 shared memory 宣告的底層機制，是編譯器在每個使用到的 `.cu` 檔案中，為這個**具名的 extern 符號**配置一塊共用的 shared memory 區域。問題是：如果同一份模板函式同時被實例化成 `foo<float>` 與 `foo<int>` 兩個版本，兩者的 `extern __shared__ T sdata[]` 在编译器眼中會變成**同一個符號名稱**（`sdata`）但**型別不同**——這違反了 C++ 的單一定義規則（one-definition rule），導致編譯器報錯「宣告衝突」。

## 二、解法——SharedMemory<T> 模板特化包裝類別

```cuda
// 未特化的「通用」版本：故意讓它編譯失敗，防止使用未支援的型別
template <typename T>
struct SharedMemory {
  __device__ T *getPointer() {
    extern __device__ void error(void);  // 呼叫一個未定義的函式
    error();                              // → 連結期會報錯，等同「此型別不支援」的提示
    return NULL;
  }
};

// 針對每一種實際支援的型別，各自提供一個「特化版本」
template <> struct SharedMemory<int> {
  __device__ int *getPointer() {
    extern __shared__ int s_int[];   // 符號名稱是s_int，與其他型別的符號名稱(s_float等)不同
    return s_int;
  }
};
template <> struct SharedMemory<float> {
  __device__ float *getPointer() {
    extern __shared__ float s_float[];  // 符號名稱是s_float，不會跟s_int衝突
    return s_float;
  }
};
// ...以此類推，為char/short/long/bool/double等型別各自提供特化版本
```
關鍵技巧：把「宣告 `extern __shared__`」這件事包裝進一個**模板類別**裡，並且針對每一種要支援的型別各自寫一個**模板特化（template specialization）**版本——每個特化版本內部使用**不同的具名符號**（`s_int`、`s_float`、`s_char`...）宣告各自的 `extern __shared__` 陣列，因此不會發生符號衝突。而最上方「未特化」的通用版本故意呼叫一個不存在的 `error()` 函式，讓任何「使用了尚未提供特化版本的型別」的程式碼在編譯/連結階段就失敗，提前攔截不支援的型別，而不是留到執行期才出錯。

## 三、使用方式——模板化 kernel 內部的呼叫

```cuda
template <class T>
__global__ void testKernel(T *g_idata, T *g_odata) {
  SharedMemory<T> smem;              // 依T的實際型別，編譯器自動選中對應的特化版本
  T *sdata = smem.getPointer();       // 取得指向正確具名symbol的指標，型別正確
  ...
}

// host端呼叫處：
runTest<float>(argc, argv, 32);   // 實例化出 testKernel<float>，內部用到 SharedMemory<float>
runTest<int>(argc, argv, 64);     // 實例化出 testKernel<int>，內部用到 SharedMemory<int>
```
`SharedMemory<T> smem;` 這一行，編譯器會依據 `T` 的實際型別（`float`、`int`...），在編譯期就自動選中對應的模板特化版本——`smem.getPointer()` 因此回傳的是指向正確具名符號（`s_float` 或 `s_int`）、型別也正確的指標，對 kernel 其餘程式碼而言，使用起來與直接寫 `extern __shared__ T sdata[]` 的效果完全相同，只是多了一層類別包裝來繞過編譯器的限制。這個模式（`SharedMemory<T>` 包裝類別）是官方範例庫中反覆出現的標準慣用寫法，任何需要「模板化 kernel + 動態 shared memory」組合的場景都可以直接套用。

## 相關筆記

- [[CUDA125-SMP-0Intro-26-template]]（未模板化版本的 extern __shared__ 基礎語法）
- [[CUDA125-SMP-0Intro-05-matrixMul]]（另一種模板參數用法：`template <int BLOCK_SIZE>` 編譯期常數，與本篇的型別模板互補）
