---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/matrixMul_nvrtc
source: cuda-samples-12.5/Samples/0_Introduction/matrixMul_nvrtc/matrixMul.cpp, matrixMul_kernel.cu
author: NVIDIA
published:
created: 2026-12-11
description: matrixMul的NVRTC版本，示範如何用extern C包裝函式對模板kernel做顯式實例化，繞過NVRTC編譯出的符號無法攜帶C++模板資訊的限制
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - NVRTC
  - ExplicitTemplateInstantiation
  - matrixMul
---

# 0_Introduction/matrixMul_nvrtc 原始碼解析

> 檔案：`matrixMul.cpp`（host端）＋ `matrixMul_kernel.cu`（NVRTC編譯的模板化kernel）。把 [[CUDA125-SMP-0Intro-05-matrixMul]] 的分塊矩陣乘法（含模板參數 `BLOCK_SIZE`）改用 NVRTC 執行期編譯，順帶解決了一個實務問題：**NVRTC 編譯出的模組要用字串查找函式符號（`cuModuleGetFunction`），但 C++ 模板函式經過名稱修飾後的符號名稱複雜且難以手動拼湊**——本範例用「顯式模板實例化 + extern "C" 包裝函式」的技巧解決。

## 一、問題——如何用字串查找一個模板函式

```cuda
template <int BLOCK_SIZE>
__device__ void matrixMulCUDA(float *C, float *A, float *B, int wA, int wB) {
  ...  // 與 matrixMul.cu 相同的shared memory tiling演算法，BLOCK_SIZE是編譯期常數模板參數
}
```
[[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] 介紹過，NVRTC 編譯出的模組要透過 `cuModuleGetFunction(module, "函式名稱字串")` 查找函式，而這要求函式以 `extern "C"` 宣告避免 C++ 名稱修飾——但 `matrixMulCUDA<16>`、`matrixMulCUDA<32>` 這種**模板函式的不同實例化版本**，天生就需要透過 C++ 的名稱修飾機制在符號名稱中編碼模板參數值，才能讓同一個函式名稱衍生出多個不同版本共存——這與 `extern "C"`「移除名稱修飾、要求符號唯一」的要求直接衝突。

## 二、解法——用具名的 extern "C" 包裝函式做顯式實例化

```cuda
// matrixMulCUDA本身是__device__函式(模板)，不直接當kernel呼叫
template <int BLOCK_SIZE>
__device__ void matrixMulCUDA(float *C, float *A, float *B, int wA, int wB) { ... }

// 針對每一個要支援的BLOCK_SIZE值，各自寫一個具名、extern "C"的__global__包裝函式
extern "C" __global__ void matrixMulCUDA_block16(float *C, float *A, float *B, int wA, int wB) {
  matrixMulCUDA<16>(C, A, B, wA, wB);   // 顯式指定模板參數=16，觸發這個特化版本的實例化
}

extern "C" __global__ void matrixMulCUDA_block32(float *C, float *A, float *B, int wA, int wB) {
  matrixMulCUDA<32>(C, A, B, wA, wB);   // 顯式指定模板參數=32
}
```
把真正的演算法邏輯寫成一個 `__device__` 模板函式（不直接作為 kernel 啟動，所以不受 `extern "C"` 的限制），再為每一個實際需要的 `BLOCK_SIZE` 值（本範例只需要 16 和 32 兩種），各自手寫一個**具名、`extern "C"` 修飾的 `__global__` 包裝函式**，內部呼叫對應的模板特化版本——`matrixMulCUDA_block16`、`matrixMulCUDA_block32` 這兩個符號名稱是程式設計者自己決定的普通字串，不含任何名稱修飾，`cuModuleGetFunction()` 就能直接用這兩個字串精確查找到對應版本。

## 三、Host 端依據 block_size 選擇對應符號

```cpp
CUfunction kernel_addr;
if (block_size == 16) {
  cuModuleGetFunction(&kernel_addr, module, "matrixMulCUDA_block16");
} else {
  cuModuleGetFunction(&kernel_addr, module, "matrixMulCUDA_block32");
}
```
Host 端程式碼依據執行期決定的 `block_size` 值，選擇查找 `"matrixMulCUDA_block16"` 或 `"matrixMulCUDA_block32"` 其中一個字串——這個 `if/else` 分支，本質上扮演著「用字串模擬模板實例化選擇」的角色：一般 C++ 模板是在編譯期由編譯器自動依使用處推導/實例化，這裡則是由 host 端程式碼手動寫死「可能用到的幾種實例化版本各自叫什麼名字」，再依執行期條件挑選其中之一。

## 四、與 simpleTemplates 的對照——兩種解決「NVRTC/CUDA 限制 vs C++模板」衝突的思路

[[CUDA125-SMP-0Intro-42-simpleTemplates]] 解決的是「動態 shared memory 語法不能直接搭配模板型別參數」的問題，手法是寫一個**模板特化包裝類別**（`SharedMemory<T>`），讓編譯器在編譯期自動選中正確版本；本篇解決的是「NVRTC 查找符號需要明確字串，與 C++ 模板名稱修飾衝突」的問題，手法是**為每個需要的模板實例手寫一個具名 extern "C" 包裝函式**，讓 host 端在執行期手動選擇字串。兩篇都是「C++ 模板這個通用語言特性」與「CUDA/NVRTC 某些機制的限制」碰撞後產生的標準解決套路，值得對照學習：前者解法在編譯期完成選擇（編譯器自動），後者解法把選擇延後到執行期完成（程式邏輯手動）。

## 相關筆記

- [[CUDA125-SMP-0Intro-05-matrixMul]]（原始 Runtime API + 模板版本的 matrixMul 演算法本體）
- [[CUDA125-SMP-0Intro-42-simpleTemplates]]（模板特化解決 extern __shared__ 限制的對照解法）
- [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]]（NVRTC 基礎流程與 extern "C" 的必要性）
