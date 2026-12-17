---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/cppOverload
source: cuda-samples-12.5/Samples/0_Introduction/cppOverload/cppOverload.cu, cppOverload_kernel.cuh
author: NVIDIA
published:
created: 2026-12-11
description: 示範__global__ kernel支援C++函式多載(overload)，依參數型別自動選擇對應版本，搭配函式指標與cudaFuncGetAttributes查詢kernel屬性
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CppOverloading
  - cudaFuncAttributes
  - FunctionPointer
---

# 0_Introduction/cppOverload 原始碼解析

> 檔案：`cppOverload_kernel.cuh`（3個同名但參數型別不同的 `__global__` kernel）＋ `cppOverload.cu`（host端呼叫與驗證）。示範 `__global__` kernel 與一般 C++ 函式一樣，支援**函式多載（overloading）**——可以定義多個**同名但參數列不同**的 kernel，由編譯器依呼叫時提供的實際參數型別，在**編譯期**自動決定要綁定哪一個版本，這是 CUDA C++ 完整繼承 C++ 語言特性的具體例子之一。

## 一、三個同名、參數不同的 kernel

```cuda
__global__ void simple_kernel(const int *pIn, int *pOut, int a) {
  __shared__ int sData[THREAD_N];
  int tid = threadIdx.x + blockDim.x * blockIdx.x;
  sData[threadIdx.x] = pIn[tid];
  __syncthreads();
  pOut[tid] = sData[threadIdx.x] * a + tid;        // 單一int輸入：乘a後加tid
}

__global__ void simple_kernel(const int2 *pIn, int *pOut, int a) {
  __shared__ int2 sData[THREAD_N];
  ...
  pOut[tid] = (sData[threadIdx.x].x + sData[threadIdx.x].y) * a + tid;  // int2輸入：.x+.y後乘a加tid
}

__global__ void simple_kernel(const int *pIn1, const int *pIn2, int *pOut, int a) {
  __shared__ int sData1[THREAD_N], sData2[THREAD_N];
  ...
  pOut[tid] = (sData1[threadIdx.x] + sData2[threadIdx.x]) * a + tid;     // 兩個int陣列：相加後乘a加tid
}
```
三個 `simple_kernel` 函式名稱完全相同，差別只在參數列（第一版接收單一 `const int*`、第二版接收 [[CUDA125-SMP-0Intro-24-cppIntegration]] 介紹過的向量型別 `int2*`、第三版接收兩個獨立的 `const int*`）——這與一般 C++ 中常見的函式多載寫法毫無二致，`nvcc` 在編譯期就能依照呼叫端實際傳入的參數型別，正確解析出要連結到哪一個版本，不需要額外的執行期判斷或命名區分（如 `simple_kernel_v1`/`simple_kernel_v2`）。

## 二、透過函式指標呼叫多載版本

```cpp
void (*func1)(const int *, int *, int);
void (*func2)(const int2 *, int *, int);
void (*func3)(const int *, const int *, int *, int);

func1 = simple_kernel;   // 編譯器依func1的型別簽章，自動選中對應的多載版本賦值
func2 = simple_kernel;   // 同理，自動選中int2版本
func3 = simple_kernel;   // 同理，自動選中雙int*版本

(*func1)<<<DIV_UP(N, THREAD_N), THREAD_N>>>(dInput, dOutput, a);
```
`func1`/`func2`/`func3` 是三個型別簽章互不相同的函式指標變數；單純寫 `func1 = simple_kernel;`（不指名是哪一個多載版本），編譯器就能依據 `func1` 宣告的型別，自動從三個同名候選中選出**唯一符合的那一個**賦值——這個「依指標目標型別反推要綁定哪個多載函式」的機制，同樣是一般 C++ 語言規則的直接套用，CUDA 編譯器對 `__global__` 函式一視同仁地支援。

## 三、cudaFuncGetAttributes——查詢已編譯 kernel 的屬性

```cpp
struct cudaFuncAttributes attr;
cudaFuncSetCacheConfig(*func1, cudaFuncCachePreferShared);  // 設定此kernel偏好的L1/shared記憶體配置比例
cudaFuncGetAttributes(&attr, *func1);                        // 查詢此kernel編譯後的實際資源用量
// attr.sharedSizeBytes, attr.constSizeBytes, attr.localSizeBytes,
// attr.maxThreadsPerBlock, attr.numRegs, attr.ptxVersion, attr.binaryVersion
```
`cudaFuncGetAttributes()` 讓 host 端程式在執行期查詢某個已編譯 kernel 的靜態資源用量：這個 kernel 編譯後實際用了多少 shared memory（`sharedSizeBytes`）、常數記憶體（`constSizeBytes`）、每個執行緒用了多少區域變數會溢位到 local memory（`localSizeBytes`）、每個區塊最多可以塞多少執行緒（`maxThreadsPerBlock`，由暫存器用量等因素決定）、每個執行緒實際用了多少硬體暫存器（`numRegs`）——這些資訊可用來手動評估/調校佔用率（occupancy，見 [[CUDA125-SMP-0Intro-17-simpleOccupancy]] 介紹的自動化佔用率查詢 API，兩者是互補的手動查核 vs 自動建議關係），`cudaFuncSetCacheConfig()` 則讓程式提示硬體這個 kernel 偏好把更多片上記憶體分給 shared memory 而非 L1 快取（具體效果依裝置架構而異）。

## 相關筆記

- [[CUDA125-SMP-0Intro-24-cppIntegration]]（int2 向量型別、extern "C" 跨界連結對照：本篇展示的是「不加extern "C"、保留C++名稱修飾」反而是多載功能運作的前提）
- [[CUDA125-SMP-0Intro-17-simpleOccupancy]]（cudaOccupancyMaxActiveBlocksPerMultiprocessor 等自動佔用率建議 API，與本篇手動查詢 cudaFuncAttributes 互補）
