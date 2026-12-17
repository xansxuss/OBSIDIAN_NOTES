---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/vectorAdd
source: cuda-samples-12.5/Samples/0_Introduction/vectorAdd/vectorAdd.cu
author: NVIDIA
published:
created: 2026-12-11
description: CUDA官方最基礎範例，Runtime API版向量加法，示範cudaMalloc/cudaMemcpy/kernel launch/cudaFree完整生命週期與錯誤檢查慣例
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - RuntimeAPI
  - HelloWorld
---

# 0_Introduction/vectorAdd 原始碼解析

> 檔案：`vectorAdd.cu`。CUDA 官方範例庫中**最基礎**的範例——計算 $C = A + B$ 的逐元素向量加法，使用 **Runtime API**（`cuda_runtime.h`，以 `cuda` 開頭的 C 函式，如 `cudaMalloc`/`cudaMemcpy`），對應 Driver API 版本見 [[CUDA125-SMP-0Intro-02-vectorAddDrv]]。本篇是理解 CUDA 程式「主機（host）↔ 裝置（device）」完整生命週期最精簡的範例。

## 一、Kernel 函式——執行緒索引計算

```cuda
__global__ void vectorAdd(const float *A, const float *B, float *C, int numElements) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < numElements) {
    C[i] = A[i] + B[i] + 0.0f;
  }
}
```
`__global__` 標記這是一個從主機呼叫、在裝置上執行的 kernel 函式。`i = blockDim.x * blockIdx.x + threadIdx.x` 是 CUDA 最基本的**全域執行緒索引**計算公式：`blockIdx.x`（目前執行緒所屬的區塊在格線中的編號）乘以 `blockDim.x`（每個區塊含有多少執行緒）再加上 `threadIdx.x`（執行緒在區塊內的局部編號），得到這個執行緒在整個格線（grid）中的全域唯一編號——由於啟動的執行緒總數通常會無條件進位到區塊大小的整數倍（可能略多於實際資料量），`if (i < numElements)` 這個邊界檢查是必要的，避免多出來的執行緒存取陣列界外記憶體。

## 二、標準的 Host 端生命週期——配置、複製、啟動、複製回、釋放

```cuda
cudaMalloc((void **)&d_A, size);           // 1. 裝置記憶體配置
cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);  // 2. 主機→裝置複製
vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, numElements);  // 3. 啟動kernel
cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);  // 4. 裝置→主機複製
cudaFree(d_A);                              // 5. 裝置記憶體釋放
```
這五個步驟是幾乎每一個 CUDA Runtime API 程式都遵循的標準流程，本範例完整示範了每一步的**錯誤檢查慣例**：每個 CUDA API 呼叫都回傳 `cudaError_t`，立即檢查其是否為 `cudaSuccess`，若否則用 `cudaGetErrorString(err)` 取得人類可讀的錯誤訊息字串並印出、呼叫 `exit(EXIT_FAILURE)` 中止程式——這種「每次呼叫都檢查回傳值」的寫法雖然冗長，但是撰寫穩健 CUDA 程式的基本要求，因為 CUDA API 失敗（記憶體不足、裝置不存在等）若不檢查會導致後續操作在未定義狀態下繼續執行，產生難以追蹤的錯誤。

## 三、Grid/Block 維度計算

```cuda
int threadsPerBlock = 256;
int blocksPerGrid = (numElements + threadsPerBlock - 1) / threadsPerBlock;
vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(...);
```
`(numElements + threadsPerBlock - 1) / threadsPerBlock` 是**無條件進位整數除法**的標準寫法（等同於 `ceil(numElements / threadsPerBlock)`，但用整數運算避免浮點數轉換），確保即使 `numElements`（50000）不是 `threadsPerBlock`（256）的整數倍，也會配置足夠的區塊數覆蓋所有元素（最後一個區塊會有部分執行緒落在邊界檢查 `if (i < numElements)` 之外、不做任何事）。`<<<blocksPerGrid, threadsPerBlock>>>` 這個三角括號語法是 CUDA 對 C++ 的擴充，指定 kernel 啟動的執行配置（格線維度、區塊維度）。

## 四、與其他範例的關係

- 同一運算、改用 Driver API（`cu` 開頭函式）實作的版本見 [[CUDA125-SMP-0Intro-02-vectorAddDrv]]，兩者對照可清楚看出 Runtime API 與 Driver API 的抽象層級差異。
- 使用 NVRTC 執行期編譯 kernel 原始碼的版本見 `vectorAdd_nvrtc`（待整理）。

## 相關筆記

- [[CUDA125-SMP-0Intro-02-vectorAddDrv]]
