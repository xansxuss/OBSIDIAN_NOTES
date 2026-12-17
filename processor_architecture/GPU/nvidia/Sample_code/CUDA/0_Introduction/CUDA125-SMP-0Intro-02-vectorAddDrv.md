---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/vectorAddDrv
source: cuda-samples-12.5/Samples/0_Introduction/vectorAddDrv/vectorAddDrv.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 與vectorAdd相同的向量加法運算改用Driver API實作，示範cuCtxCreate/cuModuleLoadData/cuLaunchKernel等低階流程
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DriverAPI
  - fatbin
---

# 0_Introduction/vectorAddDrv 原始碼解析

> 檔案：`vectorAddDrv.cpp`。與 [[CUDA125-SMP-0Intro-01-vectorAdd]] 完全相同的向量加法運算，改用 **Driver API**（`cuda.h`，以 `cu` 開頭的 C 函式，如 `cuMemAlloc`/`cuLaunchKernel`）實作。Driver API 比 Runtime API 多出「明確建立 context」「手動載入已編譯好的 kernel 模組」這兩個步驟，暴露了 Runtime API 幫使用者隱藏掉的底層機制。

## 一、Driver API 與 Runtime API 的核心差異——多出的兩個步驟

```cpp
cuInit(0);                                    // 初始化 Driver API
cuDevice = findCudaDeviceDRV(argc, argv);      // 選擇裝置
cuCtxCreate(&cuContext, 0, cuDevice);          // 【多出】明確建立 context
cuModuleLoadData(&cuModule, fatbin.str().c_str()); // 【多出】載入已編譯的 fatbin 模組
cuModuleGetFunction(&vecAdd_kernel, cuModule, "VecAdd_kernel"); // 【多出】從模組取出函式handle
```
Runtime API（`vectorAdd.cu` 中的 `cudaMalloc` 等）在背後會**自動**幫目前執行緒建立並管理一個 primary context，所以使用者完全不用處理 context；而 Driver API 要求使用者自己呼叫 `cuCtxCreate` 明確建立並綁定 context 到目前呼叫執行緒。此外，Runtime API 的 kernel 是用 `<<<...>>>` 語法由 nvcc 在編譯期直接產生呼叫碼；Driver API 則是先把 kernel 原始碼**獨立編譯成 fatbin（Fat Binary，包含多種 GPU 架構的 cubin/PTX）**，執行期用 `cuModuleLoadData` 把這個二進位模組載入，再用 `cuModuleGetFunction` 以**函式名稱字串**（`"VecAdd_kernel"`）去模組裡查詢對應的函式 handle——這代表 Driver API 版的 kernel 原始碼與 host 端程式是分開編譯、分開檔案的（本範例的 kernel 原始碼在另一個 `.cu` 檔，編譯產出 `vectorAdd_kernel64.fatbin`）。

## 二、cuLaunchKernel 的兩種參數傳遞方式

```cpp
void *args[] = {&d_A, &d_B, &d_C, &N};
cuLaunchKernel(vecAdd_kernel, blocksPerGrid, 1, 1, threadsPerBlock, 1, 1,
               0, NULL, args, NULL);
```
`cuLaunchKernel` 是 Driver API 啟動 kernel 的函式，對應 Runtime API 的 `<<<...>>>` 語法，参数依序是：函式 handle、格線三維尺寸 (gridDimX/Y/Z)、區塊三維尺寸 (blockDimX/Y/Z)、shared memory 大小（0 表示不用）、CUstream（NULL 表示預設 stream）、以及**兩種互斥的參數傳遞方式**之一：
- **簡易法（`args` 陣列）**：`void *args[]` 存放每個 kernel 參數的**位址**，Driver API 會依序讀取這些位址指向的資料並打包，本範例採用這個方法。
- **進階法（`argBuffer`）**：程式碼中註解掉的 `else` 分支示範手動把所有參數的位元組**依序緊密排列**進一個 `void *argBuffer[16]` 緩衝區（透過 `offset += sizeof(...)` 累加偏移量），再把這個緩衝區整包傳給 `cuLaunchKernel` 最後一個參數——這種寫法更接近 kernel 呼叫慣例（calling convention）的底層實作，但容易因為結構體對齊（alignment）問題而出錯，因此一般不建議手動使用，僅用於需要極致控制參數記憶體佈局的場合。

## 三、cuMemAlloc/cuMemcpyHtoD 與 Runtime API 的對應

| Driver API | Runtime API（vectorAdd.cu） | 說明 |
|---|---|---|
| `CUdeviceptr` | `float *`（裝置指標） | Driver API 用不透明的 `CUdeviceptr`（本質是 `unsigned long long`）代表裝置記憶體位址，而非原生指標型別 |
| `cuMemAlloc(&d_A, size)` | `cudaMalloc((void**)&d_A, size)` | 裝置記憶體配置 |
| `cuMemcpyHtoD(d_A, h_A, size)` | `cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice)` | 主機→裝置複製（Driver API 用方向專用函式名，不用 enum 參數） |
| `cuMemFree(d_A)` | `cudaFree(d_A)` | 釋放 |

## 四、何時該用 Driver API？

一般應用程式**幾乎不需要**直接使用 Driver API——Runtime API 已足以應付絕大多數情境，且撰寫更簡潔。Driver API 存在的主要價值在於：(1) 需要在執行期動態載入/切換不同的 kernel 模組（例如外掛式架構）；(2) 需要精細控制 context 的建立、切換與多執行緒間共享（例如多 GPU 管理框架）；(3) 需要與 OpenGL/Direct3D 等圖形 API 做更底層的互通（Driver API 版的 interop 函式通常功能更完整）。`trtexec` 等需要動態切換多種執行期變體的工具即是一例，可對照 [[TRT1050-SMP-11-Trtexec]] 中 `DynamicLibrary`/`dlopen()` 動態載入模式的概念。

## 相關筆記

- [[CUDA125-SMP-0Intro-01-vectorAdd]]
- [[TRT1050-SMP-11-Trtexec]]
