---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleAssert_nvrtc
source: cuda-samples-12.5/Samples/0_Introduction/simpleAssert_nvrtc/simpleAssert.cpp, simpleAssert_kernel.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範NVRTC(NVIDIA Runtime Compilation)在執行期將.cu原始碼字串編譯成CUBIN並用Driver API載入執行，取代預先用nvcc離線編譯
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - NVRTC
  - RuntimeCompilation
  - CUBIN
---

# 0_Introduction/simpleAssert_nvrtc 原始碼解析

> 檔案：`simpleAssert.cpp`（host端）＋ `simpleAssert_kernel.cu`（kernel原始碼，在執行期才被編譯）。與 [[CUDA125-SMP-0Intro-19-simpleAssert]] 驗證的是**完全相同的 `assert()` 裝置端功能**，但本範例改用 **NVRTC（NVIDIA Runtime Compilation）** 在程式**執行期**才把 kernel 原始碼編譯成機器碼，而非像一般範例那樣由 `nvcc` 在**編譯期**就把 `.cu` 檔案編譯好、連結進執行檔——本篇筆記聚焦在 NVRTC 這套執行期編譯流程本身，kernel 邏輯（`assert(gtid < N)`）已在 simpleAssert 篇詳述，不重複。

## 一、為什麼需要執行期編譯

```cuda
// simpleAssert_kernel.cu —— 這份.cu檔案「不會」被nvcc預先編譯進執行檔
extern "C" __global__ void testKernel(int N) {
  int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  assert(gtid < N);
}
```
一般 CUDA 程式中，kernel 原始碼與呼叫端程式碼在同一次 `nvcc` 建置流程中一起編譯、連結成單一執行檔。但某些場景需要在程式**啟動之後**才動態產生或取得 kernel 原始碼（例如：kernel 邏輯依使用者在執行期輸入的參數而定、需要把 kernel 原始碼當成外部可替換的外掛模組、或是想避免為所有可能的裝置架構預先編譯出一大堆版本），這時就需要 **NVRTC**——CUDA 提供的一套函式庫，讓程式能在執行期把一段 CUDA C++ 原始碼（字串或檔案）當場編譯成可執行的機器碼。

## 二、編譯流程——compileFileToCUBIN 與 loadCUBIN

```cpp
char *cubin, *kernel_file;
size_t cubinSize;

kernel_file = sdkFindFilePath("simpleAssert_kernel.cu", argv[0]);
compileFileToCUBIN(kernel_file, argc, argv, &cubin, &cubinSize, 0);   // 讀取.cu檔→NVRTC編譯→產生CUBIN

CUmodule module = loadCUBIN(cubin, argc, argv);                        // 用Driver API載入這份CUBIN
CUfunction kernel_addr;
cuModuleGetFunction(&kernel_addr, module, "testKernel");                // 取得函式位址，後續用cuLaunchKernel啟動
```
`compileFileToCUBIN()`／`loadCUBIN()` 是官方範例共用的輔助函式（定義在共用的 `nvrtc_helper.h` 中），底層實際呼叫的是 NVRTC 公開 API 的標準三部曲：
1. **`nvrtcCreateProgram()`**：把 `.cu` 原始碼內容（讀進記憶體的字串）包裝成一個 NVRTC 編譯單元物件。
2. **`nvrtcCompileProgram()`**：對這個編譯單元執行實際編譯，可傳入一般 `nvcc` 支援的大部分編譯選項（如指定目標架構 `--gpu-architecture`）；若編譯失敗，可透過 `nvrtcGetProgramLog()` 取得類似編譯器錯誤訊息的詳細日誌。
3. **`nvrtcGetCUBIN()`**（或產生 PTX 中介碼的 `nvrtcGetPTX()`）：取出編譯完成的二進位機器碼（CUBIN，裝置架構相關的最終機器碼）或 PTX（架構無關的中介表示，還需要再經過一次 JIT 編譯才會變成實際機器碼）。

取得 CUBIN 之後，後續流程就與 [[CUDA125-SMP-0Intro-02-vectorAddDrv]] 介紹過的 **Driver API 模組載入機制**完全一致：`cuModuleLoadData()`（由記憶體中的二進位內容建立模組，對應本範例的 `loadCUBIN`）、`cuModuleGetFunction()`（取出函式位址）、`cuLaunchKernel()`（啟動）。這正是 NVRTC 編譯流程的設計精神——**只取代原本由 `nvcc` 離線完成的「原始碼→機器碼」編譯這一步**，編譯完成後的載入與啟動，仍沿用既有的 Driver API 生態。

## 三、extern "C" 的必要性

```cuda
extern "C" __global__ void testKernel(int N) { ... }
```
與 [[CUDA125-SMP-0Intro-24-cppIntegration]] 介紹的 `extern "C"` 用途相同——`cuModuleGetFunction()` 是用**字串**（`"testKernel"`）去查找模組中的函式符號，若 kernel 函式名稱被 C++ 名稱修飾（mangling）過，傳入的字串就對不上編譯後的實際符號名稱；用 `extern "C"` 宣告 kernel，確保它以未經修飾的原始名稱存在於編譯出的 CUBIN 中，才能被字串正確查找到。

## 相關筆記

- [[CUDA125-SMP-0Intro-19-simpleAssert]]（assert() 裝置端功能本體與失敗訊息格式）
- [[CUDA125-SMP-0Intro-02-vectorAddDrv]]（Driver API 模組載入/函式查找/啟動機制）
- [[CUDA125-SMP-0Intro-24-cppIntegration]]（extern "C" 跨界連結的另一種應用場景：host端C++名稱修飾）
