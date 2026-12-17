---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/matrixMulDrv
source: cuda-samples-12.5/Samples/0_Introduction/matrixMulDrv/matrixMulDrv.cpp
author: NVIDIA
published:
created: 2026-12-11
description: matrixMul的Driver API版本，示範cuLaunchKernel的動態shared memory大小參數，以及Driver API下BLOCK_SIZE從編譯期模板參數退化為執行期變數
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DriverAPI
  - DynamicSharedMemory
  - matrixMul
---

# 0_Introduction/matrixMulDrv 原始碼解析

> 檔案：`matrixMulDrv.cpp`。本質是 [[CUDA125-SMP-0Intro-05-matrixMul]] 的分塊矩陣乘法演算法，改用 [[CUDA125-SMP-0Intro-02-vectorAddDrv]] 介紹過的 Driver API 機制（`cuModuleLoadData`/`cuLaunchKernel`）啟動——兩篇筆記已分別涵蓋演算法本體與 Driver API 基礎語法，本篇只聚焦兩者結合後才會冒出的差異點，避免重複。

## 一、BLOCK_SIZE 從編譯期模板參數退化為執行期變數

Runtime API 版本的 `matrixMul.cu` 用 `template <int BLOCK_SIZE>` 讓分塊大小在**編譯期**就固定下來，編譯器能據此展開迴圈、做更積極的最佳化（見 [[CUDA125-SMP-0Intro-05-matrixMul]]）。但 Driver API 載入的是**預先編譯好的 fatbin 二進位檔**（`matrixMul_kernel64.fatbin`，由 `nvcc` 事先編譯產生，與 vectorAddDrv 使用相同機制），host 端程式碼本身不會重新編譯 kernel，因此無法像 Runtime API 那樣透過改變模板參數值來產生不同的 kernel 特化版本——`block_size` 在這裡變成一個**單純的執行期整數變數**（由 `initCUDA()` 依裝置能力決定，通常是 16 或 32），用來計算 grid/block 維度，但 kernel 內部實際使用的分塊大小仍是 fatbin 編譯當下寫死的值。這是 Driver API 「載入預編譯二進位」與 Runtime API 「原始碼與呼叫端一起編譯」兩種模型的根本差異之一。

## 二、cuLaunchKernel 的動態 Shared Memory 大小參數

```cpp
dim3 block(block_size, block_size, 1);
dim3 grid(WC / block_size, HC / block_size, 1);
void *args[5] = {&d_C, &d_A, &d_B, &Matrix_Width_A, &Matrix_Width_B};

cuLaunchKernel(
    matrixMul,
    grid.x, grid.y, grid.z,
    block.x, block.y, block.z,
    2 * block_size * block_size * sizeof(float),   // ← 動態shared memory大小(bytes)
    NULL,       // stream
    args,       // kernel參數陣列
    NULL);
```
`cuLaunchKernel()` 的第 7 個參數（`2 * block_size * block_size * sizeof(float)`）是**動態 shared memory 的位元組數**——對照 [[CUDA125-SMP-0Intro-26-template]] 介紹過的 `extern __shared__`／執行配置第三參數語法，這裡是 Driver API 版本的等價機制：kernel 內部用 `extern __shared__ float As[]` 宣告不定大小的 shared memory 陣列，實際大小由呼叫端在啟動當下指定。本範例需要兩塊各 `block_size × block_size` 的 `float` 分塊緩衝（矩陣 A、B 各一塊），因此乘以 2——這讓同一份已編譯好的 fatbin kernel，能依據執行期才決定的 `block_size`（16 或 32）動態配置對應大小的 shared memory，彌補了「fatbin 已預先編譯、無法再用模板參數在編譯期決定大小」的限制。

## 三、兩種參數傳遞方式的實際示範（與 vectorAddDrv 呼應）

本範例的原始碼中同時保留了 [[CUDA125-SMP-0Intro-02-vectorAddDrv]] 介紹過的兩種 `cuLaunchKernel` 參數傳遞寫法（`void *args[]` 位址陣列 vs. 手動打包的 `argBuffer` + `CU_LAUNCH_PARAM_BUFFER_POINTER`），用一個 `if (1) {...} else {...}` 的條件區塊並列呈現，預設啟用較簡潔的 `args[]` 寫法——這進一步印證兩種傳參方式在實務上是**完全可互換**的，差別只在於撰寫上的繁簡，不影響 kernel 的實際執行結果。

## 相關筆記

- [[CUDA125-SMP-0Intro-02-vectorAddDrv]]（Driver API 基礎：context/module/launch 完整流程）
- [[CUDA125-SMP-0Intro-05-matrixMul]]（Shared memory tiling 演算法本體）
- [[CUDA125-SMP-0Intro-26-template]]（Runtime API 下的動態 shared memory 語法對照）
