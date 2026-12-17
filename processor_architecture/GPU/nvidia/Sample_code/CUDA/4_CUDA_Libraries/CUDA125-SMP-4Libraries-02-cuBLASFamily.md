---
title: CUDA Samples 12.5 範例解析 - 4_CUDA_Libraries/simpleCUBLAS + simpleCUBLAS_LU + simpleCUBLASXT + batchCUBLAS + matrixMulCUBLAS
source: cuda-samples-12.5/Samples/4_CUDA_Libraries/simpleCUBLAS/, simpleCUBLAS_LU/, simpleCUBLASXT/, batchCUBLAS/, matrixMulCUBLAS/
author: NVIDIA
published:
created: 2026-12-11
description: cuBLAS函式庫基礎GEMM呼叫、LU分解、跨多GPU自動切分的CUBLAS-XT、批次處理大量小矩陣的gemmBatched、以及cuBLAS vs手寫kernel矩陣乘法效能對照
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/4_CUDA_Libraries
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - cuBLAS
  - cuBLASXT
  - GEMM
  - LUDecomposition
  - BatchedOperations
---

# 4_CUDA_Libraries/cuBLAS 系列範例解析（simpleCUBLAS + 四個變體）

> cuBLAS 是 NVIDIA 官方的 GPU 加速 BLAS（Basic Linear Algebra Subprograms，基礎線性代數函式庫）實作，提供高度最佳化的矩陣/向量運算。這五篇範例展示其基本用法與幾種進階變體。

## 一、simpleCUBLAS——最基本的cuBLAS GEMM呼叫流程

```cpp
cublasHandle_t handle;
cublasCreate(&handle);                                      // 建立cuBLAS操作所需的控制代碼（handle）
cublasSetVector(n2, sizeof(h_A[0]), h_A, 1, d_A, 1);          // 把host端資料搬到device端（cuBLAS自己的資料搬運輔助函式）
cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_A, N, d_B, N, &beta, d_C, N);  // 呼叫GEMM：C = alpha*A*B + beta*C
cublasGetVector(n2, sizeof(h_C[0]), d_C, 1, h_C, 1);          // 把結果搬回host端
```
`cublasSgemm()`（單精度浮點矩陣乘加）是整個 cuBLAS 函式庫最核心的操作之一——`GEMM`（General Matrix Multiply）泛指 `C = alpha*op(A)*op(B) + beta*C` 這種一般化的矩陣乘加運算（`op()` 可以是轉置或不轉置，由 `CUBLAS_OP_N`/`CUBLAS_OP_T` 控制）。使用 cuBLAS 前必須先用 `cublasCreate()` 建立一個控制代碼（類似 cuSPARSE 的 handle，封裝了函式庫內部狀態），之後的所有呼叫都透過這個 handle 進行。

## 二、simpleCUBLAS_LU——批次LU分解

```cpp
cublasDgetrfBatched(handle, n, A, lda, P, info, batchSize);   // 對一批（batchSize個）矩陣同時做LU分解
```
`cublasDgetrfBatched()` 示範 cuBLAS 的**批次（Batched）**矩陣分解 API：LU 分解（把矩陣 `A` 分解成下三角矩陣 `L` 與上三角矩陣 `U` 的乘積，`A = LU`）是求解線性方程組、計算行列式等運算的基礎步驟。當需要同時對**大量彼此獨立的小矩陣**做 LU 分解時（例如許多獨立的小型線性系統），`Batched` 版本的 API 讓這些矩陣能在一次函式呼叫中被一起處理，避免為每個矩陣各自呼叫一次函式所產生的大量 kernel 啟動開銷。

## 三、simpleCUBLASXT——自動跨多GPU切分的GEMM

```cpp
cublasXtHandle_t handle;
cublasXtCreate(&handle);
cublasXtDeviceSelect(handle, num_of_devices, devices);         // 指定這個CUBLAS-XT控制代碼可以使用哪些GPU裝置
cublasXtSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, h_A, N, h_B, N, &beta, h_C, N);  // 呼叫方式與一般cublasSgemm幾乎相同
```
**CUBLAS-XT** 是 cuBLAS 的多 GPU 延伸版本：呼叫介面與一般的 `cublasSgemm()` 幾乎一模一樣（甚至可以直接傳入 host 端指標），但函式庫內部會**自動**把大型矩陣運算依據 `cublasXtDeviceSelect()` 指定的多張 GPU 自動切分分配工作、各自計算後再合併結果，完全不需要程式設計者自己手動管理資料如何在多張卡之間切分與搬運——這跟 [[CUDA125-SMP-4Libraries-01-ConjugateGradientFamily]] 中 `conjugateGradientMultiDeviceCG` 需要手動管理 Unified Memory 提示與跨裝置 Cooperative Groups 的多 GPU 做法形成鮮明對比：CUBLAS-XT 是「函式庫自動幫你處理多 GPU」的高階抽象，犧牲一些控制彈性換取極簡的使用方式。

## 四、batchCUBLAS——批次GEMM，大量小矩陣的高吞吐量處理

```cpp
cublasSgemmBatched(handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc, batchCount);  // 一次呼叫處理batchCount組獨立的矩陣乘法
```
當應用情境是「需要做**非常多次**、但每次規模都偏小的矩陣乘法」（例如對一批獨立的小型神經網路層做推論，或是許多獨立子問題各自的小矩陣運算）時，若逐一呼叫 `cublasSgemm()`，每次呼叫的額外開銷（函式呼叫、kernel 啟動）相對於實際運算量會顯得过重，無法充分利用 GPU 的平行運算能力。`cublasSgemmBatched()`／`cublasDgemmBatched()` 讓大量彼此獨立的小矩陣乘法能被打包成**一次** API 呼叫一起送進 GPU 執行，讓 GPU 能用更有效率的方式排程這些小型工作，大幅提升整體吞吐量——這與 [[CUDA125-SMP-3Features-03-cdpSimplePrint_cdpSimpleQuicksort]] 中談到的「kernel 啟動開銷需要被妥善分攤」是同一個效能工程主題：面對大量細碎工作時，批次化處理（而非逐一處理）幾乎總是更有效率的策略。

## 五、matrixMulCUBLAS——cuBLAS對照手寫kernel的效能展示

本範例用矩陣乘法作為基準，對照兩種實作：一是 [官方程式設計指南第三章] 介紹的手寫 CUDA kernel 矩陣乘法（教學用，展示基本的共享記憶體分塊技巧），二是直接呼叫 `cublasSgemm()`。這個對照直接點出使用官方函式庫的價值所在：cuBLAS 內部的 GEMM 實作經過 NVIDIA 工程團隊針對各世代 GPU 架構（暫存器配置、共享記憶體分塊大小、指令排程等微架構細節）做過深度最佳化，其效能通常遠勝於一般工程師自己手寫的教學版本 kernel——這也是本分類（4_CUDA_Libraries）存在的核心理由：對於像矩陣乘法、FFT、稀疏矩陣運算這類已經被研究得非常透徹的標準運算，直接呼叫官方函式庫，通常比自己重新實作更划算。

## 相關筆記

- [[CUDA125-SMP-4Libraries-01-ConjugateGradientFamily]]（cuSPARSE/cuBLAS組合應用的基礎，本篇進一步聚焦cuBLAS本身的API家族）
- 本分類後續還有 cuSolver（更高階的線性代數求解器，建構在cuBLAS/cuSPARSE之上）相關範例，形成「底層BLAS原語 → 高階求解器」的函式庫層級關係
