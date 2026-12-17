---
title: cuBLAS Ch02 - Using the cuBLAS API (General Description, Datatypes, Helper Functions)
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLAS Context/Thread Safety/Results Reproducibility/Scalar Parameters/Streams/Batching/Tensor Core/CUDA Graphs/64-bit介面，與Helper函式/資料型別分類
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLAS
  - cublasHandle
  - tensor-core
  - cuda-graphs
  - nvidia
---

# 第 2 章 Using the cuBLAS API（2.1~2.4：概念與輔助函式）

本章內容龐大，拆成兩篇：本篇涵蓋 2.1 General Description、2.2~2.3 資料型別、2.4 Helper Functions；Level-1/2/3 與 Extension 函式族見 [[cuBLAS-Ch02-LevelFunctions|Ch02 續篇：Level函式族]]。

## 1. General Description —— 2.1

| 子節 | 重點 |
|------|------|
| Error Status | 所有函式回傳 `cublasStatus_t` |
| cuBLAS Context | `cublasCreate()` 取得 handle(綁定建立時的 device/context) → 每次呼叫傳入 → `cublasDestroy()` 釋放；多 GPU 需各自建立 handle 並先 `cudaSetDevice()` |
| Thread Safety | 函式可跨 host thread 呼叫；但多執行緒共用同一 handle 時，改設定或銷毀會影響所有執行緒，不建議共用 |
| Results Reproducibility | 同 toolkit 版本/架構/SM數量下結果位元級一致；跨版本、多 stream 併行、fixed-point emulation、`symv`/`hemv` 用 atomics 時不保證。可用每 stream 獨立 workspace、每 stream 一個 handle、`CUBLAS_WORKSPACE_CONFIG` 環境變數改善 |
| Scalar Parameters | alpha/beta 與回傳純量(如`dot`/`nrm2`)可用 host 或 device 指標傳遞；Host 模式會等待結果回 CPU，Device 模式立即返回、需自行同步後才能讀取 |
| Parallelism with Streams | 每工作建立 CUDA stream，`cublasSetStream()` 指定（**注意：會把 workspace 重設為預設池**），讓運算重疊；建議搭配裝置端純量與新 API |
| Batching Kernels | 大量小矩陣各放不同 stream 並行執行，實務上同時執行 kernel 上限約 32 個 |
| Cache Configuration | cuBLAS 不自行調整 L1/shared memory 比例，沿用現有設定（可用 `cudaDeviceSetCacheConfig`/`cudaFuncSetCacheConfig` 調整），Level-3 例程較依賴 shared memory |
| Static Library Support | `libcublas_static.a` 需一併連結 `libculibos.a`(g++ 可能還需 `cudart_static`/`pthread`/`dl`)；11.2 起改用 typed 函式可減少靜態連結體積 |
| GEMM Algorithms Numerical Behavior | Split-K 沿 K 維度切分再加總；compute type 高於輸出型別時中間加總可能溢位，可用 `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` 搭配 `cublasSetMathMode()` 控制 |
| Tensor Core Usage | CUDA 11.0 起自動使用 Tensor Core(除非選 pedantic 模式)；矩陣維度/leading dimension/指標需 16-byte 對齊才有最佳效能，FP8 **必須**對齊；`CUBLAS_TENSOR_OP_MATH` 已棄用 |
| CUDA Graphs Support | 多數可被 stream capture 錄製；會強制同步寫回 host 的例程(如 host pointer mode 的 `dot`)例外；Host 模式的 alpha/beta 在錄製時固定，device 指標則執行時讀取；子 graph 建議用 `cublasSetWorkspace()` 自備 workspace；CiG context 不支援 `cudaMallocAsync` |
| 64-bit Integer Interface | CUDA 12 起，函式名稱加 `_64` 後綴，維度/leading dimension/增量參數改為 `int64_t`(如 `cublasSsyr_64`)；並非所有函式都有對應版本 |

## 2. cuBLAS / CUDA Datatypes Reference —— 2.2~2.3

| 型別 | 用途 |
|------|------|
| `cublasHandle_t` | 不透明 context 指標，`cublasCreate`建立/`cublasDestroy`釋放 |
| `cublasStatus_t` | 回傳狀態碼 |
| `cublasOperation_t` | 矩陣運算選項：不轉置(N)/轉置(T)/共軛轉置(C) |
| `cublasFillMode_t` | 指定矩陣哪一半有效(下三角/上三角/全部) |
| `cublasDiagType_t` | 主對角線是否為單位元素(unit)，是則不讀寫對角線 |
| `cublasSideMode_t` | 矩陣在方程式中位於左側或右側 |
| `cublasPointerMode_t` | 純量參數/結果走 host 或 device 指標 |
| `cublasAtomicsMode_t` | 是否允許 atomics 替代實作(較快但犧牲位元級可重現性) |
| `cublasGemmAlgo_t` | GEMM 演算法選擇，主要適用 sm_75 以前架構，sm_80+ 無效、部分已棄用 |
| `cublasMath_t` | 計算精度模式旗標：預設/pedantic/TF32/BF16x9/FP64 fixed-point模擬/禁止降低精度歸約 |
| `cublasComputeType_t` | `cublasGemmEx`/`cublasLtMatmul`等用的計算精度(16F/32F/64F/32I及各種快速/模擬模式) |

## 3. Helper Function Reference —— 2.4（共 40 個函式，依功能分類）

| 分類 | 代表函式／用途 |
|------|---------------|
| 生命週期與版本 | `cublasCreate`/`cublasDestroy`/`cublasGetVersion`/`cublasGetProperty`/`cublasGetStatusName`/`cublasGetStatusString` |
| Stream 與 workspace | `cublasSetStream`/`cublasGetStream`/`cublasSetWorkspace` |
| Pointer mode | `cublasGetPointerMode`/`cublasSetPointerMode` |
| 資料搬移 | `cublasSetVector`/`cublasGetVector`/`cublasSetMatrix`/`cublasGetMatrix`，各有 `Async` 非同步版本 |
| Atomics mode | `cublasSetAtomicsMode`/`cublasGetAtomicsMode` |
| Math mode / SM 數量 | `cublasSetMathMode`/`cublasGetMathMode`、`cublasSetSmCountTarget`/`cublasGetSmCountTarget`(覆寫可用 SM 數量，利於與其他工作共存) |
| 浮點模擬設定 | `cublasSetEmulationStrategy`、Fixed-Point mantissa 控制系列函式（見 [[cuBLAS-Ch01-Introduction]]） |
| Logger | `cublasLoggerConfigure`/`cublasSetLoggerCallback`/`cublasGetLoggerCallback` |

---
上一章：[[cuBLAS-Ch01-Introduction]]｜索引：[[cuBLAS-_index|cuBLAS 索引]]｜下一篇：[[cuBLAS-Ch02-LevelFunctions]]
