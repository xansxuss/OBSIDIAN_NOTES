---
title: cuBLAS Ch03 - Using the cuBLASLt API
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLASLt輕量GEMM函式庫，涵蓋問題規模限制、啟發式快取、FP8/FP4低精度scaling機制、批次不變性與型別參考
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLASLt
  - FP8
  - FP4
  - GEMM
  - scaling-factor
  - nvidia
---

# 第 3 章 Using the cuBLASLt API

## 1. 概述
cuBLASLt 是專門處理 **GEMM(一般矩陣乘法)** 的輕量函式庫，提供比標準 cuBLAS 更彈性的 API：可自行調整矩陣佈局、輸入型別、計算型別與演算法選擇。使用者設定好參數(descriptor)後可重複使用，概念類似 [[cuBLAS-Ch01-Introduction|cuFFT 的 plan 機制]]。

## 2. General Description —— 3.1

### 2.1 Problem Size Limitations —— 3.1.1
受 CUDA grid 維度限制，部分 kernel 對 batch 大小或 m、n 有上限，超出時 cuBLASLt 會嘗試把問題拆成子問題分別執行。已知限制：
- 不支援 Amax 計算
- 矩陣佈局必須是 column-major
- 某些 epilogue 設定下不能沿 n 維度切分
- 超出上限時，使用者可自行切分問題並合併結果

### 2.2 Heuristics Cache —— 3.1.2
選擇 kernel 的啟發式運算在 **CPU 上**進行，可能耗時數十微秒。
- 建議：先用 `cublasLtMatmulAlgoGetHeuristic()` 查詢一次並重複使用（避免每次呼叫都重算）
- 若無法做到，內建快取可救急：**LRU 淘汰、執行緒安全**，容量預設 **8192 筆**，可用環境變數或函式調整，設為 0 則停用

### 2.3 Logging —— 3.1.3
環境變數：`CUBLASLT_LOG_LEVEL`、`CUBLASLT_LOG_MASK`、`CUBLASLT_LOG_FILE`，等級從關閉到 API Trace；也有實驗性的 logger callback 函式。

### 2.4 Narrow Precision Data Types Usage —— 3.1.4（低精度型別與量化）
涵蓋 **FP8**(E4M3、E5M2) 與 Blackwell 架構起支援的 **FP4**(E2M1)。為維持精度，須搭配縮放因子(scaling factor)做量化/反量化：

| Scaling 模式 | 說明 |
|---|---|
| **Tensorwide scaling** | 整個張量共用一個純量縮放因子；FP8 預設模式 |
| **Outer vector scaling** | A 的每一列、B 的每一行各自有縮放因子 |
| **1D block scaling** | 每 16、32(實驗性128)個元素共用一個縮放因子，用於 FP8/FP4，採用 MX 規範概念 |
| **128元素1D / 128×128 2D block scaling** | 針對 Hopper 架構，縮放因子型別為 FP32 |

- 縮放因子儲存採**分塊(tiled)佈局**，起始位址需 **16-byte 對齊**
- 「Per-batch Tensorwide Scaling」與「MN × K4 Layout」為實驗性功能

### 2.5 Experimental: Batch Invariance —— 3.1.5
開啟後，計算問題任一 M 或 N 子範圍的結果，都會與完整問題對應部分**逐位元相同**。
- 代價：限制演算法選擇、停用 Split-K，可能降低效能
- 目前僅支援 **compute capability 10.x** GPU，且需使用者自行保證指標與對齊條件

### 2.6 Disabling CPU Instructions —— 3.1.6
啟發式運算可能用到 AVX 等 CPU 指令，可能導致主機 CPU 降頻而影響其他程式。
- 環境變數：`CUBLASLT_DISABLE_CPU_INSTRUCTIONS_MASK`（或對應函式），預設不限制

## 3. Code Examples —— 3.2
官方頁面僅連結至 NVIDIA 的 `CUDALibrarySamples` GitHub 倉庫，流程概念上為：建立 `cublasLtHandle_t` → 建立 Matmul descriptor(`cublasLtMatmulDescCreate`) 設定運算型別/epilogue → 建立各矩陣 layout descriptor → `cublasLtMatmulAlgoGetHeuristic` 取得演算法 → 呼叫 `cublasLtMatmul` 執行。

## 4. Datatypes Reference —— 3.3（節錄）
| 型別 | 用途 |
|------|------|
| `cublasLtHandle_t` | 函式庫上下文控制代碼 |
| `cublasLtClusterShape_t` | Thread Block Cluster 形狀設定 |
| `cublasLtEpilogue_t` | GEMM 後處理選項：ReLU、GELU、Bias 及其梯度等融合運算 |

## 5. API Reference —— 3.4
主要函式包含 `cublasLtMatmul()`（執行）、`cublasLtMatmulDescCreate()`（建立運算描述子）等；完整函式簽名請參照官方 API Reference。

---
上一章：[[cuBLAS-Ch02-LevelFunctions]]｜索引：[[cuBLAS-_index|cuBLAS 索引]]｜下一章：[[cuBLAS-Ch04-cuBLASXtAPI]]
