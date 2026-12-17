---
title: cuBLAS Ch04 - Using the cuBLASXt API
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLASXt多GPU主機端介面，涵蓋Tiling分塊設計、CPU-GPU混合計算、結果可重現性與資料型別/輔助函式/數學函式參考
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLASXt
  - multi-GPU
  - tiling
  - nvidia
---

# 第 4 章 Using the cuBLASXt API

## 1. 總覽與設計 —— 4.1
cuBLASXt 提供**多 GPU 的主機端介面**：應用程式只需在主機記憶體配置矩陣，矩陣大小沒有限制，但**只支援 BLAS3 類運算**(如矩陣乘法)，且**只能在 64 位元平台使用**。

### 1.1 Tiling（分塊設計）
- 矩陣切成 `BlockDim × BlockDim` 的方塊，以 **round-robin** 方式分配給各 GPU
- 每個 GPU 由**一個 CPU 執行緒**負責搬運資料與計算
- 邊界不完整的方塊**不補零**，但可能造成各 GPU 負載不均

### 1.2 Hybrid CPU-GPU Computation（CPU-GPU 混合計算）
- 可透過 `cublasXtSetCpuRoutine` 與 `cublasXtSetCpuRatio` 讓 CPU 分擔部分工作
- **目前只支援 xGEMM**
- 若矩陣已位於 GPU 上，此功能會被忽略

### 1.3 Results Reproducibility（結果可重現性）
同一版本工具包下，若滿足以下條件，結果可達位元層級相同：
- GPU 的計算能力(compute capability)與 SM 數量相同
- tile 大小不變
- CPU 部分的 BLAS 實作也保證可重現

## 2. Datatypes —— 4.2
| 型別 | 用途 |
|------|------|
| `cublasXtHandle_t` | cuBLASXt 上下文控制代碼，需先建立、用完後銷毀 |
| `cublasXtOpType_t` | 指定精度(float/double/單精度複數/雙精度複數) |
| `cublasXtBlasOp_t` | 列出支援的運算：GEMM、SYRK、HERK、SYMM、HEMM、TRSM、SYR2K、HER2K、SPMM、SYRKX、HERKX |
| `cublasXtPinningMemMode_t` | 開啟/關閉記憶體鎖頁(pinning)模式，**預設關閉** |

## 3. Helper Function Reference —— 4.3
| 分類 | 函式 |
|------|------|
| 建立/銷毀 | `cublasXtCreate`、`cublasXtDestroy` |
| 裝置選擇 | `cublasXtDeviceSelect`（建議只呼叫一次，配置固定） |
| 分塊大小 | `cublasXtSetBlockDim`、`cublasXtGetBlockDim` |
| CPU 混合計算設定 | `cublasXtSetCpuRoutine`、`cublasXtSetCpuRatio` |
| 鎖頁模式 | `cublasXtSetPinningMemMode`、`cublasXtGetPinningMemMode`（鎖頁有助傳輸效能，但多執行緒下可能有風險） |

## 4. Math Functions Reference —— 4.4
涵蓋 `gemm`、`hemm`、`symm`、`syrk`、`syr2k`、`syrkx`、`herk`、`her2k`、`herkx`、`trsm`、`trmm`、`spmm`，每種皆依 S/D/C/Z 精度提供版本。

- **`trmm`**：採**非原地(out-of-place)**設計，結果寫入 C（與一般 Level-3 trmm 不同，見 [[cuBLAS-Ch02-LevelFunctions]]）
- **`spmm`**：壓縮矩陣 AP 必須位於主機或受管記憶體(managed memory)

---
上一章：[[cuBLAS-Ch03-cuBLASLtAPI]]｜索引：[[cuBLAS-_index|cuBLAS 索引]]｜下一章：[[cuBLAS-Ch05-cuBLASDxAPI]]
