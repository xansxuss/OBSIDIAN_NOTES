---
title: cuBLAS Ch06 - Using the cuBLAS Legacy API
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLAS舊版API(cublas.h)已棄用說明，與轉換至新版cublas_v2 API的對照規則
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLAS
  - legacy-api
  - deprecated
  - nvidia
---

# 第 6 章 Using the cuBLAS Legacy API

## 1. 概述
舊版 API(`cublas.h`)**已棄用**，未來版本會移除。

- **不具執行緒安全性**，建議單執行緒使用
- 主要為了與 Fortran 相容而保留
- 新專案應一律改用新版 API（見 [[cuBLAS-Ch02-UsingCuBLASAPI]]）

## 2. 章節內容對照（6.1~6.9）
| 子節 | 內容 |
|------|------|
| 6.1 Error Status | 錯誤狀態處理 |
| 6.2 Initialization and Shutdown | 初始化與關閉流程 |
| 6.3 Thread Safety | 執行緒安全限制說明 |
| 6.4 Memory Management | 記憶體配置：`cublasAlloc()`/`cublasFree()`（新 API 中已棄用） |
| 6.5 Scalar Parameters | 純量參數傳遞方式 |
| 6.6 Helper Functions | 輔助函式 |
| 6.7 Level-1 Functions | 向量運算 |
| 6.8 Level-2/3 Functions | 矩陣向量／矩陣矩陣運算 |
| 6.9 Examples | 1-based 與 0-based 索引範例程式 |

## 3. 從 Legacy 轉換到新版 API 的規則
- 改用 `cublasCreate()` 建立 handle，取代舊版的隱含全域狀態初始化
- 以列舉型別（如 `CUBLAS_OP_N`、`CUBLAS_OP_T`）取代字元參數（如 `'N'`、`'T'`）
- 所有函式呼叫需明確傳入 handle 作為第一個參數
- `cublasSetKernelStream()` 更名為 `cublasSetStream()`

> **提醒**：同一編譯單元不可同時引入 `cublas.h` 與 `cublas_v2.h`，否則會因符號重複宣告而編譯失敗（見 [[cuBLAS-Ch01-Introduction]]）。

---
上一章：[[cuBLAS-Ch05-cuBLASDxAPI]]｜索引：[[cuBLAS-_index|cuBLAS 索引]]｜下一章：[[cuBLAS-Ch07to10-FortranToolsNotices]]
