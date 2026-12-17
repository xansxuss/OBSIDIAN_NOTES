---
title: cuBLAS Ch02 續篇 - Level-1/2/3 Function Reference 與 BLAS-like Extension
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLAS Level-1向量運算、Level-2矩陣向量運算、Level-3矩陣矩陣運算(GEMM家族)、BLAS-like Extension(批次/混合精度Ex函式)分類總覽
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLAS
  - GEMM
  - BLAS-level
  - batched
  - nvidia
---

# 第 2 章 Using the cuBLAS API（2.5~2.8：函式族總覽）

承接 [[cuBLAS-Ch02-UsingCuBLASAPI]]，BLAS 依運算複雜度分三個 Level，加上 cuBLAS 自家擴充。命名沿用傳統 BLAS 字首規則：`S`(單精度實數)/`D`(雙精度實數)/`C`(單精度複數)/`Z`(雙精度複數)/`H`(半精度)。

## 1. Level-1 Function Reference —— 2.5（向量-向量運算）
| 函式 | 說明 |
|------|------|
| `amax`／`amin` | 絕對值最大/最小元素的索引 |
| `asum` | 絕對值總和 |
| `axpy` | `y = αx + y` |
| `copy` | 向量複製 |
| `dot` | 內積 |
| `nrm2` | 歐幾里得範數(L2 norm) |
| `rot`／`rotg`／`rotm`／`rotmg` | Givens 旋轉與修改版 Givens 旋轉（產生/套用） |
| `scal` | 純量縮放 `x = αx` |
| `swap` | 兩向量內容互換 |

## 2. Level-2 Function Reference —— 2.6（矩陣-向量運算，共 25 種）
依矩陣結構分類：
- **一般矩陣**：`gemv`(矩陣向量乘)、`ger`(外積更新)
- **帶狀矩陣(banded)**：`gbmv`、`sbmv`、`hbmv`
- **對稱矩陣**：`symv`、`syr`、`syr2`
- **Hermitian(複數共軛對稱)矩陣**：`hemv`、`her`、`her2`
- **packed 儲存格式**(只存半邊矩陣省記憶體)：`spmv`、`spr`、`spr2`、`hpmv`、`hpr`、`hpr2`
- **packed 三角矩陣**：`tpmv`、`tpsv`
- **帶狀三角矩陣**：`tbmv`、`tbsv`
- **一般三角矩陣**：`trmv`、`trsv`
- **批次版本**：`gemvBatched`、`gemvStridedBatched`

## 3. Level-3 Function Reference —— 2.7（矩陣-矩陣運算，共 16 種）
| 函式 | 說明 |
|------|------|
| `gemm` | 一般矩陣乘法 `C = αAB + βC`，cuBLAS 最核心也最常用的函式 |
| `gemm3m` | 複數矩陣乘法，用 3 次實數乘法技巧減少運算量 |
| `gemmBatched`／`gemmStridedBatched`／`gemmGroupedBatched` | 批次 GEMM，分別對應「指標陣列」「固定間距跨矩陣」「分組且各組可不同大小」三種批次模式 |
| `symm`／`hemm` | 對稱／Hermitian 矩陣乘法 |
| `syrk`／`syr2k`／`syrkx` | 對稱秩更新（`syrkx` 為擴充版，允許非對稱輸入） |
| `herk`／`her2k`／`herkx` | Hermitian 版本的秩更新 |
| `trmm` | 三角矩陣乘法 |
| `trsm`／`trsmBatched` | 三角矩陣方程求解（常用於 LU 分解後的回代求解） |

## 4. BLAS-like Extension —— 2.8（cuBLAS 自家擴充，共 24 種）
| 分類 | 函式 | 說明 |
|------|------|------|
| 矩陣運算 | `geam` | 矩陣加法/轉置組合 `C = αA + βB` |
| | `dgmm` | 矩陣與對角矩陣相乘 |
| 批次線性代數 | `getrfBatched`／`getrsBatched`／`getriBatched` | 批次 LU 分解／求解／求逆 |
| | `matinvBatched` | 批次矩陣求逆（直接法，適合小矩陣） |
| | `geqrfBatched`／`gelsBatched` | 批次 QR 分解／最小平方法求解 |
| 格式轉換 | `tpttr`／`trttp` | packed ↔ 一般三角矩陣格式互轉 |
| 混合精度 GEMM | `gemmEx`／`cublasGemmEx` | 輸入輸出可用不同資料型別，並指定 `cublasComputeType_t` |
| | `cublasGemmBatchedEx`／`cublasGemmStridedBatchedEx`／`cublasGemmGroupedBatchedEx` | 對應的批次混合精度版本 |
| Ex 系列擴充 | `cublasCsyrkEx`／`Csyrk3mEx`／`CherkEx`／`Cherk3mEx` | 複數秩更新的混合精度版本 |
| | `cublasNrm2Ex`／`AxpyEx`／`DotEx`／`RotEx`／`ScalEx` | Level-1 函式的混合精度版本 |

## 5. 選用建議
- 需要矩陣乘法：優先用 `gemm`／`gemmEx`；若型別混合（如 FP16 輸入、FP32 累加）用 `gemmEx` 並指定 `cublasComputeType_t`
- 大量小矩陣（如批次推論、科學運算批次求解）：優先考慮 `*Batched`／`*StridedBatched` 系列，比逐一呼叫並搭配 stream 更省開銷
- 需要更細緻控制演算法選擇、workspace、epilogue 融合：改用 [[cuBLAS-Ch03-cuBLASLtAPI|cuBLASLt API]]

---
上一篇：[[cuBLAS-Ch02-UsingCuBLASAPI]]｜索引：[[cuBLAS-_index|cuBLAS 索引]]｜下一章：[[cuBLAS-Ch03-cuBLASLtAPI]]
