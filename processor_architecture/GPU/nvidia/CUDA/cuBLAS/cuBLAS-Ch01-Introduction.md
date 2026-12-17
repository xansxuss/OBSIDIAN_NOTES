---
title: cuBLAS Ch01 - Introduction
source: https://docs.nvidia.com/cuda/cublas/index.html
author: NVIDIA Corporation
published:
created: 2026-12-17
description: cuBLAS四組API定位、column-major資料佈局、新舊API差異、Forward Compatibility、CUDA12.9浮點數模擬(BF16x9/Fixed-Point)
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - cuBLAS
  - BLAS
  - column-major
  - floating-point-emulation
  - nvidia
---

# 第 1 章 Introduction

## 1. 函式庫定位
cuBLAS 是建構在 CUDA runtime 上的 BLAS(Basic Linear Algebra Subprograms) 實作，讓程式透過 GPU 加速矩陣/向量運算。提供四組 API：

| API | 定位 |
|-----|------|
| **cuBLAS** | 基本 API |
| **cuBLASXt** | 多 GPU 與主機端資料調度（見 [[cuBLAS-Ch04-cuBLASXtAPI]]） |
| **cuBLASLt** | 彈性 GEMM 介面，CUDA 10.1 起提供（見 [[cuBLAS-Ch03-cuBLASLtAPI]]） |
| **cuBLASDx** | 不隨 CUDA Toolkit 發布的獨立套件（見 [[cuBLAS-Ch05-cuBLASDxAPI]]） |

基本流程：在 GPU 配置矩陣/向量記憶體 → 填入資料 → 呼叫函式運算 → 結果複製回主機。

## 2. Data Layout（資料佈局）—— 1.1
- cuBLAS 採用 **column-major 儲存**與 **1-based 索引**，以便與 Fortran 相容
- C/C++ 是 row-major，需用巨集轉換：
  - 1-based：`IDX2F(i,j,ld) ((((j)-1)*(ld))+((i)-1))`
  - 0-based：`IDX2C(i,j,ld) (((j)*(ld))+(i))`
- `ld`(leading dimension) 為配置矩陣的列數，即使只使用子矩陣也一樣

## 3. New and Legacy API（新舊 API 差異）—— 1.2
| | 新 API(`cublas_v2.h`) | 舊 API(`cublas.h`) |
|---|---|---|
| Handle | 每次呼叫須明確傳入，支援多執行緒/多GPU，函式可重入 | 隱含全域狀態 |
| α/β/回傳純量 | 可放在 host 或 device（參照傳遞），利於非同步執行 | 僅限 host |
| 回傳值 | 皆為 `cublasStatus_t` | 同左，但已棄用 |
| 備註 | `cublasAlloc`/`cublasFree` 已棄用；`cublasSetKernelStream`→`cublasSetStream` | 已棄用，未來版本將移除 |

> 同一編譯單元不能同時引入兩個標頭檔；兩套 API 由同一個動態函式庫實作。

## 4. Example Code —— 1.3
提供 1-based 與 0-based 兩種索引範例：`cublasSetMatrix` 上傳資料 → `cublasSscal` 縮放子矩陣 → `cublasGetMatrix` 下載結果。

## 5. Forward Compatibility —— 1.4
- 多數情況下可透過 **PTX JIT** 在未來 GPU 上運作
- 限制：①新硬體效能不保證優於舊硬體 ②FP4/FP8 與分塊(tiled) 8-bit 整數佈局的向前相容性有限

## 6. Floating Point Emulation —— 1.5（CUDA 12.9 新功能）
原理：把輸入轉成多個低精度數值，利用低精度硬體算出部分結果，再合併回全精度。

### 6.1 BF16x9 —— 1.5.1
- 模擬 **FP32**；支援 CC 10.0、10.3，需 CUDA 12.9+
- FP32 數值可精確表示為三個 BF16 之和：`a = a₀ + 2⁻⁸a₁ + 2⁻¹⁶a₂`，展開乘加後交由 BF16 Tensor Core 計算
- 只有當 BF16 峰值吞吐量 **超過 FP32 九倍以上**才有效能優勢，需特殊硬體功能，僅部分架構支援

### 6.2 Fixed-Point —— 1.5.2
- 模擬 **FP64**；支援 CC 8.x/9.0/10.x/11.0/12.x，需 CUDA 13.0u2+
- 基於 Ozaki-I／Ozaki-II 方案：輸入轉為「共享 2 的冪次縮放因子 × M 位元整數尾數」
- **Dynamic Mantissa Control(預設)**：ADP 框架自動算出達 FP64 精度所需位元數，超過上限則退回原生 FP64
- **Fixed Mantissa Control**：使用者指定固定位元數，位元數越低越快、越高越精確（預設 55 位元）
- 需要 workspace（上限 8GB），建議用 `cublasSetWorkspace()` 預先配置以確保可重現性與效能；動態配置失敗則退回非模擬路徑
- 環境變數：`CUBLAS_EMULATION_STRATEGY`、`CUBLAS_EMULATE_DOUBLE_PRECISION`、`CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT`
- 特殊值支援：BF16x9 可隱式支援 NaN；Fixed-Point 不支援隱式特殊值處理

---
索引：[[cuBLAS-_index|cuBLAS 索引]]｜下一章：[[cuBLAS-Ch02-UsingCuBLASAPI]]
