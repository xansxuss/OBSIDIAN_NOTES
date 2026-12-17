---
title: CUDA Best Practices Ch19 - nvcc Compiler Switches
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-best-practices-guide/index.html#nvcc-compiler-switches
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: nvcc 重要旗標速查：暫存器、ptxas 診斷、fast math 與多架構 Fat Binary
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - best-practices
  - nvcc
  - fast-math
  - nvidia
---

# 第 19 章 nvcc Compiler Switches

### 重要旗標速查表

| 旗標 | 用途 |
|------|------|
| `-maxrregcount=N` | 限制每個 kernel 最多使用的暫存器數（檔案層級）|
| `--ptxas-options=-v` 或 `-Xptxas=-v` | 列出每個 kernel 的暫存器/Shared/Constant 記憶體用量 |
| `-ftz=true` | Denormalized 數字清零（Flush to Zero），提升速度 |
| `-prec-div=false` | 使用較低精度的除法運算，提升速度 |
| `-prec-sqrt=false` | 使用較低精度的平方根，提升速度 |
| `-use_fast_math` | 一次性套用所有快速數學優化（`-ftz=true -prec-div=false -prec-sqrt=false` + 所有函式改用 intrinsic） |

### 暫存器控制

```bash
# 整個檔案限制
nvcc -maxrregcount=32 mykernel.cu

# 單一 kernel 更精確控制（在程式碼中）
__global__ void __launch_bounds__(128, 4) myKernel(...) { ... }
# maxThreadsPerBlock=128, minBlocksPerMultiprocessor=4
```

### 診斷資訊

```bash
# 查看每個 kernel 的資源使用情況
nvcc -Xptxas=-v mykernel.cu
# 輸出範例：
# ptxas info    : Compiling entry function 'myKernel'
# ptxas info    : Used 32 registers, 4096+0 bytes smem, 64 bytes cmem[0]
```

### 快速數學模式

```bash
# 分開設定
nvcc -ftz=true -prec-div=false -prec-sqrt=false mykernel.cu

# 或一次全開（等同上面三個 + 所有 functionName() → __functionName()）
nvcc -use_fast_math mykernel.cu
```

> ⚠️ `-use_fast_math` 會將所有 `sinf()`, `cosf()` 等標準函式替換為精度較低的 intrinsic，需確認應用程式對精度的要求

### 多架構 Fat Binary 建置（部署用）

```bash
nvcc -gencode arch=compute_70,code=sm_70 \
     -gencode arch=compute_80,code=sm_80 \
     -gencode arch=compute_89,code=sm_89 \
     -gencode arch=compute_89,code=compute_89 \
     mykernel.cu -o myapp
```


相關：精度影響見 [[CUDA-MathAPI-01-OverviewAndConventions]]、[[CUDA-BestPractices-06-GettingRightAnswer]]。

---
上一章：[[CUDA-BestPractices-18-RecommendationsAndBestPractices]]｜索引：[[BestPractices/_index|Best Practices 索引]]｜下一章：—
