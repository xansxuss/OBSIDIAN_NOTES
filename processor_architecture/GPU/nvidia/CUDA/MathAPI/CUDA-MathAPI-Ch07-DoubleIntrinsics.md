---
title: CUDA Math API Ch7 - Double Precision Intrinsics
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__DOUBLE.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 雙精度 intrinsic 28 個：add/sub/mul/div/fma/rcp/sqrt 的四種捨入版本
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - intrinsics
  - rounding-mode
  - double
  - nvidia
---

# 第 7 章 Double Precision Intrinsics

## 1. 完整函式清單（28 個）

`__dadd_rd` `__dadd_rn` `__dadd_ru` `__dadd_rz` `__ddiv_rd` `__ddiv_rn` `__ddiv_ru` `__ddiv_rz` `__dmul_rd` `__dmul_rn` `__dmul_ru` `__dmul_rz` `__drcp_rd` `__drcp_rn` `__drcp_ru` `__drcp_rz` `__dsqrt_rd` `__dsqrt_rn` `__dsqrt_ru` `__dsqrt_rz` `__dsub_rd` `__dsub_rn` `__dsub_ru` `__dsub_rz` `__fma_rd` `__fma_rn` `__fma_ru` `__fma_rz`

## 2. 結構

只有基本運算，每種都有四個捨入版本（`*` = `rn rz ru rd`）：

| 運算 | 函式 |
|------|------|
| 加 | `__dadd_*` |
| 減 | `__dsub_*` |
| 乘 | `__dmul_*` |
| 除 | `__ddiv_*` |
| 乘加 | `__fma_*` |
| 倒數 | `__drcp_*` |
| 平方根 | `__dsqrt_*` |

**沒有** `__dsin` 一類的快速近似函式。

## 3. 用途

```cpp
// 區間加法（double）：下界往下捨入、上界往上捨入
struct IntervalD { double lo, hi; };
__device__ IntervalD add(IntervalD a, IntervalD b) {
    return { __dadd_rd(a.lo, b.lo), __dadd_ru(a.hi, b.hi) };
}
```

與單精度對應表：`__fadd_*`→`__dadd_*`、`__fmul_*`→`__dmul_*`、`__fdiv_*`→`__ddiv_*`、`__frcp_*`→`__drcp_*`、`__fsqrt_*`→`__dsqrt_*`、`__fmaf_*`→`__fma_*`（見 [[CUDA-MathAPI-Ch05-SingleIntrinsics]]）。

`__dmul_rn` 等同樣不會被編譯器融合成 FMA。

---
上一章：[[CUDA-MathAPI-Ch06-DoubleMath]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch08-TypeCasting]]
