---
title: CUDA Math API Ch5 - Single Precision Intrinsics
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 單精度 intrinsic 45 個：快速近似函式與可指定捨入模式的 add/sub/mul/div/fma/rcp/sqrt
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - intrinsics
  - fast-math
  - rounding-mode
  - nvidia
---

# 第 5 章 Single Precision Intrinsics

與標準版的取捨見 [[CUDA-MathAPI-Ch04-SingleMath]]、[[CUDA-MathAPI-01-OverviewAndConventions]]；指令層優化見 [[CUDA-BestPractices-11-InstructionOptimization]]。

## 1. 完整函式清單（45 個）

`__cosf` `__exp10f` `__expf` `__fadd_rd` `__fadd_rn` `__fadd_ru` `__fadd_rz` `__fdiv_rd` `__fdiv_rn` `__fdiv_ru` `__fdiv_rz` `__fdividef` `__fmaf_ieee_rd` `__fmaf_ieee_rn` `__fmaf_ieee_ru` `__fmaf_ieee_rz` `__fmaf_rd` `__fmaf_rn` `__fmaf_ru` `__fmaf_rz` `__fmul_rd` `__fmul_rn` `__fmul_ru` `__fmul_rz` `__frcp_rd` `__frcp_rn` `__frcp_ru` `__frcp_rz` `__frsqrt_rn` `__fsqrt_rd` `__fsqrt_rn` `__fsqrt_ru` `__fsqrt_rz` `__fsub_rd` `__fsub_rn` `__fsub_ru` `__fsub_rz` `__log10f` `__log2f` `__logf` `__powf` `__saturatef` `__sincosf` `__sinf` `__tanf`

## 2. 快速近似函式

| 函式 | 對應標準函式 |
|------|--------------|
| `__sinf` `__cosf` `__tanf` `__sincosf` | `sinf` `cosf` `tanf` `sincosf` |
| `__expf` `__exp10f` | `expf` `exp10f` |
| `__logf` `__log2f` `__log10f` | `logf` `log2f` `log10f` |
| `__powf` | `powf` |
| `__fdividef(x,y)` | `x / y` |
| `__saturatef(x)` | 夾到 [0, 1] |

`-use_fast_math` 會把標準函式自動替換成這些 intrinsic。

## 3. 指定捨入模式的運算

| 運算 | 函式 |
|------|------|
| 加 / 減 / 乘 / 除 | `__fadd_*` `__fsub_*` `__fmul_*` `__fdiv_*`（`*` = `rn rz ru rd`） |
| 乘加 | `__fmaf_*`、`__fmaf_ieee_*` |
| 倒數 | `__frcp_*` |
| 平方根 | `__fsqrt_*` |
| 倒數平方根 | `__frsqrt_rn`（只有 rn） |

為什麼要用：`__fadd_rn` / `__fmul_rn` **不會被編譯器融合成 FMA**，能保證運算順序與捨入。

```cpp
// Kahan 補償求和：編譯器若融合或重排會破壞補償項
__device__ float kahanSum(const float *a, int n) {
    float sum = 0.f, c = 0.f;
    for (int i = 0; i < n; ++i) {
        float y = __fsub_rn(a[i], c);
        float t = __fadd_rn(sum, y);
        c = __fsub_rn(__fsub_rn(t, sum), y);
        sum = t;
    }
    return sum;
}

// 區間算術：下界往下捨入、上界往上捨入
struct Interval { float lo, hi; };
__device__ Interval add(Interval a, Interval b) {
    return { __fadd_rd(a.lo, b.lo), __fadd_ru(a.hi, b.hi) };
}
```

## 4. 注意

- 快速近似函式的誤差比標準版大，且引數範圍越大誤差越大；各頁面指向 Programming Guide 附錄查精度
- `__fdividef` 對極大除數的結果與 IEEE 除法不同，需先確認輸入範圍
- 不要預設 intrinsic 一定較快，請用 Nsight Compute 量測

---
上一章：[[CUDA-MathAPI-Ch04-SingleMath]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch06-DoubleMath]]
