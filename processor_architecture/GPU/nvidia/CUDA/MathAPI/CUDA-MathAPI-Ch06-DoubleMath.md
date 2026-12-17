---
title: CUDA Math API Ch6 - Double Precision Mathematical Functions
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 雙精度標準數學函式 89 個，與單精度章節一一對應（無 f 後綴）
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - double-precision
  - libm
  - nvidia
---

# 第 6 章 Double Precision Mathematical Functions

與 [[CUDA-MathAPI-Ch04-SingleMath]] 一一對應：單精度加 `f` 後綴，雙精度不加。分類與用法相同，不再重複，這裡列出完整清單與差異。

## 1. 完整函式清單（89 個）

`acos` `acosh` `asin` `asinh` `atan` `atan2` `atanh` `cbrt` `ceil` `copysign` `cos` `cosh` `cospi` `cyl_bessel_i0` `cyl_bessel_i1` `erf` `erfc` `erfcinv` `erfcx` `erfinv` `exp` `exp10` `exp2` `expm1` `fabs` `fdim` `floor` `fma` `fmax` `fmin` `fmod` `frexp` `hypot` `ilogb` `isfinite` `isinf` `isnan` `j0` `j1` `jn` `ldexp` `lgamma` `llrint` `llround` `log` `log10` `log1p` `log2` `logb` `lrint` `lround` `max` `min` `modf` `nan` `nearbyint` `nextafter` `norm` `norm3d` `norm4d` `normcdf` `normcdfinv` `pow` `rcbrt` `remainder` `remquo` `rhypot` `rint` `rnorm` `rnorm3d` `rnorm4d` `round` `rsqrt` `scalbln` `scalbn` `signbit` `sin` `sincos` `sincospi` `sinh` `sinpi` `sqrt` `tan` `tanh` `tgamma` `trunc` `y0` `y1` `yn`

## 2. 與單精度的名稱差異

| 單精度 | 雙精度 |
|--------|--------|
| `sinf` `cosf` `expf`… | `sin` `cos` `exp`… |
| `normf` `rnormf` | `norm` `rnorm` |
| `norm3df` `norm4df` | `norm3d` `norm4d` |
| `fabsf` `fmaf` `rsqrtf` | `fabs` `fma` `rsqrt` |
| `cyl_bessel_i0f` | `cyl_bessel_i0`（同樣僅 device） |
| `max`/`min`（overload） | 另有多組 overload |

## 3. 使用提醒

- 雙精度吞吐量依 GPU 架構差異很大（消費級 GPU 通常遠低於單精度），不必要時避免 `double`
- 小心隱式提升：`1.0 * x`（x 為 float）會把運算升為 double；`sin(x)` 在 x 為 float 時走 float overload
- 雙精度沒有快速近似 intrinsic，只有基本運算的 intrinsic（見 [[CUDA-MathAPI-Ch07-DoubleIntrinsics]]）
- 精度（ULP）請查 Programming Guide 附錄，本文件未提供

---
上一章：[[CUDA-MathAPI-Ch05-SingleIntrinsics]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch07-DoubleIntrinsics]]
