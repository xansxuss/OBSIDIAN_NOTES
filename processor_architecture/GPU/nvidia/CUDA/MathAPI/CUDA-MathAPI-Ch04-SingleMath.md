---
title: CUDA Math API Ch4 - Single Precision Mathematical Functions
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 單精度(f 後綴)標準數學函式 90 個：三角、指數對數、冪根、特殊函式、取整、浮點操作
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - single-precision
  - libm
  - nvidia
---

# 第 4 章 Single Precision Mathematical Functions

通用約定（host/device 行為、overload、捨入）見 [[CUDA-MathAPI-01-OverviewAndConventions]]。雙精度對應章節：[[CUDA-MathAPI-Ch06-DoubleMath]]。

## 1. 完整函式清單（90 個）

`acosf` `acoshf` `asinf` `asinhf` `atan2f` `atanf` `atanhf` `cbrtf` `ceilf` `copysignf` `cosf` `coshf` `cospif` `cyl_bessel_i0f` `cyl_bessel_i1f` `erfcf` `erfcinvf` `erfcxf` `erff` `erfinvf` `exp10f` `exp2f` `expf` `expm1f` `fabsf` `fdimf` `fdividef` `floorf` `fmaf` `fmaxf` `fminf` `fmodf` `frexpf` `hypotf` `ilogbf` `isfinite` `isinf` `isnan` `j0f` `j1f` `jnf` `ldexpf` `lgammaf` `llrintf` `llroundf` `log10f` `log1pf` `log2f` `logbf` `logf` `lrintf` `lroundf` `max` `min` `modff` `nanf` `nearbyintf` `nextafterf` `norm3df` `norm4df` `normcdff` `normcdfinvf` `normf` `powf` `rcbrtf` `remainderf` `remquof` `rhypotf` `rintf` `rnorm3df` `rnorm4df` `rnormf` `roundf` `rsqrtf` `scalblnf` `scalbnf` `signbit` `sincosf` `sincospif` `sinf` `sinhf` `sinpif` `sqrtf` `tanf` `tanhf` `tgammaf` `truncf` `y0f` `y1f` `ynf`

## 2. 依用途分類

| 類別 | 函式 |
|------|------|
| 三角 | `sinf` `cosf` `tanf` `asinf` `acosf` `atanf` `atan2f` |
| 以 π 為單位 | `sinpif` `cospif`（輸入 x，計算 sin(πx)） |
| 同時求 sin/cos | `sincosf` `sincospif` |
| 雙曲 | `sinhf` `coshf` `tanhf` `asinhf` `acoshf` `atanhf` |
| 指數 | `expf` `exp2f` `exp10f` `expm1f` |
| 對數 | `logf` `log2f` `log10f` `log1pf` `logbf` `ilogbf` |
| 浮點拆解/縮放 | `frexpf` `ldexpf` `scalbnf` `scalblnf` `modff` |
| 冪與根 | `powf` `sqrtf` `rsqrtf` `cbrtf` `rcbrtf` |
| 距離/範數 | `hypotf` `rhypotf` `normf` `norm3df` `norm4df` `rnormf` `rnorm3df` `rnorm4df` |
| 誤差函式 | `erff` `erfcf` `erfcxf` `erfinvf` `erfcinvf` `normcdff` `normcdfinvf` |
| Gamma | `tgammaf` `lgammaf` |
| Bessel | `j0f` `j1f` `jnf` `y0f` `y1f` `ynf` `cyl_bessel_i0f` `cyl_bessel_i1f`（後兩者僅 device） |
| 取整 | `floorf` `ceilf` `truncf` `roundf` `rintf` `nearbyintf` `lrintf` `llrintf` `lroundf` `llroundf` |
| 餘數 | `fmodf` `remainderf` `remquof` |
| 符號/極值 | `fabsf` `copysignf` `signbit` `fmaxf` `fminf` `fdimf` `max` `min` |
| 融合乘加/除法 | `fmaf` `fdividef` |
| 其他 | `nextafterf` `nanf` `isfinite` `isinf` `isnan` |

## 3. 範例

```cpp
// 旋轉座標：同時需要 sin 與 cos 時用 sincosf，共用引數縮減
__device__ void rotate(float x, float y, float a, float *ox, float *oy) {
    float s, c;
    sincosf(a, &s, &c);
    *ox = x * c - y * s;
    *oy = x * s + y * c;
}

// 向量正規化：rnorm3df 直接給 1/|v|，省一次除法
__device__ float3 normalize3(float3 v) {
    float inv = rnorm3df(v.x, v.y, v.z);
    return make_float3(v.x * inv, v.y * inv, v.z * inv);
}
```

## 4. 精度與取捨

- 各函式頁面的精度說明都指向 CUDA C++ Programming Guide 的 Mathematical Functions 附錄（最大 ULP 表在那裡，本文件沒有）
- 小量精度：`expm1f` / `log1pf` / `sinpif` / `hypotf` 比手寫組合更準
- `roundf`（.5 遠離零）與 `rintf`（依目前捨入模式，預設 .5 取偶）不同
- 想要更快但接受較大誤差：見 [[CUDA-MathAPI-Ch05-SingleIntrinsics]]

---
上一章：[[CUDA-MathAPI-Ch03-Bfloat16]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch05-SingleIntrinsics]]
