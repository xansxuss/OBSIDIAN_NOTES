---
title: CUDA Math API Ch3 - Bfloat16 Precision Intrinsics
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__BFLOAT16.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuda_bf16.h 的 8 個子節共 214 個函式，命名與 half 一一對稱
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - BF16
  - bfloat16
  - mixed-precision
  - nvidia
---

# 第 3 章 Bfloat16 Precision Intrinsics

標頭檔：`cuda_bf16.h`。型別：`__nv_bfloat16`、`__nv_bfloat162`（見 [[CUDA-MathAPI-Ch12-Structs]]）。BF16 為 1+8+7 位元，**指數範圍同 float**、精度較低。

與 [[CUDA-MathAPI-Ch02-HalfPrecision]] 的對應：函式名把 `half` 換成 `bfloat16`，子節編號一一對應（2.x ↔ 3.x）。數學函式與算術函式名稱相同（`hsin`、`__hadd`、`__hfma2`…），差別在參數型別。

## 1. 完整函式清單（依官方小節）

### 3.1 Bfloat16 Arithmetic Constants（1）

`__ushort_as_bfloat16`

### 3.2 Bfloat16 Arithmetic Functions（16）

`__habs` `__hadd` `__hadd_rn` `__hadd_sat` `__hdiv` `__hfma` `__hfma_relu` `__hfma_sat` `__hmul` `__hmul_rn` `__hmul_sat` `__hneg` `__hsub` `__hsub_rn` `__hsub_sat` `atomicAdd`

### 3.3 Bfloat16 Comparison Functions（18）

`__heq` `__hequ` `__hge` `__hgeu` `__hgt` `__hgtu` `__hisinf` `__hisnan` `__hle` `__hleu` `__hlt` `__hltu` `__hmax` `__hmax_nan` `__hmin` `__hmin_nan` `__hne` `__hneu`

### 3.4 Bfloat16 Math Functions（15）

`hceil` `hcos` `hexp` `hexp10` `hexp2` `hfloor` `hlog` `hlog10` `hlog2` `hrcp` `hrint` `hrsqrt` `hsin` `hsqrt` `htrunc`

### 3.5 Bfloat16 Precision Conversion and Data Movement（91）

`__double2bfloat16` `__float22bfloat162_rn` `__float2bfloat16` `__float2bfloat162_rn` `__float2bfloat16_rd` `__float2bfloat16_rn` `__float2bfloat16_ru` `__float2bfloat16_rz` `__floats2bfloat162_rn` `__bfloat1622float2` `__bfloat162char_rz` `__bfloat162float` `__bfloat162bfloat162` `__bfloat162int_rd` `__bfloat162int_rn` `__bfloat162int_ru` `__bfloat162int_rz` `__bfloat162ll_rd` `__bfloat162ll_rn` `__bfloat162ll_ru` `__bfloat162ll_rz` `__bfloat162short_rd` `__bfloat162short_rn` `__bfloat162short_ru` `__bfloat162short_rz` `__bfloat162uchar_rz` `__bfloat162uint_rd` `__bfloat162uint_rn` `__bfloat162uint_ru` `__bfloat162uint_rz` `__bfloat162ull_rd` `__bfloat162ull_rn` `__bfloat162ull_ru` `__bfloat162ull_rz` `__bfloat162ushort_rd` `__bfloat162ushort_rn` `__bfloat162ushort_ru` `__bfloat162ushort_rz` `__bfloat16_as_short` `__bfloat16_as_ushort` `__halves2bfloat162` `__high2float` `__high2bfloat16` `__high2bfloat162` `__highs2bfloat162` `__int2bfloat16_rd` `__int2bfloat16_rn` `__int2bfloat16_ru` `__int2bfloat16_rz` `__ldca` `__ldcg` `__ldcs` `__ldcv` `__ldg` `__ldlu` `__ll2bfloat16_rd` `__ll2bfloat16_rn` `__ll2bfloat16_ru` `__ll2bfloat16_rz` `__low2float` `__low2bfloat16` `__low2bfloat162` `__lowhigh2highlow` `__lows2bfloat162` `__shfl_down_sync` `__shfl_sync` `__shfl_up_sync` `__shfl_xor_sync` `__short2bfloat16_rd` `__short2bfloat16_rn` `__short2bfloat16_ru` `__short2bfloat16_rz` `__short_as_bfloat16` `__stcg` `__stcs` `__stwb` `__stwt` `__uint2bfloat16_rd` `__uint2bfloat16_rn` `__uint2bfloat16_ru` `__uint2bfloat16_rz` `__ull2bfloat16_rd` `__ull2bfloat16_rn` `__ull2bfloat16_ru` `__ull2bfloat16_rz` `__ushort2bfloat16_rd` `__ushort2bfloat16_rn` `__ushort2bfloat16_ru` `__ushort2bfloat16_rz` `__ushort_as_bfloat16` `make_bfloat162`

### 3.6 Bfloat162 Arithmetic Functions（17）

`__h2div` `__habs2` `__hadd2` `__hadd2_rn` `__hadd2_sat` `__hcmadd` `__hfma2` `__hfma2_relu` `__hfma2_sat` `__hmul2` `__hmul2_rn` `__hmul2_sat` `__hneg2` `__hsub2` `__hsub2_rn` `__hsub2_sat` `atomicAdd`

### 3.7 Bfloat162 Comparison Functions（41）

`__hbeq2` `__hbequ2` `__hbge2` `__hbgeu2` `__hbgt2` `__hbgtu2` `__hble2` `__hbleu2` `__hblt2` `__hbltu2` `__hbne2` `__hbneu2` `__heq2` `__heq2_mask` `__hequ2` `__hequ2_mask` `__hge2` `__hge2_mask` `__hgeu2` `__hgeu2_mask` `__hgt2` `__hgt2_mask` `__hgtu2` `__hgtu2_mask` `__hisnan2` `__hle2` `__hle2_mask` `__hleu2` `__hleu2_mask` `__hlt2` `__hlt2_mask` `__hltu2` `__hltu2_mask` `__hmax2` `__hmax2_nan` `__hmin2` `__hmin2_nan` `__hne2` `__hne2_mask` `__hneu2` `__hneu2_mask`

### 3.8 Bfloat162 Math Functions（15）

`h2ceil` `h2cos` `h2exp` `h2exp10` `h2exp2` `h2floor` `h2log` `h2log10` `h2log2` `h2rcp` `h2rint` `h2rsqrt` `h2sin` `h2sqrt` `h2trunc`


> 清單由 half 的官方清單依命名規則對應，並與官方 3.x 各子頁的函式名稱核對過。

## 2. 與 half 的差異

| 項目 | half | bfloat16 |
|------|------|----------|
| 指數 / 尾數 | 5 / 10 | 8 / 7 |
| 動態範圍 | 約 ±65504 | 同 float |
| 精度 | 較高 | 較低 |
| 常見用途 | 推論 | 訓練、梯度 |
| 轉換函式 | `__float2half` | `__float2bfloat16` |

## 3. 範例

```cpp
#include <cuda_bf16.h>

__global__ void scaleBf16(const __nv_bfloat16 *in, __nv_bfloat16 *out, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(in[i]) * s);   // 用 float 計算再存回
}
```

## 4. 注意

- 原生 bf16 算術的硬體支援門檻請查各函式頁面
- `__float2bfloat16_rn/rz/ru/rd` 可指定捨入；預設 `__float2bfloat16` 為 round-to-nearest-even

---
上一章：[[CUDA-MathAPI-Ch02-HalfPrecision]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch04-SingleMath]]
