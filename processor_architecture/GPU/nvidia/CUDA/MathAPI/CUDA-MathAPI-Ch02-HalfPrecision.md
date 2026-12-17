---
title: CUDA Math API Ch2 - Half Precision Intrinsics
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__HALF.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuda_fp16.h 的 8 個子節共 214 個函式：算術、比較、數學、轉換搬移與 half2 向量版
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - FP16
  - half
  - half2
  - mixed-precision
  - nvidia
---

# 第 2 章 Half Precision Intrinsics

標頭檔：`cuda_fp16.h`。型別細節見 [[CUDA-MathAPI-Ch12-Structs]]（`__half`、`__half2`）。所有函式皆可用於 device code，部分也可用於 host（以各函式頁面為準）。

文件提醒：編譯器的激進浮點最佳化可能改變此標頭函式的數值行為。

## 1. 完整函式清單（依官方小節）

### 2.1 Half Arithmetic Constants（1）

`__ushort_as_half`

### 2.2 Half Arithmetic Functions（16）

`__habs` `__hadd` `__hadd_rn` `__hadd_sat` `__hdiv` `__hfma` `__hfma_relu` `__hfma_sat` `__hmul` `__hmul_rn` `__hmul_sat` `__hneg` `__hsub` `__hsub_rn` `__hsub_sat` `atomicAdd`

### 2.3 Half Comparison Functions（18）

`__heq` `__hequ` `__hge` `__hgeu` `__hgt` `__hgtu` `__hisinf` `__hisnan` `__hle` `__hleu` `__hlt` `__hltu` `__hmax` `__hmax_nan` `__hmin` `__hmin_nan` `__hne` `__hneu`

### 2.4 Half Math Functions（15）

`hceil` `hcos` `hexp` `hexp10` `hexp2` `hfloor` `hlog` `hlog10` `hlog2` `hrcp` `hrint` `hrsqrt` `hsin` `hsqrt` `htrunc`

### 2.5 Half Precision Conversion and Data Movement（91）

`__double2half` `__float22half2_rn` `__float2half` `__float2half2_rn` `__float2half_rd` `__float2half_rn` `__float2half_ru` `__float2half_rz` `__floats2half2_rn` `__half22float2` `__half2char_rz` `__half2float` `__half2half2` `__half2int_rd` `__half2int_rn` `__half2int_ru` `__half2int_rz` `__half2ll_rd` `__half2ll_rn` `__half2ll_ru` `__half2ll_rz` `__half2short_rd` `__half2short_rn` `__half2short_ru` `__half2short_rz` `__half2uchar_rz` `__half2uint_rd` `__half2uint_rn` `__half2uint_ru` `__half2uint_rz` `__half2ull_rd` `__half2ull_rn` `__half2ull_ru` `__half2ull_rz` `__half2ushort_rd` `__half2ushort_rn` `__half2ushort_ru` `__half2ushort_rz` `__half_as_short` `__half_as_ushort` `__halves2half2` `__high2float` `__high2half` `__high2half2` `__highs2half2` `__int2half_rd` `__int2half_rn` `__int2half_ru` `__int2half_rz` `__ldca` `__ldcg` `__ldcs` `__ldcv` `__ldg` `__ldlu` `__ll2half_rd` `__ll2half_rn` `__ll2half_ru` `__ll2half_rz` `__low2float` `__low2half` `__low2half2` `__lowhigh2highlow` `__lows2half2` `__shfl_down_sync` `__shfl_sync` `__shfl_up_sync` `__shfl_xor_sync` `__short2half_rd` `__short2half_rn` `__short2half_ru` `__short2half_rz` `__short_as_half` `__stcg` `__stcs` `__stwb` `__stwt` `__uint2half_rd` `__uint2half_rn` `__uint2half_ru` `__uint2half_rz` `__ull2half_rd` `__ull2half_rn` `__ull2half_ru` `__ull2half_rz` `__ushort2half_rd` `__ushort2half_rn` `__ushort2half_ru` `__ushort2half_rz` `__ushort_as_half` `make_half2`

### 2.6 Half2 Arithmetic Functions（17）

`__h2div` `__habs2` `__hadd2` `__hadd2_rn` `__hadd2_sat` `__hcmadd` `__hfma2` `__hfma2_relu` `__hfma2_sat` `__hmul2` `__hmul2_rn` `__hmul2_sat` `__hneg2` `__hsub2` `__hsub2_rn` `__hsub2_sat` `atomicAdd`

### 2.7 Half2 Comparison Functions（41）

`__hbeq2` `__hbequ2` `__hbge2` `__hbgeu2` `__hbgt2` `__hbgtu2` `__hble2` `__hbleu2` `__hblt2` `__hbltu2` `__hbne2` `__hbneu2` `__heq2` `__heq2_mask` `__hequ2` `__hequ2_mask` `__hge2` `__hge2_mask` `__hgeu2` `__hgeu2_mask` `__hgt2` `__hgt2_mask` `__hgtu2` `__hgtu2_mask` `__hisnan2` `__hle2` `__hle2_mask` `__hleu2` `__hleu2_mask` `__hlt2` `__hlt2_mask` `__hltu2` `__hltu2_mask` `__hmax2` `__hmax2_nan` `__hmin2` `__hmin2_nan` `__hne2` `__hne2_mask` `__hneu2` `__hneu2_mask`

### 2.8 Half2 Math Functions（15）

`h2ceil` `h2cos` `h2exp` `h2exp10` `h2exp2` `h2floor` `h2log` `h2log10` `h2log2` `h2rcp` `h2rint` `h2rsqrt` `h2sin` `h2sqrt` `h2trunc`


## 2. 命名規則

| 規則 | 範例 | 意義 |
|------|------|------|
| `h` + 運算 | `hsin` `hexp` | half 數學函式 |
| `h2` + 運算 | `h2sin` | 對 half2 的兩個分量各算一次 |
| `__h` + 運算 | `__hadd` `__hfma` | half 算術/比較 |
| `2` 結尾 | `__hadd2` | half2 版本 |
| `_sat` | `__hadd_sat` | 結果夾到 [0, 1] |
| `_rn` | `__hadd_rn` | 保證不被融合成 FMA 的加/減/乘 |
| `_relu` | `__hfma_relu` | 負值變 0 |
| `_nan` | `__hmax_nan` | min/max 遇 NaN 時傳播 NaN |
| `_mask` | `__heq2_mask` | 比較結果以每通道全 1/全 0 遮罩回傳 |
| `b` 前綴 | `__hbeq2` | 兩個通道**都**成立才回傳 true（bool） |
| `u` 後綴 | `__hequ` | unordered 比較：遇 NaN 回傳 true |
| `_rd/_rn/_ru/_rz` | `__float2half_rz` | 轉換時的捨入模式 |

## 3. 範例

```cpp
#include <cuda_fp16.h>

// y = a*x + y，以 half2 成對處理（一條 __hfma2 完成兩組乘加）
__global__ void axpyHalf2(int n2, __half2 a, const __half2 *x, __half2 *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) y[i] = __hfma2(a, x[i], y[i]);
}
__half2 a = __float2half2_rn(2.0f);   // 把 float 複製到兩個分量
```

```cpp
// 累加用 float 避免 half 溢位/掉精度
__device__ float dotHalf(const __half *a, const __half *b, int n) {
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += __half2float(a[i]) * __half2float(b[i]);
    return s;
}
```

## 4. 2.5 裡的非轉換函式

2.5 同時收錄資料搬移與 warp 層級函式：`__ldg` `__ldca` `__ldcg` `__ldcs` `__ldcv` `__ldlu`（指定快取行為的載入）、`__stcg` `__stcs` `__stwb` `__stwt`（指定快取行為的儲存）、`__shfl_sync` `__shfl_up_sync` `__shfl_down_sync` `__shfl_xor_sync`（half 版 warp shuffle）。

## 5. 注意

- 原生 half 算術需要較新的 GPU，具體 compute capability 請查各函式頁面的說明
- `atomicAdd` 在 2.2 與 2.6 各有 half 與 half2 的 overload
- `__half_as_ushort` / `__ushort_as_half` 用於位元層級重解釋（取代已不建議的 `__half_raw`）

---
上一章：[[CUDA-MathAPI-Ch01-FP8]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch03-Bfloat16]]
