---
title: CUDA Math API Ch8 - Type Casting Intrinsics
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__CAST.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 型別轉換 intrinsic 71 個：指定捨入的 float/double/整數互轉與位元重解釋
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - type-casting
  - bit-reinterpret
  - rounding-mode
  - nvidia
---

# 第 8 章 Type Casting Intrinsics

## 1. 完整函式清單（71 個）

`__double2float_rd` `__double2float_rn` `__double2float_ru` `__double2float_rz` `__double2hiint` `__double2int_rd` `__double2int_rn` `__double2int_ru` `__double2int_rz` `__double2ll_rd` `__double2ll_rn` `__double2ll_ru` `__double2ll_rz` `__double2loint` `__double2uint_rd` `__double2uint_rn` `__double2uint_ru` `__double2uint_rz` `__double2ull_rd` `__double2ull_rn` `__double2ull_ru` `__double2ull_rz` `__double_as_longlong` `__float2int_rd` `__float2int_rn` `__float2int_ru` `__float2int_rz` `__float2ll_rd` `__float2ll_rn` `__float2ll_ru` `__float2ll_rz` `__float2uint_rd` `__float2uint_rn` `__float2uint_ru` `__float2uint_rz` `__float2ull_rd` `__float2ull_rn` `__float2ull_ru` `__float2ull_rz` `__float_as_int` `__float_as_uint` `__hiloint2double` `__int2double_rn` `__int2float_rd` `__int2float_rn` `__int2float_ru` `__int2float_rz` `__int_as_float` `__ll2double_rd` `__ll2double_rn` `__ll2double_ru` `__ll2double_rz` `__ll2float_rd` `__ll2float_rn` `__ll2float_ru` `__ll2float_rz` `__longlong_as_double` `__uint2double_rn` `__uint2float_rd` `__uint2float_rn` `__uint2float_ru` `__uint2float_rz` `__uint_as_float` `__ull2double_rd` `__ull2double_rn` `__ull2double_ru` `__ull2double_rz` `__ull2float_rd` `__ull2float_rn` `__ull2float_ru` `__ull2float_rz`

## 2. 命名格式

`__<來源>2<目標>_<捨入>`；捨入 `rn`（最近偶數）、`rz`（往零）、`ru`（往 +∞）、`rd`（往 −∞）。

| 方向 | 函式 |
|------|------|
| float → int/uint | `__float2int_*` `__float2uint_*` |
| float → long long / ull | `__float2ll_*` `__float2ull_*` |
| double → int/uint | `__double2int_*` `__double2uint_*` |
| double → ll/ull | `__double2ll_*` `__double2ull_*` |
| double → float | `__double2float_*` |
| int/uint → float | `__int2float_*` `__uint2float_*` |
| ll/ull → float | `__ll2float_*` `__ull2float_*` |
| ll/ull → double | `__ll2double_*` `__ull2double_*` |
| int/uint → double | `__int2double_rn` `__uint2double_rn`（**只有 rn**，因為 double 可精確表示 32 位整數） |

## 3. 位元重解釋（不改變位元）

| 函式 | 作用 |
|------|------|
| `__float_as_int` `__int_as_float` | float ↔ int |
| `__float_as_uint` `__uint_as_float` | float ↔ uint |
| `__double_as_longlong` `__longlong_as_double` | double ↔ long long |
| `__double2hiint` `__double2loint` | 取 double 的高/低 32 位 |
| `__hiloint2double(hi, lo)` | 由高低 32 位組成 double |

```cpp
__device__ bool isNegative(float x) { return (__float_as_uint(x) >> 31) != 0; }  // -0.0f 也算負

// 依指定捨入模式轉整數：往下取整
__device__ int floorToInt(float x) { return __float2int_rd(x); }
```

## 4. 注意

- 浮點轉整數超出範圍時的行為請見各函式頁面，不要依賴未定義結果
- 與標準 C 轉型不同：這些函式讓你**明確指定**捨入方向

---
上一章：[[CUDA-MathAPI-Ch07-DoubleIntrinsics]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch09-IntegerMath]]
