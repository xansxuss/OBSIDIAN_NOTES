---
title: CUDA Math API Ch1 - FP8 Intrinsics
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__FP8.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: cuda_fp8.h 的 E4M3/E5M2 格式、六個 FP8 結構子節與 10 個 __nv_cvt_* 轉換函式
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - FP8
  - fp8-conversion
  - quantization
  - nvidia
---

# 第 1 章 FP8 Intrinsics

標頭檔：`cuda_fp8.h`。章節結構：1.1–1.6 為六個 C++ 結構（見 [[CUDA-MathAPI-Ch12-Structs]]），1.7 為轉換與資料搬移函式。

## 1. 小節對照

| 節 | 內容 |
|----|------|
| 1.1 | `__nv_fp8_e4m3`：E4M3 純量 |
| 1.2 | `__nv_fp8_e5m2`：E5M2 純量 |
| 1.3 | `__nv_fp8x4_e4m3`：4 個 E4M3 |
| 1.4 | `__nv_fp8x4_e5m2`：4 個 E5M2 |
| 1.5 | `__nv_fp8x2_e4m3`：2 個 E4M3 |
| 1.6 | `__nv_fp8x2_e5m2`：2 個 E5M2 |
| 1.7 | FP8 Conversion and Data Movement |

## 2. 兩種格式

| 格式 | 位元 | 特性 |
|------|------|------|
| E4M3 | 1 sign + 4 exp + 3 mantissa | 精度較高；**不支援 Infinity**，NaN 僅 `0x7F`/`0xFF` |
| E5M2 | 1 sign + 5 exp + 2 mantissa | 範圍較大（E5M2 的 Inf/NaN 細節請看官方 1.2 頁面） |

## 3. 1.7 全部函式（共 10 個）

`__nv_cvt_bfloat16raw2_to_fp8x2` `__nv_cvt_bfloat16raw_to_fp8` `__nv_cvt_double2_to_fp8x2` `__nv_cvt_double_to_fp8` `__nv_cvt_float2_to_fp8x2` `__nv_cvt_float_to_fp8` `__nv_cvt_fp8_to_halfraw` `__nv_cvt_fp8x2_to_halfraw2` `__nv_cvt_halfraw2_to_fp8x2` `__nv_cvt_halfraw_to_fp8`

命名規則 `__nv_cvt_<來源>_to_<目標>`：

| 方向 | 函式 |
|------|------|
| float → FP8 | `__nv_cvt_float_to_fp8`、`__nv_cvt_float2_to_fp8x2` |
| double → FP8 | `__nv_cvt_double_to_fp8`、`__nv_cvt_double2_to_fp8x2` |
| half(raw) → FP8 | `__nv_cvt_halfraw_to_fp8`、`__nv_cvt_halfraw2_to_fp8x2` |
| bfloat16(raw) → FP8 | `__nv_cvt_bfloat16raw_to_fp8`、`__nv_cvt_bfloat16raw2_to_fp8x2` |
| FP8 → half(raw) | `__nv_cvt_fp8_to_halfraw`、`__nv_cvt_fp8x2_to_halfraw2` |

「x2」版一次轉兩個值。

## 4. 用法

```cpp
#include <cuda_fp8.h>

// 低階 C 介面：指定飽和模式與格式（__NV_SATFINITE：超出範圍夾到最大有限值）
__nv_fp8_storage_t q = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);

// 高階 C++ 結構：建構子為 explicit，超出範圍時同樣依 __NV_SATFINITE
__nv_fp8_e4m3 a(1.5f);
float back = float(a);
```

## 5. 巨集

`__CUDA_NO_FP8_CONVERSIONS__`：定義後停用 FP8 的隱式轉換定義。

## 6. 注意

- 轉換函式的輸出是**儲存型別**（`__nv_fp8_storage_t`），不是可直接做算術的數值型別
- 本章沒有 `__hadd` 類算術函式；運算請轉成 half/float，或交給 Tensor Core
- 量化流程與 Hopper FP8 Tensor Core 請參考 CUDA C++ Programming Guide

---
上一章：—｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch02-HalfPrecision]]
