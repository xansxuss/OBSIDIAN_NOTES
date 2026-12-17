---
title: CUDA Math API Ch12 - Structs
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/structs.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: __half/__nv_bfloat16/__nv_fp8 系列 14 個結構的位元佈局、建構子與 raw 型別
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - structs
  - fp16
  - bf16
  - fp8
  - nvidia
---

# 第 12 章 Structs（共 14 個）

函式用法見 [[CUDA-MathAPI-Ch01-FP8]]、[[CUDA-MathAPI-Ch02-HalfPrecision]]、[[CUDA-MathAPI-Ch03-Bfloat16]]；本章只整理**型別本身**。

## 1. 結構總表

| 節 | 結構 | 內容 |
|----|------|------|
| 12.1 | `__half` | FP16 純量 |
| 12.2 | `__half2` | 2 個 FP16 |
| 12.3 | `__half2_raw` | `__half2` 的位元表示 |
| 12.4 | `__half_raw` | `__half` 的位元表示 |
| 12.5 | `__nv_bfloat16` | BF16 純量 |
| 12.6 | `__nv_bfloat162` | 2 個 BF16 |
| 12.7 | `__nv_bfloat162_raw` | 位元表示 |
| 12.8 | `__nv_bfloat16_raw` | 位元表示 |
| 12.9 | `__nv_fp8_e4m3` | FP8 E4M3 純量 |
| 12.10 | `__nv_fp8_e5m2` | FP8 E5M2 純量 |
| 12.11 | `__nv_fp8x2_e4m3` | 2 個 E4M3 |
| 12.12 | `__nv_fp8x2_e5m2` | 2 個 E5M2 |
| 12.13 | `__nv_fp8x4_e4m3` | 4 個 E4M3 |
| 12.14 | `__nv_fp8x4_e5m2` | 4 個 E5M2 |

## 2. `__half`（12.1）

- 16 位元：1 sign + 5 exponent + 10 significand，**有效精度 11 位元**
- 區間 [0.0, 1.0] 內共有 15361 個可表示的數；平均約 3.3 位十進位有效數字
- 目標是提供 IEEE 754 binary16 實作，但**裝置硬體不支援浮點例外**，所以有限制
- 內建指定、算術、比較運算子與型別轉換
- 預設建構子 `= default`，**結果未初始化**
- 可由 `float`、`double`、`__nv_bfloat16` 等建構，預設 round-to-nearest-even

```cpp
#include <cuda_fp16.h>
__half h = __half(1.5f);
float  f = float(h);
```

## 3. raw 型別（12.3、12.4、12.7、12.8）

| 結構 | 成員 |
|------|------|
| `__half_raw` | `unsigned short x` |
| `__half2_raw` | `unsigned short x`（低半部）、`unsigned short y`（高半部） |
| `__nv_bfloat16_raw` | `unsigned short x` |

官方說明：用於靜態初始化，是**位元表示而不是數值轉換**；這種表示法未來版本將被棄用；對非 nvcc 編譯器（含純 C）可見。

```cpp
__half_raw r; r.x = 0x3C00;       // half 的 1.0
__half one = __half(r);
```

## 4. FP8 結構（12.9–12.14）

| 項目 | E4M3 | E5M2 |
|------|------|------|
| 位元 | 1 sign + 4 exp + 3 mantissa（含 1 隱含位） | 1 sign + 5 exp + 2 mantissa |
| Infinity | **不支援** | 請看官方 12.10 頁面 |
| NaN | 只有 `0x7F`、`0xFF` | 請看官方 12.10 頁面 |

- 單一結構：實作轉換用建構子與運算子；建構子皆 `explicit`，超出範圍採 `__NV_SATFINITE`
- 向量結構（x2、x4）：官方描述為「儲存與運算」，頁面列出的成員為轉換建構子、轉換運算子與 `__x` 儲存欄位（`__nv_fp8x2_storage_t` / `__nv_fp8x4_storage_t`）
  - `x2`：可由 `__half2`、`__nv_bfloat162`、`float2`、`double2` 建構，轉成 `__half2`、`float2`
  - `x4`：可由一對 `__half2`、一對 `__nv_bfloat162`、`float4`、`double4` 建構，轉成 `float4`

```cpp
#include <cuda_fp8.h>
__global__ void quant(const float *in, __nv_fp8x4_e4m3 *out, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(in)[i];
        out[i] = __nv_fp8x4_e4m3(v);     // 4 個 float 量化成 4 個 E4M3（32 位元）
    }
}
```

---
上一章：[[CUDA-MathAPI-Ch11-SIMD]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch13-Notices]]
