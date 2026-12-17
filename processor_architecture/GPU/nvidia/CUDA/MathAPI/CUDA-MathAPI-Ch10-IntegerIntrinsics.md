---
title: CUDA Math API Ch10 - Integer Intrinsics
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 整數 intrinsic 29 個：位元操作、funnelshift、24-bit/高位乘法、平均、SAD、dp2a/dp4a
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - integer-intrinsics
  - bit-manipulation
  - dp4a
  - nvidia
---

# 第 10 章 Integer Intrinsics

位元技巧在優化中的位置見 [[CUDA-BestPractices-11-InstructionOptimization]]。

## 1. 完整函式清單（29 個，overload 合併計算）

`__brev` `__brevll` `__byte_perm` `__clz` `__clzll` `__dp2a_hi` `__dp2a_lo` `__dp4a` `__ffs` `__ffsll` `__fns` `__funnelshift_l` `__funnelshift_lc` `__funnelshift_r` `__funnelshift_rc` `__hadd` `__mul24` `__mul64hi` `__mulhi` `__popc` `__popcll` `__rhadd` `__sad` `__uhadd` `__umul24` `__umul64hi` `__umulhi` `__urhadd` `__usad`

## 2. 位元操作

| 函式 | 功能 | 備註 |
|------|------|------|
| `__popc` `__popcll` | 計算 1 的個數 | |
| `__clz` `__clzll` | 前導零個數 | 輸入 0 回傳 32 / 64 |
| `__ffs` `__ffsll` | 最低位 1 的位置 | **從 1 起算**，輸入 0 回傳 0 |
| `__fns` | 找第 n 個被設定的位元 | |
| `__brev` `__brevll` | 位元反轉 | FFT bit-reverse |
| `__byte_perm(x,y,s)` | 從 8 個位元組依選擇器挑 4 個 | 位元組重排 |
| `__funnelshift_l/lc/r/rc` | 串接兩個 32-bit 再位移取 32 位 | `c` = 位移量夾住 |

```cpp
__device__ int ilog2(unsigned x) { return 31 - __clz(x); }           // x > 0

__device__ void forEachBit(unsigned mask) {
    while (mask) {
        int lane = __ffs(mask) - 1;      // __ffs 是 1-based
        // ... 處理 lane ...
        mask &= mask - 1;                // 清掉最低位的 1
    }
}

__device__ unsigned bswap32(unsigned x) { return __byte_perm(x, 0, 0x0123); }   // 位元組反序
```

## 3. 乘法、平均、SAD

| 函式 | 說明 |
|------|------|
| `__mul24` `__umul24` | 24-bit 乘法，回傳低 32 位 |
| `__mulhi` `__umulhi` | 32×32 取高 32 位 |
| `__mul64hi` `__umul64hi` | 64×64 取高 64 位 |
| `__hadd` `__uhadd` | 無溢位平均，向下取整 |
| `__rhadd` `__urhadd` | 無溢位平均，向上取整 |
| `__sad` `__usad` | 絕對差加總 \|x−y\|+z |

`__mulhi` 常用於「除以常數改乘魔術數」與 128-bit 乘法。`__mul24` 在新架構不一定比 `*` 快，請量測。

## 4. dp2a / dp4a：點積累加

```cpp
int acc = __dp4a(a_packed, b_packed, acc);   // 4 個 int8 對應相乘後相加，再加 int32 累加器
```

- `__dp4a`：4 個 8-bit 點積；`__dp2a_lo` / `__dp2a_hi`：2 個 16-bit 對 8-bit 的點積
- 有 signed / unsigned 混合 overload；用於 INT8 量化推論內積，硬體需 compute capability 6.1 以上

---
上一章：[[CUDA-MathAPI-Ch09-IntegerMath]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch11-SIMD]]
