---
title: CUDA Math API Ch11 - SIMD Intrinsics
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SIMD.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: SIMD intrinsic 118 個：32-bit 內打包 2×16-bit 或 4×8-bit 的向量運算，以及 DPX 動態規劃指令
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - simd
  - dpx
  - packed-arithmetic
  - nvidia
---

# 第 11 章 SIMD Intrinsics

把 32-bit 暫存器當作 **2 個 16-bit**（後綴 `2`）或 **4 個 8-bit**（後綴 `4`）的向量，一條指令處理多個通道。

## 1. 完整函式清單（118 個）

`__vabs2` `__vabs4` `__vabsdiffs2` `__vabsdiffs4` `__vabsdiffu2` `__vabsdiffu4` `__vabsss2` `__vabsss4` `__vadd2` `__vadd4` `__vaddss2` `__vaddss4` `__vaddus2` `__vaddus4` `__vavgs2` `__vavgs4` `__vavgu2` `__vavgu4` `__vcmpeq2` `__vcmpeq4` `__vcmpges2` `__vcmpges4` `__vcmpgeu2` `__vcmpgeu4` `__vcmpgts2` `__vcmpgts4` `__vcmpgtu2` `__vcmpgtu4` `__vcmples2` `__vcmples4` `__vcmpleu2` `__vcmpleu4` `__vcmplts2` `__vcmplts4` `__vcmpltu2` `__vcmpltu4` `__vcmpne2` `__vcmpne4` `__vhaddu2` `__vhaddu4` `__viaddmax_s16x2` `__viaddmax_s16x2_relu` `__viaddmax_s32` `__viaddmax_s32_relu` `__viaddmax_u16x2` `__viaddmax_u32` `__viaddmin_s16x2` `__viaddmin_s16x2_relu` `__viaddmin_s32` `__viaddmin_s32_relu` `__viaddmin_u16x2` `__viaddmin_u32` `__vibmax_s16x2` `__vibmax_s32` `__vibmax_u16x2` `__vibmax_u32` `__vibmin_s16x2` `__vibmin_s32` `__vibmin_u16x2` `__vibmin_u32` `__vimax3_s16x2` `__vimax3_s16x2_relu` `__vimax3_s32` `__vimax3_s32_relu` `__vimax3_u16x2` `__vimax3_u32` `__vimax_s16x2_relu` `__vimax_s32_relu` `__vimin3_s16x2` `__vimin3_s16x2_relu` `__vimin3_s32` `__vimin3_s32_relu` `__vimin3_u16x2` `__vimin3_u32` `__vimin_s16x2_relu` `__vimin_s32_relu` `__vmaxs2` `__vmaxs4` `__vmaxu2` `__vmaxu4` `__vmins2` `__vmins4` `__vminu2` `__vminu4` `__vneg2` `__vneg4` `__vnegss2` `__vnegss4` `__vsads2` `__vsads4` `__vsadu2` `__vsadu4` `__vseteq2` `__vseteq4` `__vsetges2` `__vsetges4` `__vsetgeu2` `__vsetgeu4` `__vsetgts2` `__vsetgts4` `__vsetgtu2` `__vsetgtu4` `__vsetles2` `__vsetles4` `__vsetleu2` `__vsetleu4` `__vsetlts2` `__vsetlts4` `__vsetltu2` `__vsetltu4` `__vsetne2` `__vsetne4` `__vsub2` `__vsub4` `__vsubss2` `__vsubss4` `__vsubus2` `__vsubus4`

## 2. 基本 SIMD（`__v*2` / `__v*4`）

| 類別 | 函式 | 說明 |
|------|------|------|
| 加減 | `__vadd2/4` `__vsub2/4` | 環繞 |
| 飽和加減 | `__vaddss2/4` `__vaddus2/4` `__vsubss2/4` `__vsubus2/4` | `ss`=有號飽和、`us`=無號飽和 |
| 取反/絕對值 | `__vneg2/4` `__vnegss2/4` `__vabs2/4` `__vabsss2/4` | |
| 絕對差 | `__vabsdiffs2/4` `__vabsdiffu2/4` | |
| 平均 | `__vavgs2/4` `__vavgu2/4` `__vhaddu2/4` | |
| 最大/最小 | `__vmaxs2/4` `__vmaxu2/4` `__vmins2/4` `__vminu2/4` | |
| 比較→遮罩 | `__vcmpeq2/4` `__vcmpne2/4` `__vcmples2/4` `__vcmpleu2/4` `__vcmplts2/4` `__vcmpltu2/4` `__vcmpges2/4` `__vcmpgeu2/4` `__vcmpgts2/4` `__vcmpgtu2/4` | 每通道全 1 或全 0 |
| 比較→0/1 | `__vseteq2/4` `__vsetne2/4` `__vsetles2/4`… 等同系列 | 每通道 0 或 1 |
| SAD | `__vsads2/4` `__vsadu2/4` | 絕對差累加 |

字尾 `s` = 有號、`u` = 無號。

```cpp
// 兩個 RGBA（每通道 8 bit）像素逐通道飽和相加：一條指令算 4 個通道
__device__ unsigned addPixels(unsigned p, unsigned q) { return __vaddus4(p, q); }
```

## 3. DPX 類（`__vi*`，動態規劃用）

| 函式族 | 組合運算 |
|--------|----------|
| `__vimax3_*` / `__vimin3_*` | 三者取最大 / 最小 |
| `__vimax_*_relu` / `__vimin_*_relu` | 取最大/最小後做 ReLU |
| `__viaddmax_*` / `__viaddmin_*` | 先加再取最大 / 最小 |
| `__vibmax_*` / `__vibmin_*` | 取最大/最小並同時回傳「哪一個較大/小」的旗標 |

變體：`s32`、`u32`、`s16x2`、`u16x2`，部分有 `_relu`。適合 Smith-Waterman、Floyd-Warshall 這類動態規劃內層迴圈；新架構有硬體加速，舊 GPU 以多條指令模擬（以各函式頁面為準）。

---
上一章：[[CUDA-MathAPI-Ch10-IntegerIntrinsics]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch12-Structs]]
