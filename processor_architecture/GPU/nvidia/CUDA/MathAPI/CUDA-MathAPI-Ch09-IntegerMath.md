---
title: CUDA Math API Ch9 - Integer Mathematical Functions
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INT.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: 整數數學函式：abs/min/max 與無號、long long 變體
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - integer-math
  - nvidia
---

# 第 9 章 Integer Mathematical Functions

## 1. 函式清單

`abs` `labs` `llabs` `llmax` `llmin` `max` `min` `ullmax` `ullmin` `umax` `umin`

| 函式 | 說明 |
|------|------|
| `abs` `labs` `llabs` | int / long / long long 絕對值 |
| `min` `max` | 多種整數型別的 overload（共有多組簽名） |
| `umin` `umax` | unsigned int |
| `ullmin` `ullmax` | unsigned long long |
| `llmin` `llmax` | long long |

## 2. 提醒

- `min`/`max` 的 overload 很多，混用 int 與 unsigned 時要明確型別，避免被轉成非預期的簽名
- 浮點的 `fminf`/`fmaxf` 在 [[CUDA-MathAPI-Ch04-SingleMath]]

```cpp
__device__ int clampInt(int v, int lo, int hi) { return min(max(v, lo), hi); }
```

---
上一章：[[CUDA-MathAPI-Ch08-TypeCasting]]｜索引：[[MathAPI/_index|Math API 索引]]｜下一章：[[CUDA-MathAPI-Ch10-IntegerIntrinsics]]
