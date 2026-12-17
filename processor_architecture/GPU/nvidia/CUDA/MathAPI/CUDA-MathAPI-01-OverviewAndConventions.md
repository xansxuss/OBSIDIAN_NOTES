---
title: CUDA Math API - 總覽與命名慣例
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-math-api/index.html
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-08
description: CUDA Math API 的組成、標頭檔、host/device 行為、命名後綴、四種捨入模式與 -use_fast_math 的對應關係
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - math-api
  - floating-point
  - intrinsics
  - nvidia
---

# CUDA Math API 總覽

> 相關：[[CUDA-BestPractices-06-GettingRightAnswer]]（IEEE 754、FMA）、[[CUDA-BestPractices-11-InstructionOptimization]]（intrinsic 取捨）、[[CUDA-BestPractices-19-NvccCompilerSwitches]]（`-use_fast_math`）

## 1. 文件組成（官方共 13 章:11 個函式群組 + Structs + Notices）

| 章 | 群組 | 標頭檔 | 對應筆記 |
|----|------|--------|----------|
| 1 | FP8 Intrinsics | `cuda_fp8.h` | [[CUDA-MathAPI-Ch01-FP8]] |
| 2 | Half Precision Intrinsics | `cuda_fp16.h` | [[CUDA-MathAPI-Ch02-HalfPrecision]] |
| 3 | Bfloat16 Intrinsics | `cuda_bf16.h` | [[CUDA-MathAPI-Ch03-Bfloat16]] |
| 4 | Single Precision Mathematical Functions | `math_functions.h`（自動引入） | [[CUDA-MathAPI-Ch04-SingleMath]] |
| 5 | Single Precision Intrinsics | 同上 | [[CUDA-MathAPI-Ch05-SingleIntrinsics]] |
| 6 | Double Precision Mathematical Functions | 同上 | [[CUDA-MathAPI-Ch06-DoubleMath]] |
| 7 | Double Precision Intrinsics | 同上 | [[CUDA-MathAPI-Ch07-DoubleIntrinsics]] |
| 8 | Type Casting Intrinsics | 同上 | [[CUDA-MathAPI-Ch08-TypeCasting]] |
| 9 | Integer Mathematical Functions | 同上 | [[CUDA-MathAPI-Ch09-IntegerMath]] |
| 10 | Integer Intrinsics | 同上 | [[CUDA-MathAPI-Ch10-IntegerIntrinsics]] |
| 11 | SIMD Intrinsics | 同上 | [[CUDA-MathAPI-Ch11-SIMD]] |

nvcc 編譯 `.cu` 時會自動引入 `math_functions.h`；`cuda_fp16.h`、`cuda_bf16.h`、`cuda_fp8.h` 需要自己 `#include`。

另有第 12 章 Structs（`__half` 等 14 個結構,見 [[CUDA-MathAPI-Ch12-Structs]]）與第 13 章 Notices（法律聲明，見 [[CUDA-MathAPI-Ch13-Notices]]）。

## 2. Host 與 Device 的行為

- 數學函式**永遠可在 device code 使用**
- Host 端：一般函式會對應到 host 編譯器與 libm 提供的標準數學函式；host 編譯器沒有的（如 `erfinv()`）由 `crt/math_functions.hpp` 實作
- 少用函式如 `rhypot()`、`cyl_bessel_i0()` **只有 device 端**
- Device 端數學函式對格式正確的 CUDA 程式是 **no-throw**（不丟例外）
- 函式名稱對不同型別會 overload，例如 `log()`：

```cpp
double log(double x);   // double 版
float  log(float x);    // C++ overload，float 版
float  logf(float x);   // C 風格，float 版
```

- 部分 `std::` 命名空間的函式在 device code 碰巧可呼叫，但**官方明說不支援、未驗證、不可攜**，不要依賴

## 3. 命名規則

| 規則 | 範例 | 說明 |
|------|------|------|
| `f` 後綴 | `sinf`、`expf` | 單精度（float）版本；無後綴為 double |
| `__` 前綴 | `__sinf`、`__fadd_rn` | **intrinsic**：直接對應硬體指令，速度快但精度較低或有限制 |
| `_rn/_rz/_ru/_rd` 後綴 | `__fadd_rz` | 指定捨入模式（見下） |
| `h` 開頭 | `hsin`、`hexp` | half / bf16 數學函式 |
| `h2` 開頭 | `h2sin` | 同時處理兩個 half 的向量版本 |
| 數字 2 / 4 | `__vadd2`、`__vadd4` | SIMD：32-bit 內打包 2 個 16-bit 或 4 個 8-bit |

### 四種 IEEE 754 捨入模式

| 後綴 | 模式 | 方向 |
|------|------|------|
| `rn` | round to nearest even | 最近偶數（預設） |
| `rz` | round toward zero | 往零截斷 |
| `ru` | round up | 往 +∞ |
| `rd` | round down | 往 −∞ |

## 4. 精度資訊不在這份文件

Math API 各函式頁面只寫「See the CUDA C++ Programming Guide, Mathematical Functions appendix for accuracy information」。**最大 ULP 誤差表在 CUDA C++ Programming Guide 的 Mathematical Functions 附錄**，本系列不另外抄錄數字，避免與官方不一致。

## 5. 標準函式 vs intrinsic 的取捨

| 項目 | 標準（`sinf`） | Intrinsic（`__sinf`） |
|------|----------------|----------------------|
| 精度 | 有明確 ULP 上限 | 較低，輸入範圍大時誤差更大 |
| 速度 | 較慢（多條指令） | 快（接近單一 SFU 指令） |
| 特殊值處理 | 完整遵循 C99 | 可能與 IEEE 不同 |
| 使用時機 | 預設選擇 | 已驗證可接受誤差的熱點程式 |

### `-use_fast_math` 會做什麼

此選項隱含 `-ftz=true -prec-div=false -prec-sqrt=false -fmad=true`，並把下列呼叫改成 intrinsic：

| 原呼叫 | 替換為 |
|--------|--------|
| `sinf` / `cosf` / `tanf` | `__sinf` / `__cosf` / `__tanf` |
| `expf` / `exp10f` | `__expf` / `__exp10f` |
| `logf` / `log2f` / `log10f` | `__logf` / `__log2f` / `__log10f` |
| `powf` | `__powf` |
| `x / y` | `__fdividef(x, y)` |

**建議**：不要全域開 `-use_fast_math`，改在確認過的函式內手動使用 intrinsic，才能控制誤差範圍。
