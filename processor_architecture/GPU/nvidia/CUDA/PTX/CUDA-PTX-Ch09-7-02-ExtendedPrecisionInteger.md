---
title: PTX ISA Ch09.7.2 - 擴充精度整數算術
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: 以進位／借位串接的多字組整數運算（add.cc、addc、sub.cc、subc、mad.cc、madc），用於大於 64 位元的整數。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - integer
  - carry
---

# 9.7.2 Extended-Precision Integer Arithmetic Instructions

> 官方章節：9.7.2. Extended-Precision Integer Arithmetic Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

以進位／借位串接的多字組整數運算（add.cc、addc、sub.cc、subc、mad.cc、madc），用於大於 64 位元的整數。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.2.1 add.cc\|add.cc]] | Add two values with carry-out. |
| [[#9.7.2.2 addc\|addc]] | Add two values with carry-in and optional carry-out. |
| [[#9.7.2.3 sub.cc\|sub.cc]] | Subtract one value from another, with borrow-out. |
| [[#9.7.2.4 subc\|subc]] | Subtract one value from another, with borrow-in and optional borrow-out. |
| [[#9.7.2.5 mad.cc\|mad.cc]] | Multiply two values, extract high or low half of result, and add a third value with carry-out. |
| [[#9.7.2.6 madc\|madc]] | Multiply two values, extract high or low half of result, and add a third value with carry-in and optional carry-out. |

## 指令詳細

### 9.7.2.1 add.cc

- 官方摘要：Add two values with carry-out.
- 說明（官方節錄）：Performs integer addition and writes the carry-out value into the condition code register.
- 語法：

```ptx
add.cc.type  d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

- PTX ISA 版本：32-bit add.cc introduced in PTX ISA version 1.2. 64-bit add.cc introduced in PTX ISA version 4.3.
- 目標架構：32-bit add.cc is supported on all target architectures. 64-bit add.cc requires sm_20 or higher.
- 範例：

```ptx
@p  add.cc.u32   x1,y1,z1;   // extended-precision addition of
@p  addc.cc.u32  x2,y2,z2;   // two 128-bit values
@p  addc.cc.u32  x3,y3,z3;
@p  addc.u32     x4,y4,z4;
```

### 9.7.2.2 addc

- 官方摘要：Add two values with carry-in and optional carry-out.
- 說明（官方節錄）：Performs integer addition with carry-in and optionally writes the carry-out value into the condition code register.
- 語法：

```ptx
addc{.cc}.type  d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

- PTX ISA 版本：32-bit addc introduced in PTX ISA version 1.2. 64-bit addc introduced in PTX ISA version 4.3.
- 目標架構：32-bit addc is supported on all target architectures. 64-bit addc requires sm_20 or higher.
- 範例：

```ptx
@p  add.cc.u32   x1,y1,z1;   // extended-precision addition of
@p  addc.cc.u32  x2,y2,z2;   // two 128-bit values
@p  addc.cc.u32  x3,y3,z3;
@p  addc.u32     x4,y4,z4;
```

### 9.7.2.3 sub.cc

- 官方摘要：Subtract one value from another, with borrow-out.
- 說明（官方節錄）：Performs integer subtraction and writes the borrow-out value into the condition code register.
- 語法：

```ptx
sub.cc.type  d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

- PTX ISA 版本：32-bit sub.cc introduced in PTX ISA version 1.2. 64-bit sub.cc introduced in PTX ISA version 4.3.
- 目標架構：32-bit sub.cc is supported on all target architectures. 64-bit sub.cc requires sm_20 or higher.
- 範例：

```ptx
@p  sub.cc.u32   x1,y1,z1;   // extended-precision subtraction
@p  subc.cc.u32  x2,y2,z2;   // of two 128-bit values
@p  subc.cc.u32  x3,y3,z3;
@p  subc.u32     x4,y4,z4;
```

### 9.7.2.4 subc

- 官方摘要：Subtract one value from another, with borrow-in and optional borrow-out.
- 說明（官方節錄）：Performs integer subtraction with borrow-in and optionally writes the borrow-out value into the condition code register.
- 語法：

```ptx
subc{.cc}.type  d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

- PTX ISA 版本：32-bit subc introduced in PTX ISA version 1.2. 64-bit subc introduced in PTX ISA version 4.3.
- 目標架構：32-bit subc is supported on all target architectures. 64-bit subc requires sm_20 or higher.
- 範例：

```ptx
@p  sub.cc.u32   x1,y1,z1;   // extended-precision subtraction
@p  subc.cc.u32  x2,y2,z2;   // of two 128-bit values
@p  subc.cc.u32  x3,y3,z3;
@p  subc.u32     x4,y4,z4;
```

### 9.7.2.5 mad.cc

- 官方摘要：Multiply two values, extract high or low half of result, and add a third value with carry-out.
- 說明（官方節錄）：Multiplies two values, extracts either the high or low part of the result, and adds a third value. Writes the result to the destination register and the carry-out from the addition into the condition code register.
- 語法：

```ptx
mad{.hi,.lo}.cc.type  d, a, b, c;

.type = { .u32, .s32, .u64, .s64 };
```

- PTX ISA 版本：32-bit mad.cc introduced in PTX ISA version 3.0. 64-bit mad.cc introduced in PTX ISA version 4.3.
- 目標架構：Requires target sm_20 or higher.
- 範例：

```ptx
@p  mad.lo.cc.u32 d,a,b,c;
    mad.lo.cc.u32 r,p,q,r;
```

### 9.7.2.6 madc

- 官方摘要：Multiply two values, extract high or low half of result, and add a third value with carry-in and optional carry-out.
- 說明（官方節錄）：Multiplies two values, extracts either the high or low part of the result, and adds a third value along with carry-in. Writes the result to the destination register and optionally writes the carry-out from the addition into the condition code register.
- 語法：

```ptx
madc{.hi,.lo}{.cc}.type  d, a, b, c;

.type = { .u32, .s32, .u64, .s64 };
```

- PTX ISA 版本：32-bit madc introduced in PTX ISA version 3.0. 64-bit madc introduced in PTX ISA version 4.3.
- 目標架構：Requires target sm_20 or higher.
- 範例：

```ptx
// extended-precision multiply:  [r3,r2,r1,r0] = [r5,r4] * [r7,r6]
mul.lo.u32     r0,r4,r6;      // r0=(r4*r6).[31:0], no carry-out
mul.hi.u32     r1,r4,r6;      // r1=(r4*r6).[63:32], no carry-out
mad.lo.cc.u32  r1,r5,r6,r1;   // r1+=(r5*r6).[31:0], may carry-out
madc.hi.u32    r2,r5,r6,0;    // r2 =(r5*r6).[63:32]+carry-in,
                              // no carry-out
mad.lo.cc.u32   r1,r4,r7,r1;  // r1+=(r4*r7).[31:0], may carry-out
madc.hi.cc.u32  r2,r4,r7,r2;  // r2+=(r4*r7).[63:32]+carry-in,
                              // may carry-out
addc.u32        r3,0,0;       // r3 = carry-in, no carry-out
mad.lo.cc.u32   r2,r5,r7,r2;  // r2+=(r5*r7).[31:0], may carry-out
madc.hi.u32     r3,r5,r7,r3;  // r3+=(r5*r7).[63:32]+carry-in
```

