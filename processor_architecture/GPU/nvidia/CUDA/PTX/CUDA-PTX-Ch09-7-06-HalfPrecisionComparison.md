---
title: PTX ISA Ch09.7.6 - 半精度比較
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: .f16／.f16x2／.bf16 的 set 與 setp。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - fp16
  - compare
---

# 9.7.6 Half Precision Comparison Instructions

> 官方章節：9.7.6. Half Precision Comparison Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`.f16`／`.f16x2`／`.bf16` 的 `set` 與 `setp`。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.6.1 set\|set]] | Compare two numeric values with a relational operator, and optionally combine this result with a predicate value by applying a Boolean opera |
| [[#9.7.6.2 setp\|setp]] | Compare two numeric values with a relational operator, and optionally combine this result with a predicate value by applying a Boolean opera |

## 指令詳細

### 9.7.6.1 set

- 官方摘要：Compare two numeric values with a relational operator, and optionally combine this result with a predicate value by applying a Boolean operator.
- 說明（官方節錄）：Compares two numeric values and optionally combines the result with another predicate value by applying a Boolean operator. Result of this computation is written in destination register in the following way: If result is True, 0xffffffff is written for destination types .u32/.s32. 0xffff is written for destination types .u16/.s16. 1.0 in target precision floating point format i…
- 語法：

```ptx
set.CmpOp{.ftz}.f16.stype            d, a, b;
set.CmpOp.BoolOp{.ftz}.f16.stype     d, a, b, {!}c;

set.CmpOp.bf16.stype                 d, a, b;
set.CmpOp.BoolOp.bf16.stype          d, a, b, {!}c;

set.CmpOp{.ftz}.dtype.f16            d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.f16     d, a, b, {!}c;
.dtype  = { .u16, .s16, .u32, .s32}

set.CmpOp.dtype.bf16                 d, a, b;
set.CmpOp.BoolOp.dtype.bf16          d, a, b, {!}c;
.dtype  = { .u16, .s16, .u32, .s32}

set.CmpOp{.ftz}.dtype.f16x2          d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.f16x2   d, a, b, {!}c;
.dtype  = { .f16x2, .u32, .s32}

set.CmpOp.dtype.bf16x2               d, a, b;
set.CmpOp.BoolOp.dtype.bf16x2        d, a, b, {!}c;
.dtype  = { .bf16x2, .u32, .s32}

.CmpOp  = { eq, ne, lt, le, gt, ge,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.stype  = { .b16, .b32, .b64,
            .u16, .u32, .u64,
            .s16, .s32, .s64,
            .f16, .f32, .f64};
```

- PTX ISA 版本：Introduced in PTX ISA version 4.2. set.{u16, u32, s16, s32}.f16 and set.{u32, s32}.f16x2 are introduced in PTX ISA version 6.5. set.{u16, u32, s16, s32}.bf16, set.{u32, s32, bf16x2}.bf16x2, set.bf16.{s16,u16,f16,b16,s32,u32,f32,b32,s64,u64,f64,b64} are introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_53 or higher. set.{u16, u32, s16, s32}.bf16, set.{u32, s32, bf16x2}.bf16x2, set.bf16.{s16,u16,f16,b16,s32,u32,f32,b32,s64,u64,f64,b64} require sm_90 or higher.
- 範例：

```ptx
set.lt.and.f16.f16  d,a,b,r;
set.eq.f16x2.f16x2  d,i,n;
set.eq.u32.f16x2    d,i,n;
set.lt.and.u16.f16  d,a,b,r;
set.ltu.or.bf16.f16    d,u,v,s;
set.equ.bf16x2.bf16x2  d,j,m;
set.geu.s32.bf16x2     d,j,m;
set.num.xor.s32.bf16   d,u,v,s;
```

### 9.7.6.2 setp

- 官方摘要：Compare two numeric values with a relational operator, and optionally combine this result with a predicate value by applying a Boolean operator.
- 說明（官方節錄）：Compares two values and combines the result with another predicate value by applying a Boolean operator. This result is written to the destination operand. Operand c, p and q has type .pred. For instruction type .f16, operands a and b have type .b16 or .f16. For instruction type .f16x2, operands a and b have type .b32. For instruction type .bf16, operands a and b have type .b16…
- 語法：

```ptx
setp.CmpOp{.ftz}.f16           p, a, b;
setp.CmpOp.BoolOp{.ftz}.f16    p, a, b, {!}c;

setp.CmpOp{.ftz}.f16x2         p|q, a, b;
setp.CmpOp.BoolOp{.ftz}.f16x2  p|q, a, b, {!}c;

setp.CmpOp.bf16                p, a, b;
setp.CmpOp.BoolOp.bf16         p, a, b, {!}c;

setp.CmpOp.bf16x2              p|q, a, b;
setp.CmpOp.BoolOp.bf16x2       p|q, a, b, {!}c;

.CmpOp  = { eq, ne, lt, le, gt, ge,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
```

- PTX ISA 版本：Introduced in PTX ISA version 4.2. setp.{bf16/bf16x2} introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_53 or higher. setp.{bf16/bf16x2} requires sm_90 or higher.
- 範例：

```ptx
setp.lt.and.f16x2  p|q,a,b,r;
@q  setp.eq.f16    p,i,n;

setp.gt.or.bf16x2  u|v,c,d,s;
@q  setp.eq.bf16   u,j,m;
```

