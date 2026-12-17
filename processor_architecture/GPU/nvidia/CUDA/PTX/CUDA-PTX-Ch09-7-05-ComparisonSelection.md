---
title: PTX ISA Ch09.7.5 - 比較與選擇
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: set、setp、selp、slct：比較、設定述詞、依述詞選值。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - compare
  - predicate
  - select
---

# 9.7.5 Comparison and Selection Instructions

> 官方章節：9.7.5. Comparison and Selection Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`set`、`setp`、`selp`、`slct`：比較、設定述詞、依述詞選值。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.5.1 set\|set]] | Compare two numeric values with a relational operator, and optionally combine this result with a predicate value by applying a Boolean opera |
| [[#9.7.5.2 setp\|setp]] | Compare two numeric values with a relational operator, and (optionally) combine this result with a predicate value by applying a Boolean ope |
| [[#9.7.5.3 selp\|selp]] | Select between source operands, based on the value of the predicate source operand. |
| [[#9.7.5.4 slct\|slct]] | Select one source operand, based on the sign of the third operand. |

## 指令詳細

### 9.7.5.1 set

- 官方摘要：Compare two numeric values with a relational operator, and optionally combine this result with a predicate value by applying a Boolean operator.
- 說明（官方節錄）：Compares two numeric values and optionally combines the result with another predicate value by applying a Boolean operator. If this result is True, 1.0f is written for floating-point destination types, and 0xffffffff is written for integer destination types. Otherwise, 0x00000000 is written. Operand dhas type .dtype; operands a and b have type .stype; operand c has type .pred.
- 語法：

```ptx
set.CmpOp{.ftz}.dtype.stype         d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.stype  d, a, b, {!}c;

.CmpOp  = { eq, ne, lt, le, gt, ge, lo, ls, hi, hs,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.dtype  = { .u32, .s32, .f32 };
.stype  = { .b16, .b32, .b64,
            .u16, .u32, .u64,
            .s16, .s32, .s64,
                  .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：set with .f64 source type requires sm_13 or higher.
- 範例：

```ptx
@p  set.lt.and.f32.s32  d,a,b,r;
    set.eq.u32.u32      d,i,n;
```

### 9.7.5.2 setp

- 官方摘要：Compare two numeric values with a relational operator, and (optionally) combine this result with a predicate value by applying a Boolean operator.
- 說明（官方節錄）：Compares two values and combines the result with another predicate value by applying a Boolean operator. This result is written to the first destination operand. A related value computed using the complement of the compare result is written to the second destination operand. Applies to all numeric types. Operands a and b have type .type; operands p, q, and c have type .pred. Th…
- 語法：

```ptx
setp.CmpOp{.ftz}.type         p[|q], a, b;
setp.CmpOp.BoolOp{.ftz}.type  p[|q], a, b, {!}c;

.CmpOp  = { eq, ne, lt, le, gt, ge, lo, ls, hi, hs,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.type   = { .b16, .b32, .b64,
            .u16, .u32, .u64,
            .s16, .s32, .s64,
                  .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：setp with .f64 source type requires sm_13 or higher.
- 範例：

```ptx
setp.lt.and.s32  p|q,a,b,r;
@q  setp.eq.u32      p,i,n;
```

### 9.7.5.3 selp

- 官方摘要：Select between source operands, based on the value of the predicate source operand.
- 說明（官方節錄）：Conditional selection. If c is True, a is stored in d, b otherwise. Operands d, a, and b must be of the same type. Operand c is a predicate.
- 語法：

```ptx
selp.type d, a, b, c;

.type = { .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64,
                .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：selp.f64 requires sm_13 or higher.
- 範例：

```ptx
selp.s32  r0,r,g,p;
@q  selp.f32  f0,t,x,xp;
```

### 9.7.5.4 slct

- 官方摘要：Select one source operand, based on the sign of the third operand.
- 說明（官方節錄）：Conditional selection. If c ≥ 0, a is stored in d, otherwise b is stored in d. Operands d, a, and b are treated as a bitsize type of the same width as the first instruction type; operand c must match the second instruction type (.s32 or .f32). The selected input is copied to the output without modification.
- 語法：

```ptx
slct.dtype.s32        d, a, b, c;
slct{.ftz}.dtype.f32  d, a, b, c;

.dtype = { .b16, .b32, .b64,
           .u16, .u32, .u64,
           .s16, .s32, .s64,
                 .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：slct.f64 requires sm_13 or higher.
- 範例：

```ptx
slct.u32.s32  x, y, z, val;
slct.ftz.u64.f32  A, B, C, fval;
```

