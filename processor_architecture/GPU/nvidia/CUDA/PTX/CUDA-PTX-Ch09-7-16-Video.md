---
title: PTX ISA Ch09.7.16 - 視訊指令
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: vadd/vsub/vabsdiff/vmin/vmax/vshl/vshr/vmad/vset 及其 SIMD 版本（.2、.4），對次字組做運算。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - video
  - simd
---

# 9.7.16 Video Instructions

> 官方章節：9.7.16. Video Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`vadd/vsub/vabsdiff/vmin/vmax/vshl/vshr/vmad/vset` 及其 SIMD 版本（`.2`、`.4`），對次字組做運算。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.16.1.1 vadd, vsub, vabsdiff, vmin, vmax\|vadd, vsub, vabsdiff, vmin, vmax]] | Integer byte/half-word/word addition/subtraction. |
| [[#9.7.16.1.2 vshl, vshr\|vshl, vshr]] | Integer byte/half-word/word left/right shift. |
| [[#9.7.16.1.3 vmad\|vmad]] | Integer byte/half-word/word multiply-accumulate. |
| [[#9.7.16.1.4 vset\|vset]] | Integer byte/half-word/word comparison. |
| [[#9.7.16.2.1 vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2\|vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2]] | Integer dual half-word SIMD addition/subtraction. |
| [[#9.7.16.2.2 vset2\|vset2]] | Integer dual half-word SIMD comparison. |
| [[#9.7.16.2.3 vadd4, vsub4, vavrg4, vabsdiff4, vmin4, vmax4\|vadd4, vsub4, vavrg4, vabsdiff4, vmin4, vmax4]] | Integer quad byte SIMD addition/subtraction. |
| [[#9.7.16.2.4 vset4\|vset4]] | Integer quad byte SIMD comparison. |

## 指令詳細

### 9.7.16.1 Scalar Video Instructions

> 概念說明（官方節錄）：All scalar video instructions operate on 32-bit register operands. The scalar video instructions are: vadd

#### 9.7.16.1.1 vadd, vsub, vabsdiff, vmin, vmax

- 官方摘要：Integer byte/half-word/word addition/subtraction. vabsdiff Integer byte/half-word/word absolute value of difference. vmin, vmax Integer byte/half-word/word minimum/maximum.
- 說明（官方節錄）：Perform scalar arithmetic operation with optional saturate, and optional secondary arithmetic operation or subword data merge.
- 語法：

```ptx
// 32-bit scalar operation, with optional secondary operation
vop.dtype.atype.btype{.sat}       d, a{.asel}, b{.bsel};
vop.dtype.atype.btype{.sat}.op2   d, a{.asel}, b{.bsel}, c;

// 32-bit scalar operation, with optional data merge
vop.dtype.atype.btype{.sat}  d.dsel, a{.asel}, b{.bsel}, c;

 vop   = { vadd, vsub, vabsdiff, vmin, vmax };
.dtype = .atype = .btype = { .u32, .s32 };
.dsel  = .asel  = .bsel  = { .b0, .b1, .b2, .b3, .h0, .h1 };
.op2   = { .add, .min, .max };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：vadd, vsub, vabsdiff, vmin, vmax require sm_20 or higher.
- 範例：

```ptx
vadd.s32.u32.s32.sat      r1, r2.b0, r3.h0;
vsub.s32.s32.u32.sat      r1, r2.h1, r3.h1;
vabsdiff.s32.s32.s32.sat  r1.h0, r2.b0, r3.b2, c;
vmin.s32.s32.s32.sat.add  r1, r2, r3, c;
```

#### 9.7.16.1.2 vshl, vshr

- 官方摘要：Integer byte/half-word/word left/right shift.
- 說明（官方節錄）：Shift a left by unsigned amount in b with optional saturate, and optional secondary arithmetic operation or subword data merge. Left shift fills with zero. Shift a right by unsigned amount in b with optional saturate, and optional secondary arithmetic operation or subword data merge. Signed shift fills with the sign bit, unsigned shift fills with zero.
- 語法：

```ptx
// 32-bit scalar operation, with optional secondary operation
vop.dtype.atype.u32{.sat}.mode       d, a{.asel}, b{.bsel};
vop.dtype.atype.u32{.sat}.mode.op2   d, a{.asel}, b{.bsel}, c;

// 32-bit scalar operation, with optional data merge
vop.dtype.atype.u32{.sat}.mode  d.dsel, a{.asel}, b{.bsel}, c;

 vop   = { vshl, vshr };
.dtype = .atype = { .u32, .s32 };
.mode  = { .clamp, .wrap };
.dsel  = .asel  = .bsel  = { .b0, .b1, .b2, .b3, .h0, .h1 };
.op2   = { .add, .min, .max };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：vshl, vshr require sm_20 or higher.
- 範例：

```ptx
vshl.s32.u32.u32.clamp  r1, r2, r3;
vshr.u32.u32.u32.wrap   r1, r2, r3.h1;
```

#### 9.7.16.1.3 vmad

- 官方摘要：Integer byte/half-word/word multiply-accumulate.
- 說明（官方節錄）：Calculate (a*b) + c, with optional operand negates, plus one mode, and scaling. The source operands support optional negation with some restrictions. Although PTX syntax allows separate negation of the a and b operands, internally this is represented as negation of the product (a*b). That is, (a*b) is negated if and only if exactly one of a or b is negated. PTX allows negation …
- 語法：

```ptx
// 32-bit scalar operation
vmad.dtype.atype.btype{.sat}{.scale}     d, {-}a{.asel}, {-}b{.bsel},
                                         {-}c;
vmad.dtype.atype.btype.po{.sat}{.scale}  d, a{.asel}, b{.bsel}, c;

.dtype = .atype = .btype = { .u32, .s32 };
.asel  = .bsel  = { .b0, .b1, .b2, .b3, .h0, .h1 };
.scale = { .shr7, .shr15 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：vmad requires sm_20 or higher.
- 範例：

```ptx
vmad.s32.s32.u32.sat    r0, r1, r2, -r3;
vmad.u32.u32.u32.shr15  r0, r1.h0, r2.h0, r3;
```

#### 9.7.16.1.4 vset

- 官方摘要：Integer byte/half-word/word comparison.
- 說明（官方節錄）：Compare input values using specified comparison, with optional secondary arithmetic operation or subword data merge. The intermediate result of the comparison is always unsigned, and therefore destination d and operand c are also unsigned.
- 語法：

```ptx
// 32-bit scalar operation, with optional secondary operation
vset.atype.btype.cmp       d, a{.asel}, b{.bsel};
vset.atype.btype.cmp.op2   d, a{.asel}, b{.bsel}, c;

// 32-bit scalar operation, with optional data merge
vset.atype.btype.cmp  d.dsel, a{.asel}, b{.bsel}, c;

.atype = .btype = { .u32, .s32 };
.cmp   = { .eq, .ne, .lt, .le, .gt, .ge };
.dsel  = .asel  = .bsel  = { .b0, .b1, .b2, .b3, .h0, .h1 };
.op2   = { .add, .min, .max };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：vset requires sm_20 or higher.
- 範例：

```ptx
vset.s32.u32.lt    r1, r2, r3;
vset.u32.u32.ne    r1, r2, r3.h1;
```

### 9.7.16.2 SIMD Video Instructions

> 概念說明（官方節錄）：The SIMD video instructions operate on pairs of 16-bit values and quads of 8-bit values. The SIMD video instructions are:

#### 9.7.16.2.1 vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2

- 官方摘要：Integer dual half-word SIMD addition/subtraction. vavrg2 Integer dual half-word SIMD average. vabsdiff2 Integer dual half-word SIMD absolute value of difference. vmin2, vmax2 Integer dual half-word SIMD minimum/maximum.
- 說明（官方節錄）：Two-way SIMD parallel arithmetic operation with secondary operation. Elements of each dual half-word source to the operation are selected from any of the four half-words in the two source operands a and b using the asel and bsel modifiers. The selected half-words are then operated on in parallel. The results are optionally clamped to the appropriate range determined by the dest…
- 語法：

```ptx
// SIMD instruction with secondary SIMD merge operation
vop2.dtype.atype.btype{.sat}  d{.mask}, a{.asel}, b{.bsel}, c;

// SIMD instruction with secondary accumulate operation
vop2.dtype.atype.btype.add  d{.mask}, a{.asel}, b{.bsel}, c;

 vop2  = { vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2 };
.dtype = .atype = .btype = { .u32, .s32 };
.mask  = { .h0, .h1, .h10 };  // defaults to .h10
.asel  = .bsel  = { .hxy, where x,y are from { 0, 1, 2, 3 } };
   .asel defaults to .h10
   .bsel defaults to .h32
```

- PTX ISA 版本：Introduced in PTX ISA version 3.0.
- 目標架構：vadd2, vsub2, varvg2, vabsdiff2, vmin2, vmax2 require sm_30 or higher.
- 範例：

```ptx
vadd2.s32.s32.u32.sat  r1, r2, r3, r1;
vsub2.s32.s32.s32.sat  r1.h0, r2.h10, r3.h32, r1;
vmin2.s32.u32.u32.add  r1.h10, r2.h00, r3.h22, r1;
```

#### 9.7.16.2.2 vset2

- 官方摘要：Integer dual half-word SIMD comparison.
- 說明（官方節錄）：Two-way SIMD parallel comparison with secondary operation. Elements of each dual half-word source to the operation are selected from any of the four half-words in the two source operands a and b using the asel and bsel modifiers. The selected half-words are then compared in parallel. The intermediate result of the comparison is always unsigned, and therefore the half-words of d…
- 語法：

```ptx
// SIMD instruction with secondary SIMD merge operation
vset2.atype.btype.cmp  d{.mask}, a{.asel}, b{.bsel}, c;

// SIMD instruction with secondary accumulate operation
vset2.atype.btype.cmp.add  d{.mask}, a{.asel}, b{.bsel}, c;

.atype = .btype = { .u32, .s32 };
.cmp   = { .eq, .ne, .lt, .le, .gt, .ge };
.mask  = { .h0, .h1, .h10 };  // defaults to .h10
.asel  = .bsel  = { .hxy, where x,y are from { 0, 1, 2, 3 } };
   .asel defaults to .h10
   .bsel defaults to .h32
```

- PTX ISA 版本：Introduced in PTX ISA version 3.0.
- 目標架構：vset2 requires sm_30 or higher.
- 範例：

```ptx
vset2.s32.u32.lt      r1, r2, r3, r0;
vset2.u32.u32.ne.add  r1, r2, r3, r0;
```

#### 9.7.16.2.3 vadd4, vsub4, vavrg4, vabsdiff4, vmin4, vmax4

- 官方摘要：Integer quad byte SIMD addition/subtraction. vavrg4 Integer quad byte SIMD average. vabsdiff4 Integer quad byte SIMD absolute value of difference. vmin4, vmax4 Integer quad byte SIMD minimum/maximum.
- 說明（官方節錄）：Four-way SIMD parallel arithmetic operation with secondary operation. Elements of each quad byte source to the operation are selected from any of the eight bytes in the two source operands a and b using the asel and bsel modifiers. The selected bytes are then operated on in parallel. The results are optionally clamped to the appropriate range determined by the destination type …
- 語法：

```ptx
// SIMD instruction with secondary SIMD merge operation
vop4.dtype.atype.btype{.sat}  d{.mask}, a{.asel}, b{.bsel}, c;

// SIMD instruction with secondary accumulate operation
vop4.dtype.atype.btype.add  d{.mask}, a{.asel}, b{.bsel}, c;
vop4  = { vadd4, vsub4, vavrg4, vabsdiff4, vmin4, vmax4 };

.dtype = .atype = .btype = { .u32, .s32 };
.mask  = { .b0,
           .b1, .b10
           .b2, .b20, .b21, .b210,
           .b3, .b30, .b31, .b310, .b32, .b320, .b321, .b3210 };
    defaults to .b3210
.asel = .bsel = .bxyzw, where x,y,z,w are from { 0, ..., 7 };
   .asel defaults to .b3210
   .bsel defaults to .b7654
```

- PTX ISA 版本：Introduced in PTX ISA version 3.0.
- 目標架構：vadd4, vsub4, varvg4, vabsdiff4, vmin4, vmax4 require sm_30 or higher.
- 範例：

```ptx
vadd4.s32.s32.u32.sat  r1, r2, r3, r1;
vsub4.s32.s32.s32.sat  r1.b0, r2.b3210, r3.b7654, r1;
vmin4.s32.u32.u32.add  r1.b00, r2.b0000, r3.b2222, r1;
```

#### 9.7.16.2.4 vset4

- 官方摘要：Integer quad byte SIMD comparison.
- 說明（官方節錄）：Four-way SIMD parallel comparison with secondary operation. Elements of each quad byte source to the operation are selected from any of the eight bytes in the two source operands a and b using the asel and bsel modifiers. The selected bytes are then compared in parallel. The intermediate result of the comparison is always unsigned, and therefore the bytes of destination d and o…
- 語法：

```ptx
// SIMD instruction with secondary SIMD merge operation
vset4.atype.btype.cmp  d{.mask}, a{.asel}, b{.bsel}, c;

// SIMD instruction with secondary accumulate operation
vset4.atype.btype.cmp.add  d{.mask}, a{.asel}, b{.bsel}, c;

.atype = .btype = { .u32, .s32 };
.cmp   = { .eq, .ne, .lt, .le, .gt, .ge };
.mask  = { .b0,
           .b1, .b10
           .b2, .b20, .b21, .b210,
           .b3, .b30, .b31, .b310, .b32, .b320, .b321, .b3210 };
    defaults to .b3210
.asel = .bsel = .bxyzw, where x,y,z,w are from { 0, ..., 7 };
   .asel defaults to .b3210
   .bsel defaults to .b7654
```

- PTX ISA 版本：Introduced in PTX ISA version 3.0.
- 目標架構：vset4 requires sm_30 or higher.
- 範例：

```ptx
vset4.s32.u32.lt      r1, r2, r3, r0;
vset4.u32.u32.ne.max  r1, r2, r3, r0;
```

