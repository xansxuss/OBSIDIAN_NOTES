---
title: PTX ISA Ch09.7.7 - 邏輯與位移
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: and、or、xor、not、cnot、lop3（三輸入邏輯）、shf（漏斗位移）、shl、shr。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - logic
  - shift
  - bitwise
---

# 9.7.7 Logic and Shift Instructions

> 官方章節：9.7.7. Logic and Shift Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`and`、`or`、`xor`、`not`、`cnot`、`lop3`（三輸入邏輯）、`shf`（漏斗位移）、`shl`、`shr`。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.7.1 and\|and]] | Compute the bit-wise and operation for the bits in a and b. |
| [[#9.7.7.2 or\|or]] | Compute the bit-wise or operation for the bits in a and b. |
| [[#9.7.7.3 xor\|xor]] | Bitwise exclusive-OR (inequality). |
| [[#9.7.7.4 not\|not]] | Bitwise negation; one’s complement. |
| [[#9.7.7.5 cnot\|cnot]] | C/C++ style logical negation. |
| [[#9.7.7.6 lop3\|lop3]] | Arbitrary logical operation on 3 inputs. |
| [[#9.7.7.7 shf\|shf]] | Shift the 64-bit value formed by concatenating operands a and b left or right by the amount specified by the unsigned 32-bit value in c. Ope |
| [[#9.7.7.8 shl\|shl]] | Shift bits left, zero-fill on right. |
| [[#9.7.7.9 shr\|shr]] | Shift bits right, sign or zero-fill on left. |

## 指令詳細

### 9.7.7.1 and

- 官方摘要：Bitwise AND.
- 說明（官方節錄）：Compute the bit-wise and operation for the bits in a and b.
- 語法：

```ptx
and.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
and.b32  x,q,r;
and.b32  sign,fpvalue,0x80000000;
```

### 9.7.7.2 or

- 官方摘要：Biwise OR.
- 說明（官方節錄）：Compute the bit-wise or operation for the bits in a and b.
- 語法：

```ptx
or.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
or.b32  mask mask,0x00010001
or.pred  p,q,r;
```

### 9.7.7.3 xor

- 官方摘要：Bitwise exclusive-OR (inequality).
- 說明（官方節錄）：Compute the bit-wise exclusive-or operation for the bits in a and b.
- 語法：

```ptx
xor.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
xor.b32  d,q,r;
xor.b16  d,x,0x0001;
```

### 9.7.7.4 not

- 官方摘要：Bitwise negation; one’s complement.
- 說明（官方節錄）：Invert the bits in a.
- 語法：

```ptx
not.type d, a;

.type = { .pred, .b16, .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
not.b32  mask,mask;
not.pred  p,q;
```

### 9.7.7.5 cnot

- 官方摘要：C/C++ style logical negation.
- 說明（官方節錄）：Compute the logical negation using C/C++ semantics.
- 語法：

```ptx
cnot.type d, a;

.type = { .b16, .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
cnot.b32 d,a;
```

### 9.7.7.6 lop3

- 官方摘要：Arbitrary logical operation on 3 inputs.
- 說明（官方節錄）：Compute bitwise logical operation on inputs a, b, c and store the result in destination d. Optionally, .BoolOp can be specified to compute the predicate result p by performing a Boolean operation on the destination operand d with the predicate q in the following manner: The sink symbol ‘_’ may be used in place of the destination operand d when .BoolOp qualifier is specified. Th…
- 語法：

```ptx
lop3.b32 d, a, b, c, immLut;
lop3.BoolOp.b32 d|p, a, b, c, immLut, q;

.BoolOp   = { .or , .and };
```

- PTX ISA 版本：Introduced in PTX ISA version 4.3. Support for .BoolOp qualifier introduced in PTX ISA version 8.2.
- 目標架構：Requires sm_50 or higher. Qualifier .BoolOp requires sm_70 or higher.
- 範例：

```ptx
lop3.b32       d, a, b, c, 0x40;
lop3.or.b32  d|p, a, b, c, 0x3f, q;
lop3.and.b32 _|p, a, b, c, 0x3f, q;
```

### 9.7.7.7 shf

- 官方摘要：Funnel shift.
- 說明（官方節錄）：Shift the 64-bit value formed by concatenating operands a and b left or right by the amount specified by the unsigned 32-bit value in c. Operand b holds bits 63:32 and operand a holds bits 31:0 of the 64-bit source value. The source is shifted left or right by the clamped or wrapped value in c. For shf.l, the most-significant 32-bits of the result are written into d; for shf.r,…
- 語法：

```ptx
shf.l.mode.b32  d, a, b, c;  // left shift
shf.r.mode.b32  d, a, b, c;  // right shift

.mode = { .clamp, .wrap };
```

- PTX ISA 版本：Introduced in PTX ISA version 3.1.
- 目標架構：Requires sm_32 or higher.
- 範例：

```ptx
shf.l.clamp.b32  r3,r1,r0,16;

// 128-bit left shift; n < 32
// [r7,r6,r5,r4] = [r3,r2,r1,r0] << n
shf.l.clamp.b32  r7,r2,r3,n;
shf.l.clamp.b32  r6,r1,r2,n;
shf.l.clamp.b32  r5,r0,r1,n;
shl.b32          r4,r0,n;

// 128-bit right shift, arithmetic; n < 32
// [r7,r6,r5,r4] = [r3,r2,r1,r0] >> n
shf.r.clamp.b32  r4,r0,r1,n;
shf.r.clamp.b32  r5,r1,r2,n;
shf.r.clamp.b32  r6,r2,r3,n;
```

### 9.7.7.8 shl

- 官方摘要：Shift bits left, zero-fill on right.
- 說明（官方節錄）：Shift a left by the amount specified by unsigned 32-bit value in b.
- 語法：

```ptx
shl.type d, a, b;

.type = { .b16, .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
shl.b32  q,a,2;
```

### 9.7.7.9 shr

- 官方摘要：Shift bits right, sign or zero-fill on left.
- 說明（官方節錄）：Shift a right by the amount specified by unsigned 32-bit value in b. Signed shifts fill with the sign bit, unsigned and untyped shifts fill with 0.
- 語法：

```ptx
shr.type d, a, b;

.type = { .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
shr.u16  c,a,2;
shr.s32  i,i,1;
shr.b16  k,i,j;
```

