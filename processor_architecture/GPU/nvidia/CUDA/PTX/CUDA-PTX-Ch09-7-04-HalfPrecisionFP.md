---
title: PTX ISA Ch09.7.4 - 半精度浮點
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: .f16／.f16x2／.bf16 的 add、sub、mul、fma、neg、abs、min、max、tanh、ex2 等。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - fp16
  - bf16
  - half-precision
---

# 9.7.4 Half Precision Floating-Point Instructions

> 官方章節：9.7.4. Half Precision Floating-Point Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`.f16`／`.f16x2`／`.bf16` 的 add、sub、mul、fma、neg、abs、min、max、tanh、ex2 等。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.4.1 add\|add]] | Performs addition and writes the resulting value into a destination register. |
| [[#9.7.4.2 sub\|sub]] | Performs subtraction and writes the resulting value into a destination register. |
| [[#9.7.4.3 mul\|mul]] | Performs multiplication and writes the resulting value into a destination register. |
| [[#9.7.4.4 fma\|fma]] | Performs a fused multiply-add with no loss of precision in the intermediate product and addition. |
| [[#9.7.4.5 neg\|neg]] | Negate the sign of a and store the result in d. |
| [[#9.7.4.6 abs\|abs]] | Take absolute value of a and store the result in d. |
| [[#9.7.4.7 min\|min]] | Find the minimum of two values. |
| [[#9.7.4.8 max\|max]] | Find the maximum of two values. |
| [[#9.7.4.9 tanh\|tanh]] | Find the hyperbolic tangent of a value (in radians) |
| [[#9.7.4.10 ex2\|ex2]] | Find the base-2 exponent of input. |

## 指令詳細

### 9.7.4.1 add

- 官方摘要：Add two values.
- 說明（官方節錄）：Performs addition and writes the resulting value into a destination register. For .f16x2 and .bf16x2 instruction type, forms input vectors by half word values from source operands. Half-word operands are then added in parallel to produce .f16x2 or .bf16x2 result in destination. For .f16 instruction type, operands d, a and b have .f16 or .b16 type. For .f16x2 instruction type, o…
- 語法：

```ptx
add{.rnd}{.ftz}{.sat}.f16   d, a, b;
add{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

add{.rnd}.bf16   d, a, b;
add{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };
```

- PTX ISA 版本：Introduced in PTX ISA version 4.2. add{.rnd}.bf16 and add{.rnd}.bf16x2 introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_53 or higher. add{.rnd}.bf16 and add{.rnd}.bf16x2 requires sm_90 or higher.
- 範例：

```ptx
// scalar f16 additions
add.f16        d0, a0, b0;
add.rn.f16     d1, a1, b1;
add.bf16       bd0, ba0, bb0;
add.rn.bf16    bd1, ba1, bb1;

// SIMD f16 addition
cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
cvt.rn.f16.f32 h2, f2;
cvt.rn.f16.f32 h3, f3;
mov.b32  p1, {h0, h1};   // pack two f16 to 32bit f16x2
mov.b32  p2, {h2, h3};   // pack two f16 to 32bit f16x2
add.f16x2  p3, p1, p2;   // SIMD f16x2 addition
```

### 9.7.4.2 sub

- 官方摘要：Subtract two values.
- 說明（官方節錄）：Performs subtraction and writes the resulting value into a destination register. For .f16x2 and .bf16x2 instruction type, forms input vectors by half word values from source operands. Half-word operands are then subtracted in parallel to produce .f16x2 or .bf16x2 result in destination. For .f16 instruction type, operands d, a and b have .f16 or .b16 type. For .f16x2 instruction…
- 語法：

```ptx
sub{.rnd}{.ftz}{.sat}.f16   d, a, b;
sub{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

sub{.rnd}.bf16   d, a, b;
sub{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };
```

- PTX ISA 版本：Introduced in PTX ISA version 4.2. sub{.rnd}.bf16 and sub{.rnd}.bf16x2 introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_53 or higher. sub{.rnd}.bf16 and sub{.rnd}.bf16x2 requires sm_90 or higher.
- 範例：

```ptx
// scalar f16 subtractions
sub.f16        d0, a0, b0;
sub.rn.f16     d1, a1, b1;
sub.bf16       bd0, ba0, bb0;
sub.rn.bf16    bd1, ba1, bb1;

// SIMD f16 subtraction
cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
cvt.rn.f16.f32 h2, f2;
cvt.rn.f16.f32 h3, f3;
mov.b32  p1, {h0, h1};   // pack two f16 to 32bit f16x2
mov.b32  p2, {h2, h3};   // pack two f16 to 32bit f16x2
sub.f16x2  p3, p1, p2;   // SIMD f16x2 subtraction
```

### 9.7.4.3 mul

- 官方摘要：Multiply two values.
- 說明（官方節錄）：Performs multiplication and writes the resulting value into a destination register. For .f16x2 and .bf16x2 instruction type, forms input vectors by half word values from source operands. Half-word operands are then multiplied in parallel to produce .f16x2 or .bf16x2 result in destination. For .f16 instruction type, operands d, a and b have .f16 or .b16 type. For .f16x2 instruct…
- 語法：

```ptx
mul{.rnd}{.ftz}{.sat}.f16   d, a, b;
mul{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

mul{.rnd}.bf16   d, a, b;
mul{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };
```

- PTX ISA 版本：Introduced in PTX ISA version 4.2. mul{.rnd}.bf16 and mul{.rnd}.bf16x2 introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_53 or higher. mul{.rnd}.bf16 and mul{.rnd}.bf16x2 requires sm_90 or higher.
- 範例：

```ptx
// scalar f16 multiplications
mul.f16        d0, a0, b0;
mul.rn.f16     d1, a1, b1;
mul.bf16       bd0, ba0, bb0;
mul.rn.bf16    bd1, ba1, bb1;

// SIMD f16 multiplication
cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
cvt.rn.f16.f32 h2, f2;
cvt.rn.f16.f32 h3, f3;
mov.b32  p1, {h0, h1};   // pack two f16 to 32bit f16x2
mov.b32  p2, {h2, h3};   // pack two f16 to 32bit f16x2
mul.f16x2  p3, p1, p2;   // SIMD f16x2 multiplication
```

### 9.7.4.4 fma

- 官方摘要：Fused multiply-add
- 說明（官方節錄）：Performs a fused multiply-add with no loss of precision in the intermediate product and addition. For .f16x2 and .bf16x2 instruction type, forms input vectors by half word values from source operands. Half-word operands are then operated in parallel to produce .f16x2 or .bf16x2 result in destination. For .f16 instruction type, operands d, a, b and c have .f16 or .b16 type. For …
- 語法：

```ptx
fma.rnd{.ftz}{.sat}.f16     d, a, b, c;
fma.rnd{.ftz}{.sat}.f16x2   d, a, b, c;
fma.rnd{.ftz}.relu.f16      d, a, b, c;
fma.rnd{.ftz}.relu.f16x2    d, a, b, c;
fma.rnd{.relu}.bf16         d, a, b, c;
fma.rnd{.relu}.bf16x2       d, a, b, c;
fma.rnd.oob.{relu}.type     d, a, b, c;

.rnd = { .rn };
```

- PTX ISA 版本：Introduced in PTX ISA version 4.2. fma.relu.{f16, f16x2} and fma{.relu}.{bf16, bf16x2} introduced in PTX ISA version 7.0. Support for modifier .oob introduced in PTX ISA version 8.1.
- 目標架構：Requires sm_53 or higher. fma.relu.{f16, f16x2} and fma{.relu}.{bf16, bf16x2} require sm_80 or higher. fma{.oob}.{f16, f16x2, bf16, bf16x2} requires sm_90 or higher.
- 範例：

```ptx
// scalar f16 fused multiply-add
fma.rn.f16         d0, a0, b0, c0;
fma.rn.f16         d1, a1, b1, c1;
fma.rn.relu.f16    d1, a1, b1, c1;
fma.rn.oob.f16      d1, a1, b1, c1;
fma.rn.oob.relu.f16 d1, a1, b1, c1;

// scalar bf16 fused multiply-add
fma.rn.bf16        d1, a1, b1, c1;
fma.rn.relu.bf16   d1, a1, b1, c1;
fma.rn.oob.bf16       d1, a1, b1, c1;
fma.rn.oob.relu.bf16  d1, a1, b1, c1;

// SIMD f16 fused multiply-add
```

### 9.7.4.5 neg

- 官方摘要：Arithmetic negate.
- 說明（官方節錄）：Negate the sign of a and store the result in d. For .f16x2 and .bf16x2 instruction type, forms input vector by extracting half word values from the source operand. Half-word operands are then negated in parallel to produce .f16x2 or .bf16x2 result in destination. For .f16 instruction type, operands d and a have .f16 or .b16 type. For .f16x2 instruction type, operands d and a ha…
- 語法：

```ptx
neg{.ftz}.f16    d, a;
neg{.ftz}.f16x2  d, a;
neg.bf16         d, a;
neg.bf16x2       d, a;
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0. neg.bf16 and neg.bf16x2 introduced in PTX ISA 7.0.
- 目標架構：Requires sm_53 or higher. neg.bf16 and neg.bf16x2 requires architecture sm_80 or higher.
- 範例：

```ptx
neg.ftz.f16  x,f0;
neg.bf16     x,b0;
neg.bf16x2   x1,b1;
```

### 9.7.4.6 abs

- 官方摘要：Absolute value
- 說明（官方節錄）：Take absolute value of a and store the result in d. For .f16x2 and .bf16x2 instruction type, forms input vector by extracting half word values from the source operand. Absolute values of half-word operands are then computed in parallel to produce .f16x2 or .bf16x2 result in destination. For .f16 instruction type, operands d and a have .f16 or .b16 type. For .f16x2 instruction t…
- 語法：

```ptx
abs{.ftz}.f16    d, a;
abs{.ftz}.f16x2  d, a;
abs.bf16         d, a;
abs.bf16x2       d, a;
```

- PTX ISA 版本：Introduced in PTX ISA version 6.5. abs.bf16 and abs.bf16x2 introduced in PTX ISA 7.0.
- 目標架構：Requires sm_53 or higher. abs.bf16 and abs.bf16x2 requires architecture sm_80 or higher.
- 範例：

```ptx
abs.ftz.f16  x,f0;
abs.bf16     x,b0;
abs.bf16x2   x1,b1;
```

### 9.7.4.7 min

- 官方摘要：Find the minimum of two values.
- 說明（官方節錄）：Store the minimum of a and b in d. For .f16x2 and .bf16x2 instruction types, input vectors are formed with half-word values from source operands. Half-word operands are then processed in parallel to store .f16x2 or .bf16x2 result in destination. For .f16 instruction type, operands d and a have .f16 or .b16 type. For .f16x2 instruction type, operands d and a have .f16x2 or .b32 …
- 語法：

```ptx
min{.ftz}{.NaN}{.xorsign.abs}.f16      d, a, b;
min{.ftz}{.NaN}{.xorsign.abs}.f16x2    d, a, b;
min{.NaN}{.xorsign.abs}.bf16           d, a, b;
min{.NaN}{.xorsign.abs}.bf16x2         d, a, b;
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. min.xorsign introduced in PTX ISA version 7.2.
- 目標架構：Requires sm_80 or higher. min.xorsign.abs support requires sm_86 or higher.
- 範例：

```ptx
min.ftz.f16       h0,h1,h2;
min.f16x2         b0,b1,b2;
// SIMD fp16 min with .NaN
min.NaN.f16x2     b0,b1,b2;
min.bf16          h0, h1, h2;
// SIMD bf16 min with NaN
min.NaN.bf16x2    b0, b1, b2;
// scalar bf16 min with xorsign.abs
min.xorsign.abs.bf16 Rd, Ra, Rb
```

### 9.7.4.8 max

- 官方摘要：Find the maximum of two values.
- 說明（官方節錄）：Store the maximum of a and b in d. For .f16x2 and .bf16x2 instruction types, input vectors are formed with half-word values from source operands. Half-word operands are then processed in parallel to store .f16x2 or .bf16x2 result in destination. For .f16 instruction type, operands d and a have .f16 or .b16 type. For .f16x2 instruction type, operands d and a have .f16x2 or .b32 …
- 語法：

```ptx
max{.ftz}{.NaN}{.xorsign.abs}.f16      d, a, b;
max{.ftz}{.NaN}{.xorsign.abs}.f16x2    d, a, b;
max{.NaN}{.xorsign.abs}.bf16           d, a, b;
max{.NaN}{.xorsign.abs}.bf16x2         d, a, b;
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. max.xorsign.abs introduced in PTX ISA version 7.2.
- 目標架構：Requires sm_80 or higher. max.xorsign.abs support requires sm_86 or higher.
- 範例：

```ptx
max.ftz.f16       h0,h1,h2;
max.f16x2         b0,b1,b2;
// SIMD fp16 max with NaN
max.NaN.f16x2     b0,b1,b2;
// scalar f16 max with xorsign.abs
max.xorsign.abs.f16 Rd, Ra, Rb;
max.bf16          h0, h1, h2;
// scalar bf16 max and NaN
max.NaN.bf16x2    b0, b1, b2;
// SIMD bf16 max with xorsign.abs
max.xorsign.abs.bf16x2 Rd, Ra, Rb;
```

### 9.7.4.9 tanh

- 官方摘要：Find the hyperbolic tangent of a value (in radians)
- 說明（官方節錄）：Take hyperbolic tangent value of a. The type of operands d and a are as specified by .type. For .f16x2 or .bf16x2 instruction type, each of the half-word operands are operated in parallel and the results are packed appropriately into a .f16x2 or .bf16x2.
- 語法：

```ptx
tanh.approx.type d, a;

.type = {.f16, .f16x2, .bf16, .bf16x2}
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. tanh.approx.{bf16/bf16x2} introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_75 or higher. tanh.approx.{bf16/bf16x2} requires sm_90 or higher.
- 範例：

```ptx
tanh.approx.f16    h1, h0;
tanh.approx.f16x2  hd1, hd0;
tanh.approx.bf16   b1, b0;
tanh.approx.bf16x2 hb1, hb0;
```

### 9.7.4.10 ex2

- 官方摘要：Find the base-2 exponent of input.
- 說明（官方節錄）：Raise 2 to the power a. The type of operands d and a are as specified by .type. For .f16x2 or .bf16x2 instruction type, each of the half-word operands are operated in parallel and the results are packed appropriately into a .f16x2 or .bf16x2.
- 語法：

```ptx
ex2.approx.atype     d, a;
ex2.approx.ftz.btype d, a;

.atype = { .f16,  .f16x2}
.btype = { .bf16, .bf16x2}
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. ex2.approx.ftz.{bf16/bf16x2} introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_75 or higher. ex2.approx.ftz.{bf16/bf16x2} requires sm_90 or higher.
- 範例：

```ptx
ex2.approx.f16         h1, h0;
ex2.approx.f16x2       hd1, hd0;
ex2.approx.ftz.bf16    b1, b2;
ex2.approx.ftz.bf16x2  hb1, hb2;
```

