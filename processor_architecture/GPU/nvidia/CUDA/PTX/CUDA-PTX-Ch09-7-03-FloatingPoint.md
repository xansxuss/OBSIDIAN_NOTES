---
title: PTX ISA Ch09.7.3 - 浮點運算
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: 單／雙精度浮點：add、sub、mul、fma、mad、div、rcp、sqrt、rsqrt、sin、cos、lg2、ex2、tanh、testp、copysign 等，含捨入模式與 .ftz/.sat。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - floating-point
  - fp32
  - fp64
---

# 9.7.3 Floating-Point Instructions

> 官方章節：9.7.3. Floating-Point Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

單／雙精度浮點：add、sub、mul、fma、mad、div、rcp、sqrt、rsqrt、sin、cos、lg2、ex2、tanh、testp、copysign 等，含捨入模式與 .ftz/.sat。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.3.1 testp\|testp]] | Test floating-point property. |
| [[#9.7.3.2 copysign\|copysign]] | Copy sign of one input to another. |
| [[#9.7.3.3 add\|add]] | Performs addition and writes the resulting value into a destination register. |
| [[#9.7.3.4 sub\|sub]] | Subtract one value from another. |
| [[#9.7.3.5 mul\|mul]] | Compute the product of two values. |
| [[#9.7.3.6 fma\|fma]] | Performs a fused multiply-add with no loss of precision in the intermediate product and addition. |
| [[#9.7.3.7 mad\|mad]] | Multiply two values and add a third value. |
| [[#9.7.3.8 div\|div]] | Divide one value by another. |
| [[#9.7.3.9 abs\|abs]] | Take the absolute value of a and store the result in d. |
| [[#9.7.3.10 neg\|neg]] | Negate the sign of a and store the result in d. |
| [[#9.7.3.11 min\|min]] | Find the minimum of two values. |
| [[#9.7.3.12 max\|max]] | Find the maximum of two values. |
| [[#9.7.3.13 rcp\|rcp]] | Take the reciprocal of a value. |
| [[#9.7.3.14 rcp.approx.ftz.f64\|rcp.approx.ftz.f64]] | Compute a fast, gross approximation to the reciprocal of a value. |
| [[#9.7.3.15 sqrt\|sqrt]] | Take the square root of a value. |
| [[#9.7.3.16 rsqrt\|rsqrt]] | Take the reciprocal of the square root of a value. |
| [[#9.7.3.17 rsqrt.approx.ftz.f64\|rsqrt.approx.ftz.f64]] | Compute an approximation of the square root reciprocal of a value. |
| [[#9.7.3.18 sin\|sin]] | Find the sine of the angle a (in radians). |
| [[#9.7.3.19 cos\|cos]] | Find the cosine of a value. |
| [[#9.7.3.20 lg2\|lg2]] | Find the base-2 logarithm of a value. |
| [[#9.7.3.21 ex2\|ex2]] | Find the base-2 exponential of a value. |
| [[#9.7.3.22 tanh\|tanh]] | Find the hyperbolic tangent of a value (in radians) |

## 指令詳細

### 9.7.3.1 testp

- 官方摘要：Test floating-point property.
- 說明（官方節錄）：testp tests common properties of floating-point numbers and returns a predicate value of 1 if True and 0 if False. True if the input is not infinite or NaN True if the input is positive or negative infinity True if the input is not NaN True if the input is NaN True if the input is a normal number (not NaN, not infinity) True if the input is a subnormal number (not NaN, not infi…
- 語法：

```ptx
testp.op.type  p, a;  // result is .pred

.op   = { .finite, .infinite,
          .number, .notanumber,
          .normal, .subnormal };
.type = { .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：Requires sm_20 or higher.
- 範例：

```ptx
testp.notanumber.f32  isnan, f0;
testp.infinite.f64    p, X;
```

### 9.7.3.2 copysign

- 官方摘要：Copy sign of one input to another.
- 說明（官方節錄）：Copy sign bit of a into value of b, and return the result as d.
- 語法：

```ptx
copysign.type  d, a, b;

.type = { .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：Requires sm_20 or higher.
- 範例：

```ptx
copysign.f32  x, y, z;
copysign.f64  A, B, C;
```

### 9.7.3.3 add

- 官方摘要：Add two values.
- 說明（官方節錄）：Performs addition and writes the resulting value into a destination register.
- 語法：

```ptx
add{.rnd}{.ftz}{.sat}.f32  d, a, b;
add{.rnd}.f64              d, a, b;

.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：add.f32 supported on all target architectures. add.f64 requires sm_13 or higher. Rounding modifiers have the following target requirements: available for all targets for add.f64, requires sm_13 or higher. for add.f32, requires sm_20 or higher.
- 範例：

```ptx
@p  add.rz.ftz.f32  f1,f2,f3;
```

### 9.7.3.4 sub

- 官方摘要：Subtract one value from another.
- 說明（官方節錄）：Performs subtraction and writes the resulting value into a destination register.
- 語法：

```ptx
sub{.rnd}{.ftz}{.sat}.f32  d, a, b;
sub{.rnd}.f64              d, a, b;

.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：sub.f32 supported on all target architectures. sub.f64 requires sm_13 or higher. Rounding modifiers have the following target requirements: available for all targets for sub.f64, requires sm_13 or higher. for sub.f32, requires sm_20 or higher.
- 範例：

```ptx
sub.f32 c,a,b;
sub.rn.ftz.f32  f1,f2,f3;
```

### 9.7.3.5 mul

- 官方摘要：Multiply two values.
- 說明（官方節錄）：Compute the product of two values.
- 語法：

```ptx
mul{.rnd}{.ftz}{.sat}.f32  d, a, b;
mul{.rnd}.f64              d, a, b;

.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：mul.f32 supported on all target architectures. mul.f64 requires sm_13 or higher. Rounding modifiers have the following target requirements: available for all targets for mul.f64, requires sm_13 or higher. for mul.f32, requires sm_20 or higher.
- 範例：

```ptx
mul.ftz.f32 circumf,radius,pi  // a single-precision multiply
```

### 9.7.3.6 fma

- 官方摘要：Fused multiply-add.
- 說明（官方節錄）：Performs a fused multiply-add with no loss of precision in the intermediate product and addition.
- 語法：

```ptx
fma.rnd{.ftz}{.sat}.f32  d, a, b, c;
fma.rnd.f64              d, a, b, c;

.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：fma.f64 introduced in PTX ISA version 1.4. fma.f32 introduced in PTX ISA version 2.0.
- 目標架構：fma.f32 requires sm_20 or higher. fma.f64 requires sm_13 or higher.
- 範例：

```ptx
fma.rn.ftz.f32  w,x,y,z;
@p  fma.rn.f64      d,a,b,c;
```

### 9.7.3.7 mad

- 官方摘要：Multiply two values and add a third value.
- 說明（官方節錄）：Multiplies two values and adds a third, and then writes the resulting value into a destination register.
- 語法：

```ptx
mad{.ftz}{.sat}.f32      d, a, b, c;    // .target sm_1x
mad.rnd{.ftz}{.sat}.f32  d, a, b, c;    // .target sm_20
mad.rnd.f64              d, a, b, c;    // .target sm_13 and higher

.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. In PTX ISA versions 1.4 and later, a rounding modifier is required for mad.f64. Legacy mad.f64 instructions having no rounding modifier will map to mad.rn.f64. In PTX ISA versions 2.0 and later, a rounding modifier is required for mad.f32 for sm_20 and higher targets. Errata mad.f32 requires a rounding modifier for sm_20 and higher targets. However for PTX ISA version 3.0 and earlier, ptxas does not enforce this requirement and mad.f32 silently defaults to mad.
- 目標架構：mad.f32 supported on all target architectures. mad.f64 requires sm_13 or higher. Rounding modifiers have the following target requirements: .rn,.rz,.rm,.rp for mad.f64, requires sm_13 or higher. .rn,.rz,.rm,.rp for mad.f32, requires sm_20 or higher.
- 範例：

```ptx
@p  mad.f32  d,a,b,c;
```

### 9.7.3.8 div

- 官方摘要：Divide one value by another.
- 說明（官方節錄）：Divides a by b, stores result in d.
- 語法：

```ptx
div.approx{.ftz}.f32  d, a, b;  // fast, approximate divide
div.full{.ftz}.f32    d, a, b;  // full-range approximate divide
div.rnd{.ftz}.f32     d, a, b;  // IEEE 754 compliant rounding
div.rnd.f64           d, a, b;  // IEEE 754 compliant rounding

.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：div.f32 and div.f64 introduced in PTX ISA version 1.0. Explicit modifiers .approx, .full, .ftz, and rounding introduced in PTX ISA version 1.4. For PTX ISA version 1.4 and later, one of .approx, .full, or .rnd is required. For PTX ISA versions 1.0 through 1.3, div.f32 defaults to div.approx.ftz.f32, and div.f64 defaults to div.rn.f64.
- 目標架構：div.approx.f32 and div.full.f32 supported on all target architectures. div.rnd.f32 requires sm_20 or higher. div.rn.f64 requires sm_13 or higher, or .target map_f64_to_f32. div.{rz,rm,rp}.f64 requires sm_20 or higher.
- 範例：

```ptx
div.approx.ftz.f32  diam,circum,3.14159;
div.full.ftz.f32    x, y, z;
div.rn.f64          xd, yd, zd;
```

### 9.7.3.9 abs

- 官方摘要：Absolute value.
- 說明（官方節錄）：Take the absolute value of a and store the result in d.
- 語法：

```ptx
abs{.ftz}.f32  d, a;
abs.f64        d, a;
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：abs.f32 supported on all target architectures. abs.f64 requires sm_13 or higher.
- 範例：

```ptx
abs.ftz.f32  x,f0;
```

### 9.7.3.10 neg

- 官方摘要：Arithmetic negate.
- 說明（官方節錄）：Negate the sign of a and store the result in d.
- 語法：

```ptx
neg{.ftz}.f32  d, a;
neg.f64        d, a;
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：neg.f32 supported on all target architectures. neg.f64 requires sm_13 or higher.
- 範例：

```ptx
neg.ftz.f32  x,f0;
```

### 9.7.3.11 min

- 官方摘要：Find the minimum of two values.
- 說明（官方節錄）：Store the minimum of a and b in d. If .NaN modifier is specified, then the result is canonical NaN if either of the inputs is NaN. If .abs modifier is specified, the magnitude of destination operand d is the minimum of absolute values of both the input arguments. If .xorsign modifier is specified, the sign bit of destination d is equal to the XOR of the sign bits of both the in…
- 語法：

```ptx
min{.ftz}{.NaN}{.xorsign.abs}.f32  d, a, b;
min.f64                            d, a, b;
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. min.NaNintroduced in PTX ISA version 7.0. min.xorsign.abs introduced in PTX ISA version 7.2.
- 目標架構：min.f32 supported on all target architectures. min.f64 requires sm_13 or higher. min.NaNrequires sm_80 or higher. min.xorsign.abs requires sm_86 or higher.
- 範例：

```ptx
@p  min.ftz.f32  z,z,x;
    min.f64      a,b,c;
    // fp32 min with .NaN
    min.NaN.f32  f0,f1,f2;
    // fp32 min with .xorsign.abs
    min.xorsign.abs.f32 Rd, Ra, Rb;
```

### 9.7.3.12 max

- 官方摘要：Find the maximum of two values.
- 說明（官方節錄）：Store the maximum of a and b in d. If .NaN modifier is specified, the result is canonical NaN if either of the inputs is NaN. If .abs modifier is specified, the magnitude of destination operand d is the maximum of absolute values of both the input arguments. If .xorsign modifier is specified, the sign bit of destination d is equal to the XOR of the sign bits of both the inputs.…
- 語法：

```ptx
max{.ftz}{.NaN}{.xorsign.abs}.f32  d, a, b;
max.f64                            d, a, b;
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. max.NaNintroduced in PTX ISA version 7.0. max.xorsign.abs introduced in PTX ISA version 7.2.
- 目標架構：max.f32 supported on all target architectures. max.f64 requires sm_13 or higher. max.NaNrequires sm_80 or higher. max.xorsign.abs requires sm_86 or higher.
- 範例：

```ptx
max.ftz.f32  f0,f1,f2;
max.f64      a,b,c;
// fp32 max with .NaN
max.NaN.f32  f0,f1,f2;
// fp32 max with .xorsign.abs
max.xorsign.abs.f32 Rd, Ra, Rb;
```

### 9.7.3.13 rcp

- 官方摘要：Take the reciprocal of a value.
- 說明（官方節錄）：Compute 1/a, store result in d.
- 語法：

```ptx
rcp.approx{.ftz}.f32  d, a;  // fast, approximate reciprocal
rcp.rnd{.ftz}.f32     d, a;  // IEEE 754 compliant rounding
rcp.rnd.f64           d, a;  // IEEE 754 compliant rounding

.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：rcp.f32 and rcp.f64 introduced in PTX ISA version 1.0. rcp.rn.f64 and explicit modifiers .approx and .ftz were introduced in PTX ISA version 1.4. General rounding modifiers were added in PTX ISA version 2.0. For PTX ISA version 1.4 and later, one of .approx or .rnd is required. For PTX ISA versions 1.0 through 1.3, rcp.f32 defaults to rcp.approx.ftz.f32, and rcp.f64 defaults to rcp.rn.f64.
- 目標架構：rcp.approx.f32 supported on all target architectures. rcp.rnd.f32 requires sm_20 or higher. rcp.rn.f64 requires sm_13 or higher, or .target map_f64_to_f32. rcp.{rz,rm,rp}.f64 requires sm_20 or higher.
- 範例：

```ptx
rcp.approx.ftz.f32  ri,r;
rcp.rn.ftz.f32      xi,x;
rcp.rn.f64          xi,x;
```

### 9.7.3.14 rcp.approx.ftz.f64

- 官方摘要：Compute a fast, gross approximation to the reciprocal of a value.
- 說明（官方節錄）：Compute a fast, gross approximation to the reciprocal as follows: extract the most-significant 32 bits of .f64 operand a in 1.11.20 IEEE floating-point format (i.e., ignore the least-significant 32 bits of a), compute an approximate .f64 reciprocal of this value using the most-significant 20 bits of the mantissa of operand a, place the resulting 32-bits in 1.11.20 IEEE floating…
- 語法：

```ptx
rcp.approx.ftz.f64  d, a;
```

- PTX ISA 版本：rcp.approx.ftz.f64 introduced in PTX ISA version 2.1.
- 目標架構：rcp.approx.ftz.f64 requires sm_20 or higher.
- 範例：

```ptx
rcp.ftz.f64  xi,x;
```

### 9.7.3.15 sqrt

- 官方摘要：Take the square root of a value.
- 說明（官方節錄）：Compute sqrt(a) and store the result in d.
- 語法：

```ptx
sqrt.approx{.ftz}.f32  d, a; // fast, approximate square root
sqrt.rnd{.ftz}.f32     d, a; // IEEE 754 compliant rounding
sqrt.rnd.f64           d, a; // IEEE 754 compliant rounding

.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：sqrt.f32 and sqrt.f64 introduced in PTX ISA version 1.0. sqrt.rn.f64 and explicit modifiers .approx and .ftz were introduced in PTX ISA version 1.4. General rounding modifiers were added in PTX ISA version 2.0. For PTX ISA version 1.4 and later, one of .approx or .rnd is required. For PTX ISA versions 1.0 through 1.3, sqrt.f32 defaults to sqrt.approx.ftz.f32, and sqrt.f64 defaults to sqrt.rn.f64.
- 目標架構：sqrt.approx.f32 supported on all target architectures. sqrt.rnd.f32 requires sm_20 or higher. sqrt.rn.f64 requires sm_13 or higher, or .target map_f64_to_f32. sqrt.{rz,rm,rp}.f64 requires sm_20 or higher.
- 範例：

```ptx
sqrt.approx.ftz.f32  r,x;
sqrt.rn.ftz.f32      r,x;
sqrt.rn.f64          r,x;
```

### 9.7.3.16 rsqrt

- 官方摘要：Take the reciprocal of the square root of a value.
- 說明（官方節錄）：Compute 1/sqrt(a) and store the result in d.
- 語法：

```ptx
rsqrt.approx{.ftz}.f32  d, a;
rsqrt.approx.f64        d, a;
```

- PTX ISA 版本：rsqrt.f32 and rsqrt.f64 were introduced in PTX ISA version 1.0. Explicit modifiers .approx and .ftz were introduced in PTX ISA version 1.4. For PTX ISA version 1.4 and later, the .approx modifier is required. For PTX ISA versions 1.0 through 1.3, rsqrt.f32 defaults to rsqrt.approx.ftz.f32, and rsqrt.f64 defaults to rsqrt.approx.f64.
- 目標架構：rsqrt.f32 supported on all target architectures. rsqrt.f64 requires sm_13 or higher.
- 範例：

```ptx
rsqrt.approx.ftz.f32  isr, x;
rsqrt.approx.f64      ISR, X;
```

### 9.7.3.17 rsqrt.approx.ftz.f64

- 官方摘要：Compute an approximation of the square root reciprocal of a value.
- 說明（官方節錄）：Compute a double-precision (.f64) approximation of the square root reciprocal of a value. The least significant 32 bits of the double-precision (.f64) destination d are all zeros.
- 語法：

```ptx
rsqrt.approx.ftz.f64 d, a;
```

- PTX ISA 版本：rsqrt.approx.ftz.f64 introduced in PTX ISA version 4.0.
- 目標架構：rsqrt.approx.ftz.f64 requires sm_20 or higher.
- 範例：

```ptx
rsqrt.approx.ftz.f64 xi,x;
```

### 9.7.3.18 sin

- 官方摘要：Find the sine of a value.
- 說明（官方節錄）：Find the sine of the angle a (in radians).
- 語法：

```ptx
sin.approx{.ftz}.f32  d, a;
```

- PTX ISA 版本：sin.f32 introduced in PTX ISA version 1.0. Explicit modifiers .approx and .ftz introduced in PTX ISA version 1.4. For PTX ISA version 1.4 and later, the .approx modifier is required. For PTX ISA versions 1.0 through 1.3, sin.f32 defaults to sin.approx.ftz.f32.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
sin.approx.ftz.f32  sa, a;
```

### 9.7.3.19 cos

- 官方摘要：Find the cosine of a value.
- 說明（官方節錄）：Find the cosine of the angle a (in radians).
- 語法：

```ptx
cos.approx{.ftz}.f32  d, a;
```

- PTX ISA 版本：cos.f32 introduced in PTX ISA version 1.0. Explicit modifiers .approx and .ftz introduced in PTX ISA version 1.4. For PTX ISA version 1.4 and later, the .approx modifier is required. For PTX ISA versions 1.0 through 1.3, cos.f32 defaults to cos.approx.ftz.f32.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
cos.approx.ftz.f32  ca, a;
```

### 9.7.3.20 lg2

- 官方摘要：Find the base-2 logarithm of a value.
- 說明（官方節錄）：Determine the log2 of a.
- 語法：

```ptx
lg2.approx{.ftz}.f32  d, a;
```

- PTX ISA 版本：lg2.f32 introduced in PTX ISA version 1.0. Explicit modifiers .approx and .ftz introduced in PTX ISA version 1.4. For PTX ISA version 1.4 and later, the .approx modifier is required. For PTX ISA versions 1.0 through 1.3, lg2.f32 defaults to lg2.approx.ftz.f32.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
lg2.approx.ftz.f32  la, a;
```

### 9.7.3.21 ex2

- 官方摘要：Find the base-2 exponential of a value.
- 說明（官方節錄）：Raise 2 to the power a.
- 語法：

```ptx
ex2.approx{.ftz}.f32  d, a;
```

- PTX ISA 版本：ex2.f32 introduced in PTX ISA version 1.0. Explicit modifiers .approx and .ftz introduced in PTX ISA version 1.4. For PTX ISA version 1.4 and later, the .approx modifier is required. For PTX ISA versions 1.0 through 1.3, ex2.f32 defaults to ex2.approx.ftz.f32.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
ex2.approx.ftz.f32  xa, a;
```

### 9.7.3.22 tanh

- 官方摘要：Find the hyperbolic tangent of a value (in radians)
- 說明（官方節錄）：Take hyperbolic tangent value of a. The operands d and a are of type .f32.
- 語法：

```ptx
tanh.approx.f32 d, a;
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0.
- 目標架構：Requires sm_75 or higher.
- 範例：

```ptx
tanh.approx.f32 sa, a;
```

