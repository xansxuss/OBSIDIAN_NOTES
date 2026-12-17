---
title: PTX ISA Ch09.7.1 - 整數算術
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: 整數運算：加減乘除、24 位元乘法、絕對差總和、位元計數（popc/clz/bfind）、位元欄位擷取／插入（bfe/bfi）、點積（dp4a/dp2a）等。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - integer
  - arithmetic
---

# 9.7.1 Integer Arithmetic Instructions

> 官方章節：9.7.1. Integer Arithmetic Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

整數運算：加減乘除、24 位元乘法、絕對差總和、位元計數（popc/clz/bfind）、位元欄位擷取／插入（bfe/bfi）、點積（dp4a/dp2a）等。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.1.1 add\|add]] | Performs addition and writes the resulting value into a destination register. |
| [[#9.7.1.2 sub\|sub]] | Subtract one value from another. |
| [[#9.7.1.3 mul\|mul]] | Compute the product of two values. |
| [[#9.7.1.4 mad\|mad]] | Multiply two values, optionally extract the high or low half of the intermediate result, and add a third value. |
| [[#9.7.1.5 mul24\|mul24]] | Multiply two 24-bit integer values. |
| [[#9.7.1.6 mad24\|mad24]] | Multiply two 24-bit integer values and add a third value. |
| [[#9.7.1.7 sad\|sad]] | Sum of absolute differences. |
| [[#9.7.1.8 div\|div]] | Divide one value by another. |
| [[#9.7.1.9 rem\|rem]] | The remainder of integer division. |
| [[#9.7.1.10 abs\|abs]] | Take the absolute value of a and store it in d. |
| [[#9.7.1.11 neg\|neg]] | Negate the sign of a and store the result in d. |
| [[#9.7.1.12 min\|min]] | Find the minimum of two values. |
| [[#9.7.1.13 max\|max]] | Find the maximum of two values. |
| [[#9.7.1.14 popc\|popc]] | Count the number of one bits in a and place the resulting population count in 32-bit destination register d. Operand a has the instruction t |
| [[#9.7.1.15 clz\|clz]] | Count the number of leading zeros in a starting with the most-significant bit and place the result in 32-bit destination register d. Operand |
| [[#9.7.1.16 bfind\|bfind]] | Find most significant non-sign bit. |
| [[#9.7.1.17 fns\|fns]] | Given a 32-bit value mask and an integer value base (between 0 and 31), find the n-th (given by offset) set bit in mask from the base bit, a |
| [[#9.7.1.18 brev\|brev]] | Perform bitwise reversal of input. |
| [[#9.7.1.19 bfe\|bfe]] | Extract bit field from a and place the zero or sign-extended result in d. Source b gives the bit field starting bit position, and source c g |
| [[#9.7.1.20 bfi\|bfi]] | Align and insert a bit field from a into b, and place the result in f. Source c gives the starting bit position for the insertion, and sourc |
| [[#9.7.1.21 szext\|szext]] | Sign-extend or Zero-extend. |
| [[#9.7.1.22 bmsk\|bmsk]] | Generates a 32-bit mask starting from the bit position specified in operand a, and of the width specified in operand b. The generated bitmas |
| [[#9.7.1.23 dp4a\|dp4a]] | Four-way byte dot product-accumulate. |
| [[#9.7.1.24 dp2a\|dp2a]] | Two-way dot product-accumulate. |

## 指令詳細

### 9.7.1.1 add

- 官方摘要：Add two values.
- 說明（官方節錄）：Performs addition and writes the resulting value into a destination register. For .u16x2, .s16x2 instruction types, forms input vectors by half word values from source operands. Half-word operands are then added in parallel to produce .u16x2, .s16x2 result in destination. Operands d, a and b have type .type. For instruction types .u16x2, .s16x2, operands d, a and b have type .b…
- 語法：

```ptx
add.type       d, a, b;
add{.sat}.s32  d, a, b;     // .sat applies only to .s32

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64,
          .u16x2, .s16x2 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. add.u16x2 and add.s16x2 introduced in PTX ISA version 8.0.
- 目標架構：Supported on all target architectures. add.u16x2 and add.s16x2 require sm_90 or higher.
- 範例：

```ptx
@p  add.u32     x,y,z;
    add.sat.s32 c,c,1;
    add.u16x2   u,v,w;
```

### 9.7.1.2 sub

- 官方摘要：Subtract one value from another.
- 說明（官方節錄）：Performs subtraction and writes the resulting value into a destination register.
- 語法：

```ptx
sub.type       d, a, b;
sub{.sat}.s32  d, a, b;     // .sat applies only to .s32

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
sub.s32 c,a,b;
```

### 9.7.1.3 mul

- 官方摘要：Multiply two values.
- 說明（官方節錄）：Compute the product of two values.
- 語法：

```ptx
mul.mode.type  d, a, b;

.mode = { .hi, .lo, .wide };
.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mul.wide.s16 fa,fxs,fys;   // 16*16 bits yields 32 bits
mul.lo.s16 fa,fxs,fys;     // 16*16 bits, save only the low 16 bits
mul.wide.s32 z,x,y;        // 32*32 bits, creates 64 bit result
```

### 9.7.1.4 mad

- 官方摘要：Multiply two values, optionally extract the high or low half of the intermediate result, and add a third value.
- 說明（官方節錄）：Multiplies two values, optionally extracts the high or low half of the intermediate result, and adds a third value. Writes the result into a destination register.
- 語法：

```ptx
mad.mode.type  d, a, b, c;
mad.hi.sat.s32 d, a, b, c;

.mode = { .hi, .lo, .wide };
.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
@p  mad.lo.s32 d,a,b,c;
    mad.lo.s32 r,p,q,r;
```

### 9.7.1.5 mul24

- 官方摘要：Multiply two 24-bit integer values.
- 說明（官方節錄）：Compute the product of two 24-bit integer values held in 32-bit source registers, and return either the high or low 32-bits of the 48-bit result.
- 語法：

```ptx
mul24.mode.type  d, a, b;

.mode = { .hi, .lo };
.type = { .u32, .s32 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mul24.lo.s32 d,a,b;   // low 32-bits of 24x24-bit signed multiply.
```

### 9.7.1.6 mad24

- 官方摘要：Multiply two 24-bit integer values and add a third value.
- 說明（官方節錄）：Compute the product of two 24-bit integer values held in 32-bit source registers, and add a third, 32-bit value to either the high or low 32-bits of the 48-bit result. Return either the high or low 32-bits of the 48-bit result.
- 語法：

```ptx
mad24.mode.type  d, a, b, c;
mad24.hi.sat.s32 d, a, b, c;

.mode = { .hi, .lo };
.type = { .u32, .s32 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
mad24.lo.s32 d,a,b,c;   // low 32-bits of 24x24-bit signed multiply.
```

### 9.7.1.7 sad

- 官方摘要：Sum of absolute differences.
- 說明（官方節錄）：Adds the absolute value of a-b to c and writes the resulting value into d.
- 語法：

```ptx
sad.type  d, a, b, c;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
sad.s32  d,a,b,c;
sad.u32  d,a,b,d;  // running sum
```

### 9.7.1.8 div

- 官方摘要：Divide one value by another.
- 說明（官方節錄）：Divides a by b, stores result in d.
- 語法：

```ptx
div.type  d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
div.s32  b,n,i;
```

### 9.7.1.9 rem

- 官方摘要：The remainder of integer division.
- 說明（官方節錄）：Divides a by b, store the remainder in d.
- 語法：

```ptx
rem.type  d, a, b;

.type = { .u16, .u32, .u64,
          .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
rem.s32  x,x,8;    // x = x%8;
```

### 9.7.1.10 abs

- 官方摘要：Absolute value.
- 說明（官方節錄）：Take the absolute value of a and store it in d.
- 語法：

```ptx
abs.type  d, a;

.type = { .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
abs.s32  r0,a;
```

### 9.7.1.11 neg

- 官方摘要：Arithmetic negate.
- 說明（官方節錄）：Negate the sign of a and store the result in d.
- 語法：

```ptx
neg.type  d, a;

.type = { .s16, .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
neg.s32  r0,a;
```

### 9.7.1.12 min

- 官方摘要：Find the minimum of two values.
- 說明（官方節錄）：Store the minimum of a and b in d. For .u16x2, .s16x2 instruction types, forms input vectors by half word values from source operands. Half-word operands are then processed in parallel to produce .u16x2, .s16x2 result in destination. Operands d, a and b have the same type as the instruction type. For instruction types .u16x2, .s16x2, operands d, a and b have type .b32.
- 語法：

```ptx
min.atype         d, a, b;
min{.relu}.btype  d, a, b;

.atype = { .u16, .u32, .u64,
           .u16x2, .s16, .s64 };
.btype = { .s16x2, .s32 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. min.u16x2, min{.relu}.s16x2 and min.relu.s32 introduced in PTX ISA version 8.0.
- 目標架構：Supported on all target architectures. min.u16x2, min{.relu}.s16x2 and min.relu.s32 require sm_90 or higher.
- 範例：

```ptx
min.s32  r0,a,b;
@p  min.u16  h,i,j;
    min.s16x2.relu u,v,w;
```

### 9.7.1.13 max

- 官方摘要：Find the maximum of two values.
- 說明（官方節錄）：Store the maximum of a and b in d. For .u16x2, .s16x2 instruction types, forms input vectors by half word values from source operands. Half-word operands are then processed in parallel to produce .u16x2, .s16x2 result in destination. Operands d, a and b have the same type as the instruction type. For instruction types .u16x2, .s16x2, operands d, a and b have type .b32.
- 語法：

```ptx
max.atype         d, a, b;
max{.relu}.btype  d, a, b;

.atype = { .u16, .u32, .u64,
           .u16x2, .s16, .s64 };
.btype = { .s16x2, .s32 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. max.u16x2, max{.relu}.s16x2 and max.relu.s32 introduced in PTX ISA version 8.0.
- 目標架構：Supported on all target architectures. max.u16x2, max{.relu}.s16x2 and max.relu.s32 require sm_90 or higher.
- 範例：

```ptx
max.u32  d,a,b;
max.s32  q,q,0;
max.relu.s16x2 t,t,u;
```

### 9.7.1.14 popc

- 官方摘要：Population count.
- 說明（官方節錄）：Count the number of one bits in a and place the resulting population count in 32-bit destination register d. Operand a has the instruction type and destination d has type .u32.
- 語法：

```ptx
popc.type  d, a;

.type = { .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：popc requires sm_20 or higher.
- 範例：

```ptx
popc.b32  d, a;
popc.b64  cnt, X;  // cnt is .u32
```

### 9.7.1.15 clz

- 官方摘要：Count leading zeros.
- 說明（官方節錄）：Count the number of leading zeros in a starting with the most-significant bit and place the result in 32-bit destination register d. Operand a has the instruction type, and destination d has type .u32. For .b32 type, the number of leading zeros is between 0 and 32, inclusively. For.b64 type, the number of leading zeros is between 0 and 64, inclusively.
- 語法：

```ptx
clz.type  d, a;

.type = { .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：clz requires sm_20 or higher.
- 範例：

```ptx
clz.b32  d, a;
clz.b64  cnt, X;  // cnt is .u32
```

### 9.7.1.16 bfind

- 官方摘要：Find most significant non-sign bit.
- 說明（官方節錄）：Find the bit position of the most significant non-sign bit in a and place the result in d. Operand a has the instruction type, and destination d has type .u32. For unsigned integers, bfind returns the bit position of the most significant 1. For signed integers, bfind returns the bit position of the most significant 0 for negative inputs and the most significant 1 for non-negati…
- 語法：

```ptx
bfind.type           d, a;
bfind.shiftamt.type  d, a;

.type = { .u32, .u64,
          .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：bfind requires sm_20 or higher.
- 範例：

```ptx
bfind.u32  d, a;
bfind.shiftamt.s64  cnt, X;  // cnt is .u32
```

### 9.7.1.17 fns

- 官方摘要：Find the n-th set bit
- 說明（官方節錄）：Given a 32-bit value mask and an integer value base (between 0 and 31), find the n-th (given by offset) set bit in mask from the base bit, and store the bit position in d. If not found, store 0xffffffff in d. Operand mask has a 32-bit type. Operand base has .b32, .u32 or .s32 type. Operand offset has .s32 type. Destination d has type .b32. Operand base must be <= 31, otherwise …
- 語法：

```ptx
fns.b32 d, mask, base, offset;
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0.
- 目標架構：fns requires sm_30 or higher.
- 範例：

```ptx
fns.b32 d, 0xaaaaaaaa, 3, 1;   // d = 3
fns.b32 d, 0xaaaaaaaa, 3, -1;  // d = 3
fns.b32 d, 0xaaaaaaaa, 2, 1;   // d = 3
fns.b32 d, 0xaaaaaaaa, 2, -1;  // d = 1
```

### 9.7.1.18 brev

- 官方摘要：Bit reverse.
- 說明（官方節錄）：Perform bitwise reversal of input.
- 語法：

```ptx
brev.type  d, a;

.type = { .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：brev requires sm_20 or higher.
- 範例：

```ptx
brev.b32  d, a;
```

### 9.7.1.19 bfe

- 官方摘要：Bit Field Extract.
- 說明（官方節錄）：Extract bit field from a and place the zero or sign-extended result in d. Source b gives the bit field starting bit position, and source c gives the bit field length in bits. Operands a and d have the same type as the instruction type. Operands b and c are type .u32, but are restricted to the 8-bit value range 0..255. The sign bit of the extracted field is defined as: zero msb …
- 語法：

```ptx
bfe.type  d, a, b, c;

.type = { .u32, .u64,
          .s32, .s64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：bfe requires sm_20 or higher.
- 範例：

```ptx
bfe.b32  d,a,start,len;
```

### 9.7.1.20 bfi

- 官方摘要：Bit Field Insert.
- 說明（官方節錄）：Align and insert a bit field from a into b, and place the result in f. Source c gives the starting bit position for the insertion, and source d gives the bit field length in bits. Operands a, b, and f have the same type as the instruction type. Operands c and d are type .u32, but are restricted to the 8-bit value range 0..255. If the bit field length is zero, the result is b. I…
- 語法：

```ptx
bfi.type  f, a, b, c, d;

.type = { .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：bfi requires sm_20 or higher.
- 範例：

```ptx
bfi.b32  d,a,b,start,len;
```

### 9.7.1.21 szext

- 官方摘要：Sign-extend or Zero-extend.
- 說明（官方節錄）：Sign-extends or zero-extends an N-bit value from operand a where N is specified in operand b. The resulting value is stored in the destination operand d. For the .s32 instruction type, the value in a is treated as an N-bit signed value and the most significant bit of this N-bit value is replicated up to bit 31. For the .u32 instruction type, the value in a is treated as an N-bi…
- 語法：

```ptx
szext.mode.type  d, a, b;

.mode = { .clamp, .wrap };
.type = { .u32, .s32 };
```

- PTX ISA 版本：Introduced in PTX ISA version 7.6.
- 目標架構：szext requires sm_70 or higher.
- 範例：

```ptx
szext.clamp.s32 rd, ra, rb;
szext.wrap.u32  rd, 0xffffffff, 0; // Result is 0.
```

### 9.7.1.22 bmsk

- 官方摘要：Bit Field Mask.
- 說明（官方節錄）：Generates a 32-bit mask starting from the bit position specified in operand a, and of the width specified in operand b. The generated bitmask is stored in the destination operand d. The resulting bitmask is 0 in the following cases: When the value of a is 32 or higher and .mode is .clamp. When either the specified value of b or the wrapped value of b (when .mode is specified as…
- 語法：

```ptx
bmsk.mode.b32  d, a, b;

.mode = { .clamp, .wrap };
```

- PTX ISA 版本：Introduced in PTX ISA version 7.6.
- 目標架構：bmsk requires sm_70 or higher.
- 範例：

```ptx
bmsk.clamp.b32  rd, ra, rb;
bmsk.wrap.b32   rd, 1, 2; // Creates a bitmask of 0x00000006.
```

### 9.7.1.23 dp4a

- 官方摘要：Four-way byte dot product-accumulate.
- 說明（官方節錄）：Four-way byte dot product which is accumulated in 32-bit result. Operand a and b are 32-bit inputs which hold 4 byte inputs in packed form for dot product. Operand c has type .u32 if both .atype and .btype are .u32 else operand c has type .s32.
- 語法：

```ptx
dp4a.atype.btype  d, a, b, c;

.atype = .btype = { .u32, .s32 };
```

- PTX ISA 版本：Introduced in PTX ISA version 5.0.
- 目標架構：Requires sm_61 or higher.
- 範例：

```ptx
dp4a.u32.u32           d0, a0, b0, c0;
dp4a.u32.s32           d1, a1, b1, c1;
```

### 9.7.1.24 dp2a

- 官方摘要：Two-way dot product-accumulate.
- 說明（官方節錄）：Two-way 16-bit to 8-bit dot product which is accumulated in 32-bit result. Operand a and b are 32-bit inputs. Operand a holds two 16-bits inputs in packed form and operand b holds 4 byte inputs in packed form for dot product. Depending on the .mode specified, either lower half or upper half of operand b will be used for dot product. Operand c has type .u32 if both .atype and .b…
- 語法：

```ptx
dp2a.mode.atype.btype  d, a, b, c;

.atype = .btype = { .u32, .s32 };
.mode = { .lo, .hi };
```

- PTX ISA 版本：Introduced in PTX ISA version 5.0.
- 目標架構：Requires sm_61 or higher.
- 範例：

```ptx
dp2a.lo.u32.u32           d0, a0, b0, c0;
dp2a.hi.u32.s32           d1, a1, b1, c1;
```

