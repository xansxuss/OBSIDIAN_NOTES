---
title: PTX ISA Ch09.7.10 - Surface 指令
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: suld、sust、sured、suq：surface 讀、寫、reduction 與查詢。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - surface
---

# 9.7.10 Surface Instructions

> 官方章節：9.7.10. Surface Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`suld`、`sust`、`sured`、`suq`：surface 讀、寫、reduction 與查詢。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.10.1 suld\|suld]] | Load from surface memory using a surface coordinate vector. The instruction loads data from the surface named by operand a at coordinates gi |
| [[#9.7.10.2 sust\|sust]] | Store to surface memory using a surface coordinate vector. The instruction stores data from operand c to the surface named by operand a at c |
| [[#9.7.10.3 sured\|sured]] | Reduction to surface memory using a surface coordinate vector. The instruction performs a reduction operation with data from operand c to th |
| [[#9.7.10.4 suq\|suq]] | Query a surface attribute. |

## 指令詳細

### 9.7.10.1 suld

- 官方摘要：Load from surface memory.
- 說明（官方節錄）：suld.b.{1d,2d,3d} Load from surface memory using a surface coordinate vector. The instruction loads data from the surface named by operand a at coordinates given by operand b into destination d. Operand a is a .surfref variable or .u64 register. Operand b is a scalar or singleton tuple for 1d surfaces; is a two-element vector for 2d surfaces; and is a four-element vector for 3d…
- 語法：

```ptx
suld.b.geom{.cop}.vec.dtype.clamp  d, [a, b];  // unformatted

.geom  = { .1d, .2d, .3d, .a1d, .a2d };
.cop   = { .ca, .cg, .cs, .cv };               // cache operation
.vec   = { none, .v2, .v4 };
.dtype = { .b8 , .b16, .b32, .b64 };
.clamp = { .trap, .clamp, .zero };
```

- PTX ISA 版本：suld.b.trap introduced in PTX ISA version 1.5. Additional clamp modifiers and cache operations introduced in PTX ISA version 2.0. suld.b.3d andsuld.b.{a1d,a2d} introduced in PTX ISA version 3.0. Indirect surface access introduced in PTX ISA version 3.1.
- 目標架構：suld.b supported on all target architectures. sm_1x targets support only the .trap clamping modifier. suld.3d andsuld.{a1d,a2d} require sm_20 or higher. Indirect surface access requires sm_20 or higher. Cache operations require sm_20 or higher.
- 範例：

```ptx
suld.b.1d.v4.b32.trap  {s1,s2,s3,s4}, [surf_B, {x}];
suld.b.3d.v2.b64.trap  {r1,r2}, [surf_A, {x,y,z,w}];
suld.b.a1d.v2.b32      {r0,r1}, [surf_C, {idx,x}];
suld.b.a2d.b32         r0, [surf_D, {idx,x,y,z}];  // z ignored
```

### 9.7.10.2 sust

- 官方摘要：Store to surface memory.
- 說明（官方節錄）：sust.{1d,2d,3d} Store to surface memory using a surface coordinate vector. The instruction stores data from operand c to the surface named by operand a at coordinates given by operand b. Operand a is a .surfref variable or .u64 register. Operand b is a scalar or singleton tuple for 1d surfaces; is a two-element vector for 2d surfaces; and is a four-element vector for 3d surface…
- 語法：

```ptx
sust.b.{1d,2d,3d}{.cop}.vec.ctype.clamp  [a, b], c;  // unformatted
sust.p.{1d,2d,3d}.vec.b32.clamp          [a, b], c;  // formatted

sust.b.{a1d,a2d}{.cop}.vec.ctype.clamp   [a, b], c;  // unformatted

.cop   = { .wb, .cg, .cs, .wt };                     // cache operation
.vec   = { none, .v2, .v4 };
.ctype = { .b8 , .b16, .b32, .b64 };
.clamp = { .trap, .clamp, .zero };
```

- PTX ISA 版本：sust.b.trap introduced in PTX ISA version 1.5.  sust.p, additional clamp modifiers, and cache operations introduced in PTX ISA version 2.0. sust.b.3d and sust.b.{a1d,a2d} introduced in PTX ISA version 3.0. Indirect surface access introduced in PTX ISA version 3.1.
- 目標架構：sust.b supported on all target architectures. sm_1x targets support only the .trap clamping modifier. sust.3d and sust.{a1d,a2d} require sm_20 or higher. sust.p requires sm_20 or higher. Indirect surface access requires sm_20 or higher. Cache operations require sm_20 or higher.
- 範例：

```ptx
sust.p.1d.v4.b32.trap  [surf_B, {x}], {f1,f2,f3,f4};
sust.b.3d.v2.b64.trap  [surf_A, {x,y,z,w}], {r1,r2};
sust.b.a1d.v2.b64      [surf_C, {idx,x}], {r1,r2};
sust.b.a2d.b32         [surf_D, {idx,x,y,z}], r0;  // z ignored
```

### 9.7.10.3 sured

- 官方摘要：Reduce surface memory.
- 說明（官方節錄）：Reduction to surface memory using a surface coordinate vector. The instruction performs a reduction operation with data from operand c to the surface named by operand a at coordinates given by operand b. Operand a is a .surfref variable or .u64 register. Operand b is a scalar or singleton tuple for 1d surfaces; is a two-element vector for 2d surfaces; and is a four-element vect…
- 語法：

```ptx
sured.b.op.geom.ctype.clamp  [a,b],c; // byte addressing
sured.p.op.geom.ctype.clamp  [a,b],c; // sample addressing

.op    = { .add, .min, .max, .and, .or };
.geom  = { .1d, .2d, .3d };
.ctype = { .u32, .u64, .s32, .b32, .s64 };  // for sured.b
.ctype = { .b32, .b64 };                    // for sured.p
.clamp = { .trap, .clamp, .zero };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0. Indirect surface access introduced in PTX ISA version 3.1. .u64/.s64/.b64 types with .min/.max operations introduced in PTX ISA version 8.1.
- 目標架構：sured requires sm_20 or higher. Indirect surface access requires sm_20 or higher. .u64/.s64/.b64 types with .min/.max operations requires sm_50 or higher.
- 範例：

```ptx
sured.b.add.2d.u32.trap  [surf_A, {x,y}], r1;
sured.p.min.1d.u32.trap  [surf_B, {x}], r1;
sured.b.max.1d.u64.trap  [surf_C, {x}], r1;
sured.p.min.1d.b64.trap  [surf_D, {x}], r1;
```

### 9.7.10.4 suq

- 官方摘要：Query a surface attribute.
- 說明（官方節錄）：Query an attribute of a surface. Operand a is a .surfref variable or a .u64 register. Indirect surface access Beginning with PTX ISA version 3.1, indirect surface access is supported for target architecture sm_20 or higher. In indirect access, operand a is a .u64 register holding the address of a .surfref variable.
- 語法：

```ptx
suq.query.b32   d, [a];

.query = { .width, .height, .depth,
           .channel_data_type, .channel_order,
           .array_size, .memory_layout };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.5. Channel data type and channel order queries added in PTX ISA version 2.1. Indirect surface access introduced in PTX ISA version 3.1. The .array_size query was added in PTX ISA version 4.1. The .memory_layout query was added in PTX ISA version 4.2.
- 目標架構：Supported on all target architectures. Indirect surface access requires sm_20 or higher.
- 範例：

```ptx
suq.width.b32       %r1, [surf_A];
```

