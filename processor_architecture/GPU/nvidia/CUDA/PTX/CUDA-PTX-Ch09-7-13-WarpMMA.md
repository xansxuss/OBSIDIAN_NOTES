---
title: PTX ISA Ch09.7.13 - Warp 層級矩陣乘加
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: wmma.*（load/store/mma）、mma、ldmatrix、stmatrix、movmatrix：以 Tensor Core 做 warp 範圍的矩陣乘加，含 fragment 佈局。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - tensor-core
  - mma
  - wmma
---

# 9.7.13 Warp Level Matrix Multiply-Accumulate Instructions

> 官方章節：9.7.13. Warp Level Matrix Multiply-Accumulate Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`wmma.*`（load/store/mma）、`mma`、`ldmatrix`、`stmatrix`、`movmatrix`：以 Tensor Core 做 warp 範圍的矩陣乘加，含 fragment 佈局。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.13.3.3 wmma.load\|wmma.load]] | Collectively load a matrix from memory for WMMA |
| [[#9.7.13.3.4 wmma.store\|wmma.store]] | Collectively store a matrix into memory for WMMA |
| [[#9.7.13.3.5 wmma.mma\|wmma.mma]] | Perform a single matrix multiply-and-accumulate operation across a warp |
| [[#9.7.13.4.14 mma\|mma]] | Perform matrix multiply-and-accumulate operation |
| [[#9.7.13.4.15 ldmatrix\|ldmatrix]] | Collectively load one or more matrices from shared memory for mma instruction |
| [[#9.7.13.4.16 stmatrix\|stmatrix]] | Collectively store one or more matrices to shared memory. |
| [[#9.7.13.4.17 movmatrix\|movmatrix]] | Transpose a matrix in registers across the warp. |
| [[#9.7.13.5.3 mma.sp/mma.sp::ordered_metadata\|mma.sp/mma.sp::ordered_metadata]] | mma.sp/mma.sp::ordered_metadata |

## 指令詳細

### 9.7.13.1 Matrix Shape

> 概念說明（官方節錄）：The matrix multiply and accumulate operations support a limited set of shapes for the operand matrices A, B and C. The shapes of all three matrix operands are collectively described by the tuple MxNxK, where A is an MxK matrix, B is a KxN matrix, while C and D are MxN matrices. The following matrix shapes are supported for the specified types:

### 9.7.13.2 Matrix Data-types

> 概念說明（官方節錄）：The matrix multiply and accumulate operation is supported separately on integer, floating-point, sub-byte integer and single bit data-types. All operands must contain the same basic type kind, i.e., integer or floating-point. For floating-point matrix multiply and accumulate operation, different matrix operands may have different precision, as described later.

### 9.7.13.3 Matrix multiply-accumulate operation using wmma instructions

> 概念說明（官方節錄）：This section describes warp level wmma.load, wmma.mma and wmma.store instructions and the organization of various matrices invovled in these instruction.

#### 9.7.13.3.1 Matrix Fragments for WMMA

> 概念說明（官方節錄）：Each thread in the warp holds a fragment of the matrix. The distribution of fragments loaded by the threads in a warp is unspecified and is target architecture dependent, and hence the identity of the fragment within the matrix is also unspecified and is target architecture dependent. The fragment returned by a wmma operation can be used as an operand for another wmma operation if the shape, layout and element type of the underlying matrix matches. Since fragment layout is architecture dependent

#### 9.7.13.3.2 Matrix Storage for WMMA

> 概念說明（官方節錄）：Each matrix can be stored in memory with a row-major or column-major layout. In a row-major format, consecutive elements of each row are stored in contiguous memory locations, and the row is called the leading dimension of the matrix. In a column-major format, consecutive elements of each column are stored in contiguous memory locations and the column is called the leading dimension of the matrix. Consecutive instances of the leading dimension (rows or columns) need not be stored contiguously in

#### 9.7.13.3.3 wmma.load

- 官方摘要：Collectively load a matrix from memory for WMMA
- 說明（官方節錄）：Collectively load a matrix across all threads in a warp from the location indicated by address operand p in the specified state space into destination register r. If no state space is given, perform the memory accesses using Generic Addressing. wmma.load operation may be used only with .global and .shared spaces and with generic addressing, where the address points to .global o…
- 語法：

```ptx
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride};
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride};
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride};

.layout = {.row, .col};
.shape  = {.m16n16k16, .m8n32k16, .m32n8k16};
.ss     = {.global, .shared{::cta}};
.atype  = {.f16, .s8, .u8};
.btype  = {.f16, .s8, .u8};
.ctype  = {.f16, .f32, .s32};
```

```ptx
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.layout = {.row, .col};
.shape  = {.m16n16k16, .m8n32k16, .m32n8k16};
.ss     = {.global, .shared{::cta}};
.atype  = {.bf16 };
.btype  = {.bf16 };
.ctype  = {.f32 };
```

```ptx
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.layout = {.row, .col};
.shape  = {.m16n16k8 };
.ss     = {.global, .shared{::cta}};
.atype  = {.tf32 };
.btype  = {.tf32 };
.ctype  = {.f32 };
```

```ptx
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.layout = {.row, .col};
.shape  = {.m8n8k4 };
.ss     = {.global, .shared{::cta}};
.atype  = {.f64 };
.btype  = {.f64 };
.ctype  = {.f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0. .m8n32k16 and .m32n8k16 introduced in PTX ISA version 6.1. Integer, sub-byte integer and single-bit wmma introduced in PTX ISA version 6.3. .m8n8k4 and .m16n16k8 on wmma introduced in PTX ISA version 7.0. Double precision and alternate floating point precision wmma introduced in PTX ISA version 7.0. Modifier .aligned is required from PTX ISA version 6.3 onwards, and considered implicit in PTX ISA versions less than 6.3. Support for ::cta sub-qualifier introduce
- 目標架構：Floating point wmma requires sm_70 or higher. Integer wmma requires sm_72 or higher. Sub-byte and single-bit wmma requires sm_75 or higher. Double precision and alternate floating point precision wmma requires sm_80 or higher.
- 範例：

```ptx
// Load elements from f16 row-major matrix B
.reg .b32 x<8>;

wmma.load.b.sync.aligned.m16n16k16.row.f16 {x0,x1,x2,x3,x4,x5,x,x7}, [ptr];
// Now use {x0, ..., x7} for the actual wmma.mma

// Load elements from f32 column-major matrix C and scale the values:
.reg .b32 x<8>;

wmma.load.c.sync.aligned.m16n16k16.col.f32
                 {x0,x1,x2,x3,x4,x5,x6,x7}, [ptr];

mul.f32 x0, x0, 0.1;
// repeat for all registers x<8>;
```

#### 9.7.13.3.4 wmma.store

- 官方摘要：Collectively store a matrix into memory for WMMA
- 說明（官方節錄）：Collectively store a matrix across all threads in a warp at the location indicated by address operand p in the specified state space from source register r. If no state space is given, perform the memory accesses using Generic Addressing. wmma.load operation may be used only with .global and .shared spaces and with generic addressing, where the address points to .global or .sha…
- 語法：

```ptx
wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride};

.layout = {.row, .col};
.shape  = {.m16n16k16, .m8n32k16, .m32n8k16};
.ss     = {.global, .shared{::cta}};
.type   = {.f16, .f32, .s32};

wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride}
.layout = {.row, .col};
.shape  = {.m8n8k32, .m8n8k128};
.ss     = {.global, .shared{::cta}};
.type   = {.s32};

wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride}
.layout = {.row, .col};
.shape  = {.m16n16k8};
.ss     = {.global, .shared{::cta}};
.type   = {.f32};

wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride}
.layout = {.row, .col};
.shape  = {.m8n8k4 };
.ss     = {.global, .shared{::cta}};
.type   = {.f64};
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0. .m8n32k16 and .m32n8k16 introduced in PTX ISA version 6.1. Integer, sub-byte integer and single-bit wmma introduced in PTX ISA version 6.3. .m16n16k8 introduced in PTX ISA version 7.0. Double precision wmma introduced in PTX ISA version 7.0. Modifier .aligned is required from PTX ISA version 6.3 onwards, and considered implicit in PTX ISA versions less than 6.3. Support for ::cta sub-qualifier introduced in PTX ISA version 7.8. Sub-byte wmma and single-bit wmma
- 目標架構：Floating point wmma requires sm_70 or higher. Integer wmma requires sm_72 or higher. Sub-byte and single-bit wmma requires sm_75 or higher. Double precision wmma and shape .m16n16k8 requires sm_80 or higher.
- 範例：

```ptx
// Storing f32 elements computed by a wmma.mma
.reg .b32 x<8>;

wmma.mma.sync.m16n16k16.row.col.f32.f32
              {d0, d1, d2, d3, d4, d5, d6, d7}, ...;
wmma.store.d.sync.m16n16k16.row.f32
              [ptr], {d0, d1, d2, d3, d4, d5, d6, d7};

// Store s32 accumulator for m16n16k16 shape:
.reg .b32 d<8>;
wmma.store.d.sync.aligned.m16n16k16.row.s32
              [ptr], {d0, d1, d2, d3, d4, d5, d6, d7};

// Store s32 accumulator for m8n8k128 shape:
```

#### 9.7.13.3.5 wmma.mma

- 官方摘要：Perform a single matrix multiply-and-accumulate operation across a warp
- 說明（官方節錄）：Perform a warp-level matrix multiply-and-accumulate computation D = A * B + C using matrices A, B and C loaded in registers a, b and c respectively, and store the result matrix in register d. The register arguments a, b, c and d hold unspecified fragments of the corresponding matrices as described in Matrix Fragments for WMMA The qualifiers .dtype, .atype, .btype and .ctype ind…
- 語法：

```ptx
// Floating point (.f16 multiplicands) wmma.mma
wmma.mma.sync.aligned.alayout.blayout.shape.dtype.ctype d, a, b, c;

// Integer (.u8/.s8 multiplicands) wmma.mma
wmma.mma.sync.aligned.alayout.blayout.shape.s32.atype.btype.s32{.satfinite} d, a, b, c;

.alayout = {.row, .col};
.blayout = {.row, .col};
.shape  =  {.m16n16k16, .m8n32k16, .m32n8k16};
.dtype   = {.f16, .f32};
.atype   = {.s8, .u8};
.btype   = {.s8, .u8};
.ctype   = {.f16, .f32};
```

```ptx
wmma.mma.sync.aligned.alayout.blayout.shape.f32.atype.btype.f32 d, a, b, c;
.alayout = {.row, .col};
.blayout = {.row, .col};
.shape   = {.m16n16k16, .m8n32k16, .m32n8k16};
.atype   = {.bf16 };
.btype   = {.bf16};
```

```ptx
wmma.mma.sync.aligned.alayout.blayout.shape.f32.atype.btype.f32 d, a, b, c;
.alayout = {.row, .col};
.blayout = {.row, .col};
.shape   = {.m16n16k8 };
.atype   = {.tf32 };
.btype   = {.tf32};
```

```ptx
wmma.mma.sync.aligned.alayout.blayout.shape{.rnd}.f64.f64.f64.f64 d, a, b, c;
.alayout = {.row, .col};
.blayout = {.row, .col};
.shape   = {.m8n8k4 };
.rnd = { .rn, .rz, .rm, .rp };
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0. .m8n32k16 and .m32n8k16 introduced in PTX ISA version 6.1. Integer, sub-byte integer and single-bit wmma introduced in PTX ISA version 6.3. Double precision and alternate floating point precision wmma introduced in PTX ISA version 7.0. Support for .and operation in single-bit wmma introduced in PTX ISA version 7.1. Modifier .aligned is required from PTX ISA version 6.3 onwards, and considered implicit in PTX ISA versions less than 6.3. Support for .satfinite on
- 目標架構：Floating point wmma requires sm_70 or higher. Integer wmma requires sm_72 or higher. Sub-byte and single-bit wmma requires sm_75 or higher. Double precision, alternate floating point precision wmma require sm_80 or higher. .and operation in single-bit wmma requires sm_80 or higher.
- 範例：

```ptx
.global .align 32 .f16 A[256], B[256];
.global .align 32 .f32 C[256], D[256];
.reg .b32 a<8> b<8> c<8> d<8>;

wmma.load.a.sync.aligned.m16n16k16.global.row.f16
        {a0, a1, a2, a3, a4, a5, a6, a7}, [A];
wmma.load.b.sync.aligned.m16n16k16.global.col.f16
        {b0, b1, b2, b3, b4, b5, b6, b7}, [B];

wmma.load.c.sync.aligned.m16n16k16.global.row.f32
        {c0, c1, c2, c3, c4, c5, c6, c7}, [C];

wmma.mma.sync.aligned.m16n16k16.row.col.f32.f32
        {d0, d1, d2, d3, d4, d5, d6, d7},
```

### 9.7.13.4 Matrix multiply-accumulate operation using mma instruction

> 概念說明（官方節錄）：This section describes warp-level mma, ldmatrix, stmatrix, and movmatrix instructions and the organization of various matrices involved in these instructions.

#### 9.7.13.4.1 Matrix Fragments for mma.m8n8k4 with .f16 floating point type

> 概念說明（官方節錄）：A warp executing mma.m8n8k4 with .f16 floating point type will compute 4 MMA operations of shape .m8n8k4. Elements of 4 matrices need to be distributed across the threads in a warp. The following table shows distribution of matrices for MMA operations.

#### 9.7.13.4.2 Matrix Fragments for mma.m8n8k4 with .f64 floating point type

> 概念說明（官方節錄）：A warp executing mma.m8n8k4 with .f64 floating point type will compute an MMA operation of shape .m8n8k4. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.3 Matrix Fragments for mma.m8n8k16

> 概念說明（官方節錄）：A warp executing mma.m8n8k16 will compute an MMA operation of shape .m8n8k16. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.4 Matrix Fragments for mma.m8n8k32

> 概念說明（官方節錄）：A warp executing mma.m8n8k32 will compute an MMA operation of shape .m8n8k32. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.5 Matrix Fragments for mma.m8n8k128

> 概念說明（官方節錄）：A warp executing mma.m8n8k128 will compute an MMA operation of shape .m8n8k128. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.6 Matrix Fragments for mma.m16n8k4

> 概念說明（官方節錄）：A warp executing mma.m16n8k4 will compute an MMA operation of shape .m16n8k4. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.7 Matrix Fragments for mma.m16n8k8

> 概念說明（官方節錄）：A warp executing mma.m16n8k8 will compute an MMA operation of shape .m16n8k8. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.8 Matrix Fragments for mma.m16n8k16 with floating point type

> 概念說明（官方節錄）：A warp executing mma.m16n8k16 floating point types will compute an MMA operation of shape .m16n8k16. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.9 Matrix Fragments for mma.m16n8k16 with integer type

> 概念說明（官方節錄）：A warp executing mma.m16n8k16 with .u8 or .s8 integer type will compute an MMA operation of shape .m16n8k16. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.10 Matrix Fragments for mma.m16n8k32

> 概念說明（官方節錄）：A warp executing mma.m16n8k32 will compute an MMA operation of shape .m16n8k32. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.11 Matrix Fragments for mma.m16n8k64

> 概念說明（官方節錄）：A warp executing mma.m16n8k64 will compute an MMA operation of shape .m16n8k64. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.12 Matrix Fragments for mma.m16n8k128

> 概念說明（官方節錄）：A warp executing mma.m16n8k128 will compute an MMA operation of shape .m16n8k128. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.13 Matrix Fragments for mma.m16n8k256

> 概念說明（官方節錄）：A warp executing mma.m16n8k256 will compute an MMA operation of shape .m16n8k256. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.4.14 mma

- 官方摘要：Perform matrix multiply-and-accumulate operation
- 說明（官方節錄）：Perform a MxNxK matrix multiply and accumulate operation, D = A*B+C, where the A matrix is MxK, the B matrix is KxN, and the C and D matrices are MxN. A warp executing mma.sync.m8n8k4 instruction computes 4 matrix multiply and accumulate operations. Rest of the mma.sync operations compute a single matrix mutliply and accumulate operation per warp. For single-bit mma.sync, multi…
- 語法：

```ptx
mma.sync.aligned.m8n8k4.alayout.blayout.dtype.f16.f16.ctype  d, a, b, c;
mma.sync.aligned.m16n8k8.row.col.dtype.f16.f16.ctype  d, a, b, c;
mma.sync.aligned.m16n8k16.row.col.dtype.f16.f16.ctype d, a, b, c;

.alayout = {.row, .col};
.blayout = {.row, .col};
.ctype   = {.f16, .f32};
.dtype   = {.f16, .f32};
```

```ptx
mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32        d, a, b, c;
mma.sync.aligned.m16n8k8.row.col.f32.atype.btype.f32      d, a, b, c;
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32       d, a, b, c;
mma.sync.aligned.m16n8k32.row.col.f32.f8type.f8type.f32   d, a, b, c;

.atype  = {.bf16, .tf32};
.btype  = {.bf16, .tf32};
.f8type = {.e4m3, .e5m2};
```

```ptx
mma.sync.aligned.shape.row.col.f64.f64.f64.f64 d, a, b, c;

.shape   = {.m8n84, .m16n8k4, .m16n8k8, .m16n8k16};
```

```ptx
mma.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c;

.shape   = {.m8n8k16, .m16n8k16, .m16n8k32}
.atype   = {.u8, .s8};
.btype   = {.u8, .s8};

mma.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c;

.shape   = {.m8n8k32, .m16n8k32, .m16n8k64}
.atype   = {.u4, .s4};
.btype   = {.u4, .s4};
```

- PTX ISA 版本：Introduced in PTX ISA version 6.4. .f16 floating point type mma operation with .m8n8k4 shape introduced in PTX ISA version 6.4. .f16 floating point type mma operation with .m16n8k8 shape introduced in PTX ISA version 6.5. .u8/.s8 integer type mma operation with .m8n8k16 shape introduced in PTX ISA version 6.5. .u4/.s4 integer type mma operation with .m8n8k32 shape introduced in PTX ISA version 6.5. .f64 floating point type mma operation with .m8n8k4 shape introduced in PTX ISA version 7.0. .f16 
- 目標架構：Requires sm_70 or higher. .f16 floating point type mma operation with .m8n8k4 shape requires sm_70 or higher.
#### 9.7.13.4.15 ldmatrix

- 官方摘要：Collectively load one or more matrices from shared memory for mma instruction
- 說明（官方節錄）：Collectively load one or more matrices across all threads in a warp from the location indicated by the address operand p, from .shared state space into destination register r. If no state space is provided, generic addressing is used, such that the address in p points into .shared space. If the generic address doesn’t fall in .shared state space, then the behavior is undefined.…
- 語法：

```ptx
ldmatrix.sync.aligned.shape.num{.trans}{.ss}.type r, [p];

.shape  = {.m8n8};
.num    = {.x1, .x2, .x4};
.ss     = {.shared{::cta}};
.type   = {.b16};
```

- PTX ISA 版本：Introduced in PTX ISA version 6.5. Support for ::cta sub-qualifier introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_75 or higher.
- 範例：

```ptx
// Load a single 8x8 matrix using 64-bit addressing
.reg .b64 addr;
.reg .b32 d;
ldmatrix.sync.aligned.m8n8.x1.shared::cta.b16 {d}, [addr];

// Load two 8x8 matrices in column-major format
.reg .b64 addr;
.reg .b32 d<2>;
ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {d0, d1}, [addr];

// Load four 8x8 matrices
.reg .b64 addr;
.reg .b32 d<4>;
ldmatrix.sync.aligned.m8n8.x4.b16 {d0, d1, d2, d3}, [addr];
```

#### 9.7.13.4.16 stmatrix

- 官方摘要：Collectively store one or more matrices to shared memory.
- 說明（官方節錄）：Collectively store one or more matrices across all threads in a warp to the location indicated by the address operand p, in .shared state space. If no state space is provided, generic addressing is used, such that the address in p points into .shared space. If the generic address doesn’t fall in .shared state space, then the behavior is undefined. The .shape qualifier indicates…
- 語法：

```ptx
stmatrix.sync.aligned.shape.num{.trans}{.ss}.type [p], r;

.shape  = {.m8n8};
.num    = {.x1, .x2, .x4};
.ss     = {.shared{::cta}};
.type   = {.b16};
```

- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
// Store a single 8x8 matrix using 64-bit addressing
.reg .b64 addr;
.reg .b32 r;
stmatrix.sync.aligned.m8n8.x1.shared.b16 [addr], {r};

// Store two 8x8 matrices in column-major format
.reg .b64 addr;
.reg .b32 r<2>;
stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [addr], {r0, r1};

// Store four 8x8 matrices
.reg .b64 addr;
.reg .b32 r<4>;
stmatrix.sync.aligned.m8n8.x4.b16 [addr], {r0, r1, r2, r3};
```

#### 9.7.13.4.17 movmatrix

- 官方摘要：Transpose a matrix in registers across the warp.
- 說明（官方節錄）：Move a row-major matrix across all threads in a warp, reading elements from source a, and writing the transposed elements to destination d. The .shape qualifier indicates the dimensions of the matrix being transposed. Each matrix element holds 16-bit data as indicated by the .type qualifier. The mandatory .sync qualifier indicates that movmatrix causes the executing thread to w…
- 語法：

```ptx
movmatrix.sync.aligned.shape.trans.type d, a;

.shape  = {.m8n8};
.type   = {.b16};
```

- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_75 or higher.
- 範例：

```ptx
.reg .b32 d, a;
movmatrix.sync.aligned.m8n8.trans.b16 d, a;
```

### 9.7.13.5 Matrix multiply-accumulate operation using mma.sp instruction with sparse matrix A

> 概念說明（官方節錄）：This section describes warp-level mma.sp{::ordered_metadata} instruction with sparse matrix A. This variant of the mma operation can be used when A is a structured sparse matrix with 50% zeros in each row distributed in a shape-specific granularity. For an MxNxK sparse mma.sp{::ordered_metadata} operation, the MxK matrix A is packed into MxK/2 elements. For each K-wide row of matrix A, 50% elements are zeros and the remaining K/2 non-zero elements are packed in the operand representing matrix A.

#### 9.7.13.5.1 Sparse matrix storage

> 概念說明（官方節錄）：Granularity of sparse matrix A is defined as the ratio of the number of non-zero elements in a sub-chunk of the matrix row to the total number of elements in that sub-chunk where the size of the sub-chunk is shape-specific. For example, in a 16x16 matrix A, sparsity is expected to be at 2:4 granularity, i.e. each 4-element vector (i.e. a sub-chunk of 4 consecutive elements) of a matrix row contains 2 zeros. Index of each non-zero element in a sub-chunk is stored in the metadata operand. Values 0

#### 9.7.13.5.2 Matrix fragments for multiply-accumulate operation with sparse matrix A

> 概念說明（官方節錄）：In this section we describe how the contents of thread registers are associated with fragments of various matrices and the sparsity metadata. The following conventions are used throughout this section: For matrix A, only the layout of a fragment is described in terms of register vector sizes and their association with the matrix data.

##### 9.7.13.5.2.1 Matrix Fragments for sparse mma.m16n8k16 with .f16 and .bf16 types

> 概念說明（官方節錄）：A warp executing sparse mma.m16n8k16 with .f16 / .bf16 floating point type will compute an MMA operation of shape .m16n8k16. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

##### 9.7.13.5.2.2 Matrix Fragments for sparse mma.m16n8k32 with .f16 and .bf16 types

> 概念說明（官方節錄）：A warp executing sparse mma.m16n8k32 with .f16 / .bf16 floating point type will compute an MMA operation of shape .m16n8k32. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

##### 9.7.13.5.2.3 Matrix Fragments for sparse mma.m16n8k16 with .tf32 floating point type

> 概念說明（官方節錄）：A warp executing sparse mma.m16n8k16 with .tf32 floating point type will compute an MMA operation of shape .m16n8k16. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

##### 9.7.13.5.2.4 Matrix Fragments for sparse mma.m16n8k8 with .tf32 floating point type

> 概念說明（官方節錄）：A warp executing sparse mma.m16n8k8 with .tf32 floating point type will compute an MMA operation of shape .m16n8k8. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

##### 9.7.13.5.2.5 Matrix Fragments for sparse mma.m16n8k32 with .u8/.s8 integer type

> 概念說明（官方節錄）：A warp executing sparse mma.m16n8k32 with .u8 / .s8 integer type will compute an MMA operation of shape .m16n8k32. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

##### 9.7.13.5.2.6 Matrix Fragments for sparse mma.m16n8k64 with .u8/.s8/.e4m3/.e5m2 type

> 概念說明（官方節錄）：A warp executing sparse mma.m16n8k64 with .u8 / .s8/ .e4m3/ .e5m2 type will compute an MMA operation of shape .m16n8k64. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

##### 9.7.13.5.2.7 Matrix Fragments for sparse mma.m16n8k64 with .u4/.s4 integer type

> 概念說明（官方節錄）：A warp executing sparse mma.m16n8k64 with .u4 / .s4 integer type will compute an MMA operation of shape .m16n8k64. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

##### 9.7.13.5.2.8 Matrix Fragments for sparse mma.m16n8k128 with .u4/.s4 integer type

> 概念說明（官方節錄）：A warp executing sparse mma.m16n8k128 with .u4 / .s4 integer type will compute an MMA operation of shape .m16n8k128. Elements of the matrix are distributed across the threads in a warp so each thread of the warp holds a fragment of the matrix.

#### 9.7.13.5.3 mma.sp/mma.sp::ordered_metadata

- 官方摘要：Perform matrix multiply-and-accumulate operation with sparse matrix A
- 說明（官方節錄）：Perform a MxNxK matrix multiply and accumulate operation, D = A*B+C, where the A matrix is MxK, the B matrix is KxN, and the C and D matrices are MxN. A warp executing mma.sp.sync/mma.sp::ordered_metadata.sync instruction compute a single matrix mutliply and accumulate operation. Operands a and b represent two multiplicand matrices A and B, while c and d represent the accumulat…
- 語法：

```ptx
mma.spvariant.sync.aligned.m16n8k16.row.col.dtype.f16.f16.ctype  d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k32.row.col.dtype.f16.f16.ctype  d, a, b, c, e, f;

.ctype     = {.f16, .f32};
.dtype     = {.f16, .f32};
.spvariant = {.sp, .sp::ordered_metadata};
```

```ptx
mma.spvariant.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32     d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32     d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32      d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32     d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k64.row.col.f32.f8type.f8type.f32 d, a, b, c, e, f;

.f8type    = {.e4m3, .e5m2};
.spvariant = {.sp, .sp::ordered_metadata};
```

```ptx
mma.spvariant.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c, e, f;

.shape     = {.m16n8k32, .m16n8k64}
.atype     = {.u8, .s8};
.btype     = {.u8, .s8};
.spvariant = {.sp, .sp::ordered_metadata};

mma.spvariant.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c, e, f;

.shape     = {.m16n8k64, .m16n8k128}
.atype     = {.u4, .s4};
.btype     = {.u4, .s4};
.spvariant = {.sp, .sp::ordered_metadata};
```

- PTX ISA 版本：Introduced in PTX ISA version 7.1. Support for .e4m3 and .e5m2 alternate floating point type mma operation introduced in PTX ISA version 8.4. mma.sp::ordered_metadata introduced in PTX ISA version 8.5.
- 目標架構：Requires sm_80 or higher. .e4m3 and .e5m2 alternate floating point type mma operation requires sm_89 or higher. mma.sp::ordered_metadata requires sm_80 or higher. Examples of half precision floating point type Examples of alternate floating point type Examples of integer type
