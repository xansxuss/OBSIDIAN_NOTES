---
title: PTX ISA Ch09.7.14 - 非同步 Warpgroup 層級矩陣乘加
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: wgmma.mma_async、wgmma.fence、wgmma.commit_group、wgmma.wait_group（sm_90a，Hopper）。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - wgmma
  - hopper
  - tensor-core
---

# 9.7.14 Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions

> 官方章節：9.7.14. Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`wgmma.mma_async`、`wgmma.fence`、`wgmma.commit_group`、`wgmma.wait_group`（sm_90a，Hopper）。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.14.5.2 wgmma.mma_async\|wgmma.mma_async]] | Perform matrix multiply-and-accumulate operation across warpgroup |
| [[#9.7.14.6.4 wgmma.mma_async.sp\|wgmma.mma_async.sp]] | Perform matrix multiply-and-accumulate operation with sparse matrix A across warpgroup |
| [[#9.7.14.7.1 wgmma.fence\|wgmma.fence]] | Enforce an ordering of register accesses between wgmma.mma_async and other operations. |
| [[#9.7.14.7.2 wgmma.commit_group\|wgmma.commit_group]] | Commits all prior uncommitted wgmma.mma_async operations into a wgmma-group. |
| [[#9.7.14.7.3 wgmma.wait_group\|wgmma.wait_group]] | Signal the completion of a preceding warpgroup operation. |

## 指令詳細

### 9.7.14.1 Warpgroup

> 概念說明（官方節錄）：A warpgroup is a set of four contiguous warps such that the warp-rank of the first warp is a multiple of 4. warp-rank of a warp is defined as:

### 9.7.14.2 Matrix Shape

> 概念說明（官方節錄）：The matrix multiply and accumulate operations support a limited set of shapes for the operand matrices A, B and D. The shapes of all three matrix operands are collectively described by the tuple MxNxK, where A is an MxK matrix, B is a KxN matrix, while D is a MxN matrix. The following matrix shapes are supported for the specified types for the wgmma.mma_async operation:

### 9.7.14.3 Matrix Data-types

> 概念說明（官方節錄）：The matrix multiply and accumulate operation is supported separately on integer, floating-point, sub-byte integer and single bit data-types. All operands must contain the same basic type kind, i.e., integer or floating-point. For floating-point matrix multiply and accumulate operation, different matrix operands may have different precision, as described later.

### 9.7.14.4 Async Proxy

> 概念說明（官方節錄）：The wgmma.mma_async operations are performed in the asynchronous proxy (or async proxy). Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async proxy, fence.proxy.async should be used to synchronize memory between generic proxy and the async proxy.

### 9.7.14.5 Asynchronous Warpgroup Level Matrix Multiply-Accumulate Operation using wgmma.mma_async instruction

> 概念說明（官方節錄）：This section describes warpgroup level wgmma.mma_async instruction and the organization of various matrices involved in this instruction.

#### 9.7.14.5.1 Register Fragments and Shared Memory Matrix Layouts

> 概念說明（官方節錄）：The input matrix A of the warpgroup wide MMA operations can be either in registers or in the shared memory. The input matrix B of the warpgroup wide MMA operations must be in the shared memory. This section describes the layouts of register fragments and shared memory expected by the warpgroup MMA instructions. When the matrices are in shared memory, their starting addresses must be aligned to 16 bytes.

##### 9.7.14.5.1.1 Register Fragments

> 概念說明（官方節錄）：This section describes the organization of various matrices located in register operands of the wgmma.mma_async instruction. A warpgroup executing wgmma.mma_async.m64nNk16 will compute an MMA operation of shape .m64nNk16 where N is a valid n dimension as listed in Matrix Shape.

##### 9.7.14.5.1.2 Shared Memory Matrix Layout

> 概念說明（官方節錄）：Matrices in shared memory are organized into a number of smaller matrices called core matrices. Each core matrix has 8 rows or columns and the size of each row is 16 bytes. The core matrices occupy contiguous space in shared memory. Matrix A is made up of 8x2 core matrices and Matrix B is made up of 2x(N/8) core matrices. This section describes the layout of the core matrices for each shape.

#### 9.7.14.5.2 wgmma.mma_async

- 官方摘要：Perform matrix multiply-and-accumulate operation across warpgroup
- 說明（官方節錄）：Instruction wgmma.mma_async issues a MxNxK matrix multiply and accumulate operation, D = A*B+D, where the A matrix is MxK, the B matrix is KxN, and the D matrix is MxN. The operation of the form D = A*B is issued when the input predicate argument scale-d is false. wgmma.fence instruction must be used to fence the register accesses of wgmma.mma_async instruction from their prior…
- 語法：

```ptx
wgmma.mma_async.sync.aligned.shape.dtype.f16.f16  d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;

wgmma.mma_async.sync.aligned.shape.dtype.f16.f16  d, a, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-b;

.shape   = {.m64n8k16, .m64n16k16, .m64n24k16, .m64n32k16,
            .m64n40k16, .m64n48k16, .m64n56k16, .m64n64k16,
            .m64n72k16, .m64n80k16, .m64n88k16, .m64n96k16,
            .m64n104k16, .m64n112k16, .m64n120k16, .m64n128k16,
            .m64n136k16, .m64n144k16, .m64n152k16, .m64n160k16,
            .m64n168k16, .m648176k16, .m64n184k16, .m64n192k16,
            .m64n200k16, .m64n208k16, .m64n216k16, .m64n224k16,
            .m64n232k16, .m64n240k16, .m64n248k16, .m64n256k16};
.dtype   = {.f16, .f32};
```

```ptx
.bf16 floating point type:

wgmma.mma_async.sync.aligned.shape.dtype.bf16.bf16  d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;

wgmma.mma_async.sync.aligned.shape.dtype.bf16.bf16  d, a, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-b;

.shape   = {.m64n8k16, .m64n16k16, .m64n24k16, .m64n32k16,
            .m64n40k16, .m64n48k16, .m64n56k16, .m64n64k16,
            .m64n72k16, .m64n80k16, .m64n88k16, .m64n96k16,
            .m64n104k16, .m64n112k16, .m64n120k16, .m64n128k16,
            .m64n136k16, .m64n144k16, .m64n152k16, .m64n160k16,
            .m64n168k16, .m648176k16, .m64n184k16, .m64n192k16,
            .m64n200k16, .m64n208k16, .m64n216k16, .m64n224k16,
            .m64n232k16, .m64n240k16, .m64n248k16, .m64n256k16};
.dtype  = {.f32};

.tf32 floating point type:

wgmma.mma_async.sync.aligned.shape.dtype.tf32.tf32  d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b;

wgmma.mma_async.sync.aligned.shape.dtype.tf32.tf32  d, a, b-desc, scale-d, imm-scale-a, imm-scale-b;

.shape   = {.m64n8k8, .m64n16k8, .m64n24k8, .m64n32k8,
            .m64n40k8, .m64n48k8, .m64n56k8, .m64n64k8,
            .m64n72k8, .m64n80k8, .m64n88k8, .m64n96k8,
            .m64n104k8, .m64n112k8, .m64n120k8, .m64n128k8,
            .m64n136k8, .m64n144k8, .m64n152k8, .m64n160k8,
            .m64n168k8, .m648176k8, .m64n184k8, .m64n192k8,
            .m64n200k8, .m64n208k8, .m64n216k8, .m64n224k8,
            .m64n232k8, .m64n240k8, .m64n248k8, .m64n256k8};
.dtype  = {.f32};

FP8 floating point type

wgmma.mma_async.sync.aligned.shape.dtype.atype.btype  d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b;

wgmma.mma_async.sync.aligned.shape.dtype.atype.btype  d, a, b-desc, scale-d, imm-scale-a, imm-scale-b;

.shape   = {.m64n8k32, .m64n16k32, .m64n24k32, .m64n32k32,
            .m64n40k32, .m64n48k32, .m64n56k32, .m64n64k32,
            .m64n72k32, .m64n80k32, .m64n88k32, .m64n96k32,
            .m64n104k32, .m64n112k32, .m64n120k32, .m64n128k32,
            .m64n136k32, .m64n144k32, .m64n152k32, .m64n160k32,
            .m64n168k32, .m648176k32, .m64n184k32, .m64n192k32,
            .m64n200k32, .m64n208k32, .m64n216k32, .m64n224k32,
            .m64n232k32, .m64n240k32, .m64n248k32, .m64n256k32};
.atype  = {.e4m3, .e5m2};
.btype  = {.e4m3, .e5m2};
.dtype  = {.f16, .f32};
```

```ptx
wgmma.mma_async.sync.aligned.shape{.satfinite}.s32.atype.btype  d, a-desc, b-desc, scale-d;

wgmma.mma_async.sync.aligned.shape{.satfinite}.s32.atype.btype  d, a, b-desc, scale-d;

.shape   = {.m64n8k32, .m64n16k32, .m64n24k32, .m64n32k32,
            .m64n48k32, .m64n64k32, .m64n80k32, .m64n96k32,
            .m64n112k32, .m64n128k32, .m64n144k32, .m64n160k32,
            .m648176k32, .m64n192k32, .m64n208k32, .m64n224k32};
.atype  = {.s8, .u8};
.btype  = {.s8, .u8};
```

```ptx
wgmma.mma_async.sync.aligned.shape.s32.b1.b1.op.popc  d, a-desc, b-desc, scale-d;

wgmma.mma_async.sync.aligned.shape.s32.b1.b1.op.popc  d, a, b-desc, scale-d;

.shape   = {.m64n8k256, .m64n16k256, .m64n24k256, .m64n32k256,
            .m64n48k256, .m64n64k256, .m64n80k256, .m64n96k256,
            .m64n112k256, .m64n128k256, .m64n144k256, .m64n160k256,
            .m64n176k256, .m64n192k256, .m64n208k256, .m64n224k256,
            .m64n240k256, .m64n256k256};
.op  = {.and};
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0. Support for .u8.s8 and .s8.u8 as .atype.btype introduced in PTX ISA version 8.4.
- 目標架構：Requires sm_90a. Examples of half precision floating point type Examples of alternate floating point type Examples of integer type Examples of single bit type
### 9.7.14.6 Asynchronous Warpgroup Level Multiply-and-Accumulate Operation using wgmma.mma_async.sp instruction

> 概念說明（官方節錄）：This section describes warp-level wgmma.mma_async.sp instruction with sparse matrix A. This variant of the wgmma.mma_async operation can be used when A is a structured sparse matrix with 50% zeros in each row distributed in a shape-specific granularity. For an MxNxK sparse wgmma.mma_async.sp operation, the MxK matrix A is packed into MxK/2 elements. For each K-wide row of matrix A, 50% elements are zeros and the remaining K/2 non-zero elements are packed in the operand representing matrix A. The

#### 9.7.14.6.1 Sparse matrix storage

> 概念說明（官方節錄）：Granularity of sparse matrix A is defined as the ratio of the number of non-zero elements in a sub-chunk of the matrix row to the total number of elements in that sub-chunk where the size of the sub-chunk is shape-specific. For example, in a 64x32 matrix A used in floating point wgmma.mma_async operations, sparsity is expected to be at 2:4 granularity, i.e. each 4-element vector (i.e. a sub-chunk of 4 consecutive elements) of a matrix row contains 2 zeros. Index of each non-zero element in a sub

#### 9.7.14.6.2 Matrix fragments for warpgroup-level multiply-accumulate operation with sparse matrix A

> 概念說明（官方節錄）：In this section we describe how the contents of thread registers are associated with fragments of A matrix and the sparsity metadata. Each warp in the warpgroup provides sparsity information for 16 rows of matrix A. The following table shows the assignment of warps to rows of matrix A:

##### 9.7.14.6.2.1 Matrix Fragments for sparse wgmma.mma_async.m64nNk32

> 概念說明（官方節錄）：A warpgroup executing sparse wgmma.mma_async.m64nNk32 will compute an MMA operation of shape .m64nNk32 where N is a valid n dimension as listed in Matrix shape. Elements of the matrix are distributed across the threads in a warpgroup so each thread of the warpgroup holds a fragment of the matrix.

##### 9.7.14.6.2.2 Matrix Fragments for sparse wgmma.mma_async.m64nNk16

> 概念說明（官方節錄）：A warpgroup executing sparse wgmma.mma_async.m64nNk16 will compute an MMA operation of shape .m64nNk16 where N is a valid n dimension as listed in Matrix shape. Elements of the matrix are distributed across the threads in a warpgroup so each thread of the warpgroup holds a fragment of the matrix.

##### 9.7.14.6.2.3 Matrix Fragments for sparse wgmma.mma_async.m64nNk64

> 概念說明（官方節錄）：A warpgroup executing sparse wgmma.mma_async.m64nNk64 will compute an MMA operation of shape .m64nNk64 where N is a valid n dimension as listed in Matrix shape. Elements of the matrix are distributed across the threads in a warpgroup so each thread of the warpgroup holds a fragment of the matrix.

#### 9.7.14.6.3 Shared Memory Matrix Layout

> 概念說明（官方節錄）：Matrices in shared memory are organized into a number of smaller matrices called core matrices. Each core matrix has 8 rows or columns and the size of each row is 16 bytes. The core matrices occupy contiguous space in shared memory. Matrix A is made up of 8x2 packed core matrices and Matrix B is made up of 4x (N/8) core matrices. This section describes the layout of the core matrices for each shape.

##### 9.7.14.6.3.1 Shared Memory Layout for wgmma.mma_async.sp.m64nNk32

> 概念說明（官方節錄）：Core matrices of A and B are as follows: Matrices A and B consist of core matrices as shown in Figure 159. Each colored cell represents a core matrix.

##### 9.7.14.6.3.2 Shared Memory Layout for wgmma.mma_async.sp.m64nNk16

> 概念說明（官方節錄）：Core matrices of A and B are as follows: Matrices A and B consist of core matrices as shown in Figure 162. Each colored cell represents a core matrix.

##### 9.7.14.6.3.3 Shared Memory Layout for wgmma.mma_async.sp.m64nNk64

> 概念說明（官方節錄）：Core matrices of A and B are as follows: Matrices A and B consist of core matrices as shown in Figure 165. Each colored cell represents a core matrix.

#### 9.7.14.6.4 wgmma.mma_async.sp

- 官方摘要：Perform matrix multiply-and-accumulate operation with sparse matrix A across warpgroup
- 說明（官方節錄）：Instruction wgmma.mma_async issues a MxNxK matrix multiply and accumulate operation, D = A*B+D, where the A matrix is MxK, the B matrix is KxN, and the D matrix is MxN. The matrix A is stored in the packed format Mx(K/2) as described in Matrix multiply-accumulate operation using wgmma.mma_async.sp instruction with sparse matrix A. The operation of the form D = A*B is issued whe…
- 語法：

```ptx
wgmma.mma_async.sp.sync.aligned.shape.dtype.f16.f16  d, a-desc, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;

wgmma.mma_async.sp.sync.aligned.shape.dtype.f16.f16  d, a, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b, imm-trans-b;

.shape   = {.m64n8k32, .m64n16k32, .m64n24k32, .m64n32k32,
            .m64n40k32, .m64n48k32, .m64n56k32, .m64n64k32,
            .m64n72k32, .m64n80k32, .m64n88k32, .m64n96k32,
            .m64n104k32, .m64n112k32, .m64n120k32, .m64n128k32,
            .m64n136k32, .m64n144k32, .m64n152k32, .m64n160k32,
            .m64n168k32, .m648176k32, .m64n184k32, .m64n192k32,
            .m64n200k32, .m64n208k32, .m64n216k32, .m64n224k32,
            .m64n232k32, .m64n240k32, .m64n248k32, .m64n256k32};
.dtype   = {.f16, .f32};
```

```ptx
.bf16 floating point type:

wgmma.mma_async.sp.sync.aligned.shape.dtype.bf16.bf16  d, a-desc, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;

wgmma.mma_async.sp.sync.aligned.shape.dtype.bf16.bf16  d, a, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b, imm-trans-b;

.shape   = {.m64n8k32, .m64n16k32, .m64n24k32, .m64n32k32,
            .m64n40k32, .m64n48k32, .m64n56k32, .m64n64k32,
            .m64n72k32, .m64n80k32, .m64n88k32, .m64n96k32,
            .m64n104k32, .m64n112k32, .m64n120k32, .m64n128k32,
            .m64n136k32, .m64n144k32, .m64n152k32, .m64n160k32,
            .m64n168k32, .m648176k32, .m64n184k32, .m64n192k32,
            .m64n200k32, .m64n208k32, .m64n216k32, .m64n224k32,
            .m64n232k32, .m64n240k32, .m64n248k32, .m64n256k32};
.dtype  = {.f32};

.tf32 floating point type:

wgmma.mma_async.sp.sync.aligned.shape.dtype.tf32.tf32  d, a-desc, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b;

wgmma.mma_async.sp.sync.aligned.shape.dtype.tf32.tf32  d, a, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b;

.shape   = {.m64n8k16, .m64n16k16, .m64n24k16, .m64n32k16,
            .m64n40k16, .m64n48k16, .m64n56k16, .m64n64k16,
            .m64n72k16, .m64n80k16, .m64n88k16, .m64n96k16,
            .m64n104k16, .m64n112k16, .m64n120k16, .m64n128k16,
            .m64n136k16, .m64n144k16, .m64n152k16, .m64n160k16,
            .m64n168k16, .m648176k16, .m64n184k16, .m64n192k16,
            .m64n200k16, .m64n208k16, .m64n216k16, .m64n224k16,
            .m64n232k16, .m64n240k16, .m64n248k16, .m64n256k16};
.dtype  = {.f32};

FP8 floating point type

wgmma.mma_async.sp.sync.aligned.shape.dtype.atype.btype  d, a-desc, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b;

wgmma.mma_async.sp.sync.aligned.shape.dtype.atype.btype  d, a, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b;

.shape   = {.m64n8k64, .m64n16k64, .m64n24k64, .m64n32k64,
            .m64n40k64, .m64n48k64, .m64n56k64, .m64n64k64,
            .m64n72k64, .m64n80k64, .m64n88k64, .m64n96k64,
            .m64n104k64, .m64n112k64, .m64n120k64, .m64n128k64,
            .m64n136k64, .m64n144k64, .m64n152k64, .m64n160k64,
            .m64n168k64, .m648176k64, .m64n184k64, .m64n192k64,
            .m64n200k64, .m64n208k64, .m64n216k64, .m64n224k64,
            .m64n232k64, .m64n240k64, .m64n248k64, .m64n256k64};
.atype  = {.e4m3, .e5m2};
.btype  = {.e4m3, .e5m2};
.dtype  = {.f16, .f32};
```

```ptx
wgmma.mma_async.sp.sync.aligned.shape{.satfinite}.s32.atype.btype  d, a-desc, b-desc, sp-meta, sp-sel, scale-d;

wgmma.mma_async.sp.sync.aligned.shape{.satfinite}.s32.atype.btype  d, a, b-desc, sp-meta, sp-sel, scale-d;

.shape   = {.m64n8k64, .m64n16k64, .m64n24k64, .m64n32k64,
            .m64n48k64, .m64n64k64, .m64n80k64, .m64n96k64,
            .m64n112k64, .m64n128k64, .m64n144k64, .m64n160k64,
            .m648176k64, .m64n192k64, .m64n208k64, .m64n224k64,
            .m64n240k64, .m64n256k64};
.atype  = {.s8, .u8};
.btype  = {.s8, .u8};
```

- PTX ISA 版本：Introduced in PTX ISA version 8.2. Support for .u8.s8 and .s8.u8 as .atype.btype introduced in PTX ISA version 8.4.
- 目標架構：Requires sm_90a. Examples of integer type
### 9.7.14.7 Asynchronous wgmma Proxy Operations

> 概念說明（官方節錄）：This section describes warpgroup level wgmma.fence, wgmma.commit_group and wgmma.wait_group instructions.

#### 9.7.14.7.1 wgmma.fence

- 官方摘要：Enforce an ordering of register accesses between wgmma.mma_async and other operations.
- 說明（官方節錄）：wgmma.fence instruction establishes an ordering between prior accesses to any warpgroup registers and subsequent accesses to the same registers by a wgmma.mma_async instruction. Only the accumulator register and the input registers containing the fragments of matrix A require this ordering. The wgmma.fence instruction must be issued by all warps of the warpgroup at the followin…
- 語法：

```ptx
wgmma.fence.sync.aligned;
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90a.
- 範例：

```ptx
// Example 1, first use example:
wgmma.fence.sync.aligned;    // Establishes an ordering w.r.t. prior accesses to the registers s32d<0-3>
wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.u8  {s32d0, s32d1, s32d2, s32d3},
                                                  descA, descB, scaleD;
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 0;

// Example 2, use-case with the input value updated in between:
wgmma.fence.sync.aligned;
wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.u8  {s32d0, s32d1, s32d2, s32d3},
                                                  descA, descB, scaleD;
...
mov.b32 s32d0, new_val;
wgmma.fence.sync.aligned;
```

#### 9.7.14.7.2 wgmma.commit_group

- 官方摘要：Commits all prior uncommitted wgmma.mma_async operations into a wgmma-group.
- 說明（官方節錄）：wgmma.commit_group instruction creates a new wgmma-group per warpgroup and batches all prior wgmma.mma_async instructions initiated by the executing warp but not committed to any wgmma-group into the new wgmma-group. If there are no uncommitted wgmma.mma_async instructions then wgmma.commit_group results in an empty wgmma-group. An executing thread can wait for the completion o…
- 語法：

```ptx
wgmma.commit_group.sync.aligned;
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90a.
- 範例：

```ptx
wgmma.commit_group.sync.aligned;
```

#### 9.7.14.7.3 wgmma.wait_group

- 官方摘要：Signal the completion of a preceding warpgroup operation.
- 說明（官方節錄）：wgmma.wait_group instruction will cause the executing thread to wait until only N or fewer of the most recent wgmma-groups are pending and all the prior wgmma-groups committed by the executing threads are complete. For example, when N is 0, the executing thread waits on all the prior wgmma-groups to complete. Operand N is an integer constant. Accessing the accumulator register …
- 語法：

```ptx
wgmma.wait_group.sync.aligned N;
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90a.
- 範例：

```ptx
wgmma.fence.sync.aligned;

wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.u8  {s32d0, s32d1, s32d2, s32d3},
                                                  descA, descB, scaleD;
wgmma.commit_group.sync.aligned;

wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {f32d0, f32d1, f32d2, f32d3},
                                                  {f16a0, f16a1, f16a2, f16a3},
                                                   descB, 1, -1, -1, 1;
wgmma.commit_group.sync.aligned;

wgmma.wait_group.sync.aligned 0;
```

