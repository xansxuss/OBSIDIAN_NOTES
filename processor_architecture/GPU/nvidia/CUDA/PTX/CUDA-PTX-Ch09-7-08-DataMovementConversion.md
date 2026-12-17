---
title: PTX ISA Ch09.7.8 - 資料搬移與轉換
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: mov、ld、ldu、st、prefetch、cvta、cvt、cp.async、cp.async.bulk（TMA）、cp.reduce.async.bulk、tensormap、multimem、atom/red 之外的
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - load-store
  - cvt
  - async-copy
  - TMA
---

# 9.7.8 Data Movement and Conversion Instructions

> 官方章節：9.7.8. Data Movement and Conversion Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`mov`、`ld`、`ldu`、`st`、`prefetch`、`cvta`、`cvt`、`cp.async`、`cp.async.bulk`（TMA）、`cp.reduce.async.bulk`、`tensormap`、`multimem`、`atom`/`red` 之外的搬移類指令，含 cache 提示與 eviction policy。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.8.3 mov\|mov]] | Set a register variable with the value of a register variable or an immediate value. Take the non-generic address of a variable in global, l |
| [[#9.7.8.4 mov\|mov]] | Move vector-to-scalar (pack) or scalar-to-vector (unpack). |
| [[#9.7.8.5 shfl (deprecated)\|shfl (deprecated)]] | Register data shuffle within threads of a warp. |
| [[#9.7.8.6 shfl.sync\|shfl.sync]] | Register data shuffle within threads of a warp. |
| [[#9.7.8.7 prmt\|prmt]] | Permute bytes from register pair. |
| [[#9.7.8.8 ld\|ld]] | Load a register variable from an addressable state space variable. |
| [[#9.7.8.9 ld.global.nc\|ld.global.nc]] | Load a register variable from global state space via non-coherent cache. |
| [[#9.7.8.10 ldu\|ldu]] | Load read-only data from an address that is common across threads in the warp. |
| [[#9.7.8.11 st\|st]] | Store data to an addressable state space variable. |
| [[#9.7.8.12 st.async\|st.async]] | Asynchronous store operation on shared memory. |
| [[#9.7.8.13 multimem.ld_reduce, multimem.st, multimem.red\|multimem.ld_reduce, multimem.st, multimem.red]] | The multimem.* operations operate on multimem addresses and accesses all of the multiple memory locations which the multimem address points  |
| [[#9.7.8.14 prefetch, prefetchu\|prefetch, prefetchu]] | Prefetch line containing a generic address at a specified level of memory hierarchy, in specified state space. |
| [[#9.7.8.15 applypriority\|applypriority]] | Apply the cache eviction priority to the specified address in the specified cache level. |
| [[#9.7.8.16 discard\|discard]] | Invalidate the data in cache at the specified address and cache level. |
| [[#9.7.8.17 createpolicy\|createpolicy]] | Create a cache eviction policy for the specified cache level. |
| [[#9.7.8.18 isspacep\|isspacep]] | Query whether a generic address falls within a specified state space window. |
| [[#9.7.8.19 cvta\|cvta]] | Convert address from .const, Kernel Function Parameters (.param), .global, .local, or .shared state space to generic, or vice-versa. Take th |
| [[#9.7.8.20 cvt\|cvt]] | Convert a value from one type to another. |
| [[#9.7.8.21 cvt.pack\|cvt.pack]] | Convert two integer values from one integer type to another and pack the results. |
| [[#9.7.8.22 mapa\|mapa]] | Map the address of the shared variable in the target CTA. |
| [[#9.7.8.23 getctarank\|getctarank]] | Generate the CTA rank of the address. |
| [[#9.7.8.24.3 cp.async\|cp.async]] | Initiates an asynchronous copy operation from one state space to another. |
| [[#9.7.8.24.4 cp.async.commit_group\|cp.async.commit_group]] | Commits all prior initiated but uncommitted cp.async instructions into a cp.async-group. |
| [[#9.7.8.24.5 cp.async.wait_group / cp.async.wait_all\|cp.async.wait_group / cp.async.wait_all]] | cp.async.wait_group/cp.async.wait_all |
| [[#9.7.8.24.6 cp.async.bulk\|cp.async.bulk]] | Initiates an asynchronous copy operation from one state space to another. |
| [[#9.7.8.24.7 cp.reduce.async.bulk\|cp.reduce.async.bulk]] | Initiates an asynchronous reduction operation. |
| [[#9.7.8.24.8 cp.async.bulk.prefetch\|cp.async.bulk.prefetch]] | Provides a hint to the system to initiate the asynchronous prefetch of data to the cache. |
| [[#9.7.8.24.9 cp.async.bulk.tensor\|cp.async.bulk.tensor]] | Initiates an asynchronous copy operation on the tensor data from one state space to another. |
| [[#9.7.8.24.10 cp.reduce.async.bulk.tensor\|cp.reduce.async.bulk.tensor]] | cp.reduce.async.bulk.tensor |
| [[#9.7.8.24.11 cp.async.bulk.prefetch.tensor\|cp.async.bulk.prefetch.tensor]] | cp.async.bulk.prefetch.tensor |
| [[#9.7.8.24.12 cp.async.bulk.commit_group\|cp.async.bulk.commit_group]] | cp.async.bulk.commit_group |
| [[#9.7.8.24.13 cp.async.bulk.wait_group\|cp.async.bulk.wait_group]] | Wait for completion of bulk async-groups. |
| [[#9.7.8.25 tensormap.replace\|tensormap.replace]] | Modifies the field of a tensor-map object. |

## 指令詳細

### 9.7.8.1 Cache Operators

> 概念說明（官方節錄）：PTX ISA version 2.0 introduced optional cache operators on load and store instructions. The cache operators require a target architecture of sm_20 or higher. Cache operators on load or store instructions are treated as performance hints only. The use of a cache operator on an ld or st instruction does not change the memory consistency behavior of the program.

### 9.7.8.2 Cache Eviction Priority Hints

> 概念說明（官方節錄）：PTX ISA version 7.4 adds optional cache eviction priority hints on load and store instructions. Cache eviction priority requires target architecture sm_70 or higher. Cache eviction priority on load or store instructions is treated as a performance hint. It is supported for .global state space and generic addresses where the address points to .global state space.

### 9.7.8.3 mov

- 官方摘要：Set a register variable with the value of a register variable or an immediate value. Take the non-generic address of a variable in global, local, or shared state space.
- 說明（官方節錄）：Write register d with the value of a. Operand a may be a register, special register, variable with optional offset in an addressable memory space, or function name. For variables declared in .const, .global, .local, and .shared state spaces, mov places the non-generic address of the variable (i.e., the address of the variable in its state space) into the destination register. T…
- 語法：

```ptx
mov.type  d, a;
mov.type  d, sreg;
mov.type  d, avar;       // get address of variable
mov.type  d, avar+imm;   // get address of variable with offset
mov.u32   d, fname;      // get address of device function
mov.u64   d, fname;      // get address of device function
mov.u32   d, kernel;     // get address of entry function
mov.u64   d, kernel;     // get address of entry function

.type = { .pred,
          .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64,
                .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. Taking the address of kernel entry functions requires PTX ISA version 3.1 or later. Kernel function addresses should only be used in the context of CUDA Dynamic Parallelism system calls. See the CUDA Dynamic Parallelism Programming Guide for details.
- 目標架構：mov.f64 requires sm_13 or higher. Taking the address of kernel entry functions requires sm_35 or higher.
- 範例：

```ptx
mov.f32  d,a;
mov.u16  u,v;
mov.f32  k,0.1;
mov.u32  ptr, A;        // move address of A into ptr
mov.u32  ptr, A[5];     // move address of A[5] into ptr
mov.u32  ptr, A+20;     // move address with offset into ptr
mov.u32  addr, myFunc;  // get address of device function 'myFunc'
mov.u64  kptr, main;    // get address of entry function 'main'
```

### 9.7.8.4 mov

- 官方摘要：Move vector-to-scalar (pack) or scalar-to-vector (unpack).
- 說明（官方節錄）：Write scalar register d with the packed value of vector register a, or write vector register d with the unpacked values from scalar register a. When destination operand d is a vector register, the sink symbol '_' may be used for one or more elements provided that at least one element is a scalar register. For bit-size types, mov may be used to pack vector elements into a scalar…
- 語法：

```ptx
mov.type  d, a;

.type = { .b16, .b32, .b64, .b128 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. Support for .b128 type introduced in PTX ISA version 8.3.
- 目標架構：Supported on all target architectures. Support for .b128 type requires sm_70 or higher.
- 範例：

```ptx
mov.b32 %r1,{a,b};      // a,b have type .u16
mov.b64 {lo,hi}, %x;    // %x is a double; lo,hi are .u32
mov.b32 %r1,{x,y,z,w};  // x,y,z,w have type .b8
mov.b32 {r,g,b,a},%r1;  // r,g,b,a have type .u8
mov.b64 {%r1, _}, %x;   // %x is.b64, %r1 is .b32
mov.b128 {%b1, %b2}, %y;   // %y is.b128, %b1 and % b2 are .b64
mov.b128 %y, {%b1, %b2};   // %y is.b128, %b1 and % b2 are .b64
```

### 9.7.8.5 shfl (deprecated)

- 官方摘要：Register data shuffle within threads of a warp.
- 說明（官方節錄）：Exchange register data between threads of a warp. Each thread in the currently executing warp will compute a source lane index j based on input operands b and c and the mode. If the computed source lane index j is in range, the thread will copy the input operand a from lane j into its own destination register d; otherwise, the thread will simply copy its own input a to destinat…
- 語法：

```ptx
shfl.mode.b32  d[|p], a, b, c;

.mode = { .up, .down, .bfly, .idx };
```

- PTX ISA 版本：Introduced in PTX ISA version 3.0. Deprecated in PTX ISA version 6.0 in favor of shfl.sync. Not supported in PTX ISA version 6.4 for .target sm_70 or higher.
- 目標架構：shfl requires sm_30 or higher. shfl is not supported on sm_70 or higher starting PTX ISA version 6.4.
- 範例：

```ptx
// Warp-level INCLUSIVE PLUS SCAN:
    //
    // Assumes input in following registers:
    //     - Rx  = sequence value for this thread
    //
    shfl.up.b32  Ry|p, Rx, 0x1,  0x0;
@p  add.f32      Rx, Ry, Rx;
    shfl.up.b32  Ry|p, Rx, 0x2,  0x0;
@p  add.f32      Rx, Ry, Rx;
    shfl.up.b32  Ry|p, Rx, 0x4,  0x0;
@p  add.f32      Rx, Ry, Rx;
    shfl.up.b32  Ry|p, Rx, 0x8,  0x0;
@p  add.f32      Rx, Ry, Rx;
    shfl.up.b32  Ry|p, Rx, 0x10, 0x0;
```

### 9.7.8.6 shfl.sync

- 官方摘要：Register data shuffle within threads of a warp.
- 說明（官方節錄）：Exchange register data between threads of a warp. shfl.sync will cause executing thread to wait until all non-exited threads corresponding to membermask have executed shfl.sync with the same qualifiers and same membermask value before resuming execution. Operand membermask specifies a 32-bit integer which is a mask indicating threads participating in barrier where the bit posit…
- 語法：

```ptx
shfl.sync.mode.b32  d[|p], a, b, c, membermask;

.mode = { .up, .down, .bfly, .idx };
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0.
- 目標架構：Requires sm_30 or higher.
- 範例：

```ptx
shfl.sync.up.b32  Ry|p, Rx, 0x1,  0x0, 0xffffffff;
```

### 9.7.8.7 prmt

- 官方摘要：Permute bytes from register pair.
- 說明（官方節錄）：Pick four arbitrary bytes from two 32-bit registers, and reassemble them into a 32-bit destination register. In the generic form (no mode specified), the permute control consists of four 4-bit selection values. The bytes in the two source registers are numbered from 0 to 7: {b, a} = {{b7, b6, b5, b4}, {b3, b2, b1, b0}}. For each byte in the target register, a 4-bit selection va…
- 語法：

```ptx
prmt.b32{.mode}  d, a, b, c;

.mode = { .f4e, .b4e, .rc8, .ecl, .ecr, .rc16 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：prmt requires sm_20 or higher.
- 範例：

```ptx
prmt.b32      r1, r2, r3, r4;
prmt.b32.f4e  r1, r2, r3, r4;
```

### 9.7.8.8 ld

- 官方摘要：Load a register variable from an addressable state space variable.
- 說明（官方節錄）：Load register variable d from the location specified by the source address operand a in specified state space. If no state space is given, perform the load using Generic Addressing. If no sub-qualifier is specified with .shared state space, then ::cta is assumed by default. Supported addressing modes for operand a and alignment requirements are described in Addresses as Operand…
- 語法：

```ptx
ld{.weak}{.ss}{.cop}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{.unified}{, cache-policy};

ld{.weak}{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{.unified}{, cache-policy};

ld.volatile{.ss}{.level::prefetch_size}{.vec}.type  d, [a];

ld.relaxed.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{, cache-policy};

ld.acquire.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{, cache-policy};

ld.mmio.relaxed.sys{.global}.type  d, [a];

.ss =                       { .const, .global, .local, .param{::entry, ::func}, .shared{::cta, ::cluster} };
.cop =                      { .ca, .cg, .cs, .lu, .cv };
.level::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
                              .L1::evict_first, .L1::evict_last, .L1::no_allocate };
.level::cache_hint =        { .L2::cache_hint };
.level::prefetch_size =     { .L2::64B, .L2::128B, .L2::256B }
.scope =                    { .cta, .cluster, .gpu, .sys };
.vec =                      { .v2, .v4 };
.type =                     { .b8, .b16, .b32, .b64, .b128,
                              .u8, .u16, .u32, .u64,
                              .s8, .s16, .s32, .s64,
                              .f32, .f64 };
```

- PTX ISA 版本：ld introduced in PTX ISA version 1.0. ld.volatile introduced in PTX ISA version 1.1. Generic addressing and cache operations introduced in PTX ISA version 2.0. Support for scope qualifier, .relaxed, .acquire, .weak qualifiers introduced in PTX ISA version 6.0. Support for generic addressing of .const space added in PTX ISA version 3.1. Support for .level::eviction_priority, .level::prefetch_size and .level::cache_hint qualifiers introduced in PTX ISA version 7.4. Support for .cluster scope quali
- 目標架構：ld.f64 requires sm_13 or higher. Support for scope qualifier, .relaxed, .acquire, .weak qualifiers require sm_70 or higher. Generic addressing requires sm_20 or higher. Cache operations require sm_20 or higher. Support for .level::eviction_priority qualifier requires sm_70 or higher. Support for .level::prefetch_size qualifier requires sm_75 or higher. Support for .L2::256B and .L2::cache_hint qualifiers requires sm_80 or higher. Support for .cluster scope qualifier requires sm_90 or higher. Sub
- 範例：

```ptx
ld.global.f32    d,[a];
ld.shared.v4.b32 Q,[p];
ld.const.s32     d,[p+4];
ld.local.b32     x,[p+-8]; // negative offset
ld.local.b64     x,[240];  // immediate address

ld.global.b16    %r,[fs];  // load .f16 data into 32-bit reg
cvt.f32.f16      %r,%r;    // up-convert f16 data to f32

ld.global.b32    %r0, [fs];     // load .f16x2 data in 32-bit reg
ld.global.b32    %r1, [fs + 4]; // load .f16x2 data in 32-bit reg
add.rn.f16x2     %d0, %r0, %r1; // addition of f16x2 data
ld.global.relaxed.gpu.u32 %r0, [gbl];
ld.shared.acquire.gpu.u32 %r1, [sh];
```

### 9.7.8.9 ld.global.nc

- 官方摘要：Load a register variable from global state space via non-coherent cache.
- 說明（官方節錄）：Load register variable d from the location specified by the source address operand a in the global state space, and optionally cache in non-coherent read-only cache.
- 語法：

```ptx
ld.global{.cop}.nc{.level::cache_hint}{.level::prefetch_size}.type                 d, [a]{, cache-policy};
ld.global{.cop}.nc{.level::cache_hint}{.level::prefetch_size}.vec.type             d, [a]{, cache-policy};

ld.global.nc{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}.type      d, [a]{, cache-policy};
ld.global.nc{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}.vec.type  d, [a]{, cache-policy};

.cop  =                     { .ca, .cg, .cs };     // cache operation
.level::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
                              .L1::evict_first, .L1::evict_last, .L1::no_allocate};
.level::cache_hint =        { .L2::cache_hint };
.level::prefetch_size =     { .L2::64B, .L2::128B, .L2::256B }
.vec  =                     { .v2, .v4 };
.type =                     { .b8, .b16, .b32, .b64, .b128,
                              .u8, .u16, .u32, .u64,
                              .s8, .s16, .s32, .s64,
                              .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 3.1. Support for .level::eviction_priority, .level::prefetch_size and .level::cache_hint qualifiers introduced in PTX ISA version 7.4. Support for .b128 type introduced in PTX ISA version 8.3.
- 目標架構：Requires sm_32 or higher. Support for .level::eviction_priority qualifier requires sm_70 or higher. Support for .level::prefetch_size qualifier requires sm_75 or higher. Support for .level::cache_hint qualifier requires sm_80 or higher. Support for .b128 type requires sm_70 or higher.
- 範例：

```ptx
ld.global.nc.f32           d, [a];
ld.gloal.nc.L1::evict_last.u32 d, [a];

createpolicy.fractional.L2::evict_last.b64 cache-policy, 0.5;
ld.global.nc.L2::cache_hint.f32  d, [a], cache-policy;

ld.global.nc.L2::64B.b32      d,  [a];     // Prefetch 64B to L2
ld.global.nc.L2::256B.f64     d,  [a];     // Prefetch 256B to L2

ld.global.nc.b128             d,  [a];
```

### 9.7.8.10 ldu

- 官方摘要：Load read-only data from an address that is common across threads in the warp.
- 說明（官方節錄）：Load read-only data into register variable d from the location specified by the source address operand a in the global state space, where the address is guaranteed to be the same across all threads in the warp. If no state space is given, perform the load using Generic Addressing. Supported addressing modes for operand a and alignment requirements are described in Addresses as …
- 語法：

```ptx
ldu{.ss}.type      d, [a];       // load from address
ldu{.ss}.vec.type  d, [a];       // vec load from address

.ss   = { .global };             // state space
.vec  = { .v2, .v4 };
.type = { .b8, .b16, .b32, .b64, .b128,
          .u8, .u16, .u32, .u64,
          .s8, .s16, .s32, .s64,
                     .f32, .f64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0. Support for .b128 type introduced in PTX ISA version 8.3.
- 目標架構：ldu.f64 requires sm_13 or higher. Support for .b128 type requires sm_70 or higher.
- 範例：

```ptx
ldu.global.f32    d,[a];
ldu.global.b32    d,[p+4];
ldu.global.v4.f32 Q,[p];
ldu.global.b128   d,[a];
```

### 9.7.8.11 st

- 官方摘要：Store data to an addressable state space variable.
- 說明（官方節錄）：Store the value of operand b in the location specified by the destination address operand a in specified state space. If no state space is given, perform the store using Generic Addressing. Stores to const memory are illegal. If no sub-qualifier is specified with .shared state space, then ::cta is assumed by default. Supported addressing modes for operand a and alignment requir…
- 語法：

```ptx
st{.weak}{.ss}{.cop}{.level::cache_hint}{.vec}.type   [a], b{, cache-policy};
st{.weak}{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.volatile{.ss}{.vec}.type                           [a], b;
st.relaxed.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.release.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.mmio.relaxed.sys{.global}.type         [a], b;

.ss =                       { .global, .local, .param{::func}, .shared{::cta, ::cluster} };
.level::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
                              .L1::evict_first, .L1::evict_last, .L1::no_allocate };
.level::cache_hint =        { .L2::cache_hint };
.cop =                      { .wb, .cg, .cs, .wt };
.sem =                      { .relaxed, .release };
.scope =                    { .cta, .cluster, .gpu, .sys };
.vec =                      { .v2, .v4 };
.type =                     { .b8, .b16, .b32, .b64, .b128,
                              .u8, .u16, .u32, .u64,
                              .s8, .s16, .s32, .s64,
                              .f32, .f64 };
```

- PTX ISA 版本：st introduced in PTX ISA version 1.0. st.volatile introduced in PTX ISA version 1.1. Generic addressing and cache operations introduced in PTX ISA version 2.0. Support for scope qualifier, .relaxed, .release, .weak qualifiers introduced in PTX ISA version 6.0. Support for .level::eviction_priority and .level::cache_hint qualifiers introduced in PTX ISA version 7.4. Support for .cluster scope qualifier introduced in PTX ISA version 7.8. Support for ::cta and ::cluster sub-qualifiers introduced in
- 目標架構：st.f64 requires sm_13 or higher. Support for scope qualifier, .relaxed, .release, .weak qualifiers require sm_70 or higher. Generic addressing requires sm_20 or higher. Cache operations require sm_20 or higher. Support for .level::eviction_priority qualifier requires sm_70 or higher. Support for .level::cache_hint qualifier requires sm_80 or higher. Support for .cluster scope qualifier requires sm_90 or higher. Sub-qualifier ::cta requires sm_30 or higher. Sub-qualifier ::cluster requires sm_90 
- 範例：

```ptx
st.global.f32    [a],b;
st.local.b32     [q+4],a;
st.global.v4.s32 [p],Q;
st.local.b32     [q+-8],a; // negative offset
st.local.s32     [100],r7; // immediate address

cvt.f16.f32      %r,%r;    // %r is 32-bit register
st.b16           [fs],%r;  // store lower
st.global.relaxed.sys.u32 [gbl], %r0;
st.shared.release.cta.u32 [sh], %r1;
st.global.relaxed.cluster.u32 [gbl], %r2;
st.shared::cta.release.cta.u32 [sh + 4], %r1;
st.shared::cluster.u32 [sh + 8], %r1;
st.global.mmio.relaxed.sys.u32 [gbl], %r1;
```

### 9.7.8.12 st.async

- 官方摘要：Asynchronous store operation on shared memory.
- 說明（官方節錄）：st.async is a non-blocking instruction which initiates an asynchronous store operation that stores the value specified by source operand b to the destination memory location specified by operand a. The modifier .completion_mechanism specifies that upon completion of the asynchronous operation, complete-tx operation, with completeCount argument equal to amount of data stored in …
- 語法：

```ptx
st.async{.weak}{.ss}{.completion_mechanism}{.vec}.type [a], b, [mbar];

.ss   =                 { .shared::cluster };
.type =                 { .b32, .b64,
                          .u32, .u64,
                          .s32, .s64,
                          .f32, .f64 };
.vec  =                 { .v2, .v4 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };
```

- PTX ISA 版本：Introduced in PTX ISA version 8.1.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [addr], b, [mbar_addr]
```

### 9.7.8.13 multimem.ld_reduce, multimem.st, multimem.red

- 官方摘要：The multimem.* operations operate on multimem addresses and accesses all of the multiple memory locations which the multimem address points to. Multimem addresses can only be accessed only by multimem.* operations. Accessing a multimem address with ld, st or any other memory operations results in undefined behavior. Refer to CUDA programming guide for creation and management of the multimem addres
- 說明（官方節錄）：Instruction multimem.ld_reduce performs the following operations: load operation on the multimem address a, which involves loading of data from all of the multiple memory locations pointed to by the multimem address a, reduction operation specified by .op on the multiple data loaded from the multimem address a. The result of the reduction operation in returned in register d. In…
- 語法：

```ptx
// Integer type:

multimem.ld_reduce{.ldsem}{.scope}{.ss}.op.type      d, [a];
multimem.st{.stsem}{.scope}{.ss}.type                [a], b;
multimem.red{.redsem}{.scope}{.ss}.op.type           [a], b;

.ss =       { .global }
.ldsem =    { .weak, .relaxed, .acquire }
.stsem =    { .weak, .relaxed, .release }
.redsem =   { .relaxed, .release }
.scope =    { .cta, .cluster, .gpu, .sys }
.op  =      { .min, .max, .add, .and, .or, .xor }
.type =     { .b32, .b64,  .u32, .u64, .s32, .s64 }

// Floating point type:

multimem.ld_reduce{.ldsem}{.scope}{.ss}.op{.acc_prec}{.vec}.type    d, [a];
multimem.st{.stsem}{.scope}{.ss}{.vec}.type                         [a], b;
multimem.red{.redsem}{.scope}{.ss}.redop{.vec}.type                 [a], b;

.ss =       { .global }
.ldsem =    { .weak, .relaxed, .acquire }
.stsem =    { .weak, .relaxed, .release }
.redsem =   { .relaxed, .release }
.scope =    { .cta, .cluster, .gpu, .sys }
.op  =      { .min, .max, .add }
.redop  =   { .add }
.acc_prec = { .acc::f32 }
.vec =      { .v2, .v4, .v8 }
.type=      { .f16, .f16x2, .bf16, .bf16x2, .f32, .f64 }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.1. Support for .acc::f32 qualifier introduced in PTX ISA version 8.2.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
multimem.ld_reduce.and.b32                    val1_b32, [addr1];
multimem.ld_reduce.acquire.gpu.global.add.u32 val2_u32, [addr2];

multimem.st.relaxed.gpu.b32                [addr3], val3_b32;
multimem.st.release.cta.global.u32         [addr4], val4_u32;

multimem.red.relaxed.gpu.max.f64           [addr5], val5_f64;
multimem.red.release.cta.global.add.v4.f32 [addr6], {val6, val7, val8, val9};
multimem.ld_reduce.add.acc::f32.v2.f16x2   {val_10, val_11}, [addr7];
```

### 9.7.8.14 prefetch, prefetchu

- 官方摘要：Prefetch line containing a generic address at a specified level of memory hierarchy, in specified state space.
- 說明（官方節錄）：The prefetch instruction brings the cache line containing the specified address in global or local memory state space into the specified cache level. If the .tensormap qualifier is specified then the prefetch instruction brings the cache line containing the specified address in the .const or .param memory state space for subsequent use by the cp.async.bulk.tensor instruction. I…
- 語法：

```ptx
prefetch{.space}.level                    [a];   // prefetch to data cache
prefetch.global.level::eviction_priority  [a];   // prefetch to data cache

prefetchu.L1  [a];             // prefetch to uniform cache

prefetch{.tensormap_space}.tensormap [a];  // prefetch the tensormap

.space =                    { .global, .local };
.level =                    { .L1, .L2 };
.level::eviction_priority = { .L2::evict_last, .L2::evict_normal };
.tensormap_space =          { .const, .param };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0. Support for .level::eviction_priority qualifier introduced in PTX ISA version 7.4. Support for the .tensormap qualifier is introduced in PTX ISA version 8.0.
- 目標架構：prefetch and prefetchu require sm_20 or higher. Support for .level::eviction_priority qualifier requires sm_80 or higher. Support for the .tensormap qualifier requires sm_90 or higher.
- 範例：

```ptx
prefetch.global.L1             [ptr];
prefetch.global.L2::evict_last [ptr];
prefetchu.L1  [addr];
prefetch.const.tensormap       [ptr];
```

### 9.7.8.15 applypriority

- 官方摘要：Apply the cache eviction priority to the specified address in the specified cache level.
- 說明（官方節錄）：The applypriority instruction applies the cache eviction priority specified by the .level::eviction_priority qualifier to the address range [a..a+size) in the specified cache level. If no state space is specified then Generic Addressing is used. If the specified address does not fall within the address window of .global state space then the behavior is undefined. The operand si…
- 語法：

```ptx
applypriority{.global}.level::eviction_priority  [a], size;

.level::eviction_priority = { .L2::evict_normal };
```

- PTX ISA 版本：Introduced in PTX ISA version 7.4.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
applypriority.global.L2::evict_normal [ptr], 128;
```

### 9.7.8.16 discard

- 官方摘要：Invalidate the data in cache at the specified address and cache level.
- 說明（官方節錄）：The discard instruction invalidates the data at the address range [a .. a + (size - 1)] in the cache level specified by the .level qualifier without writing back the data in the cache to the memory. Therefore after the discard operation, the data at the address range [a .. a+ (size - 1)] has undetermined value. The operand size is an integer constant that specifies the amount o…
- 語法：

```ptx
discard{.global}.level  [a], size;

.level = { .L2 };
```

- PTX ISA 版本：Introduced in PTX ISA version 7.4.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
discard.global.L2 [ptr], 128;
```

### 9.7.8.17 createpolicy

- 官方摘要：Create a cache eviction policy for the specified cache level.
- 說明（官方節錄）：The createpolicy instruction creates a cache eviction policy for the specified cache level in an opaque 64-bit register specified by the destination operand cache-policy. The cache eviction policy specifies how cache eviction priorities are applied to global memory addresses used in memory operations with .level::cache_hint qualifier. There are two types of cache eviction polic…
- 語法：

```ptx
// Range-based policy
createpolicy.range{.global}.level::primary_priority{.level::secondary_priority}.b64
                                   cache-policy, [a], primary-size, total-size;

// Fraction-based policy
createpolicy.fractional.level::primary_priority{.level::secondary_priority}.b64
                                   cache-policy{, fraction};

// Converting the access property from CUDA APIs
createpolicy.cvt.L2.b64            cache-policy, access-property;

.level::primary_priority =   { .L2::evict_last, .L2::evict_normal,
                               .L2::evict_first, .L2::evict_unchanged };
.level::secondary_priority = { .L2::evict_first, .L2::evict_unchanged };
```

- PTX ISA 版本：Introduced in PTX ISA version 7.4.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
createpolicy.fractional.L2::evict_last.b64                      policy, 1.0;
createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64  policy, 0.5;

createpolicy.range.L2::evict_last.L2::evict_first.b64
                                            policy, [ptr], 0x100000, 0x200000;

// access-prop is created by CUDA APIs.
createpolicy.cvt.L2.b64 policy, access-prop;
```

### 9.7.8.18 isspacep

- 官方摘要：Query whether a generic address falls within a specified state space window.
- 說明（官方節錄）：Write predicate register p with 1 if generic address a falls within the specified state space window and with 0 otherwise. Destination p has type .pred; the source address operand must be of type .u32 or .u64. isspacep.param{::entry} returns 1 if the generic address falls within the window of Kernel Function Parameters, otherwise returns 0. If .param is specified without any su…
- 語法：

```ptx
isspacep.space  p, a;    // result is .pred

.space = { const, .global, .local, .shared{::cta, ::cluster}, .param{::entry} };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0. isspacep.const introduced in PTX ISA version 3.1. isspacep.param introduced in PTX ISA version 7.7. Support for ::cta and ::cluster sub-qualifiers introduced in PTX ISA version 7.8. Support for sub-qualifier ::entry on .param space introduced in PTX ISA version 8.3.
- 目標架構：isspacep requires sm_20 or higher. isspacep.param{::entry} requires sm_70 or higher. Sub-qualifier ::cta requires sm_30 or higher. Sub-qualifier ::cluster requires sm_90 or higher.
- 範例：

```ptx
isspacep.const           iscnst, cptr;
isspacep.global          isglbl, gptr;
isspacep.local           islcl,  lptr;
isspacep.shared          isshrd, sptr;
isspacep.param::entry    isparam, pptr;
isspacep.shared::cta     isshrdcta, sptr;
isspacep.shared::cluster ishrdany sptr;
```

### 9.7.8.19 cvta

- 官方摘要：Convert address from .const, Kernel Function Parameters (.param), .global, .local, or .shared state space to generic, or vice-versa. Take the generic address of a variable declared in .const, Kernel Function Parameters (.param), .global, .local, or .shared state space.
- 說明（官方節錄）：Convert a const, Kernel Function Parameters (.param), global, local, or shared address to a generic address, or vice-versa. The source and destination addresses must be the same size. Use cvt.u32.u64 or cvt.u64.u32 to truncate or zero-extend addresses. For variables declared in .const, Kernel Function Parameters (.param), .global, .local, or .shared state space, the generic add…
- 語法：

```ptx
// convert const, global, local, or shared address to generic address
cvta.space.size  p, a;        // source address in register a
cvta.space.size  p, var;      // get generic address of var
cvta.space.size  p, var+imm;  // generic address of var+offset

// convert generic address to const, global, local, or shared address
cvta.to.space.size  p, a;

.space = { .const, .global, .local, .shared{::cta, ::cluster}, .param{::entry} };
.size  = { .u32, .u64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 2.0. cvta.const and cvta.to.const introduced in PTX ISA version 3.1. cvta.param and cvta.to.param introduced in PTX ISA version 7.7. Note: The current implementation does not allow generic pointers to const space variables in programs that contain pointers to constant buffers passed as kernel parameters. Support for ::cta and ::cluster sub-qualifiers introduced in PTX ISA version 7.8. Support for sub-qualifier ::entry on .param space introduced in PTX ISA version 8.
- 目標架構：cvta requires sm_20 or higher. cvta.param{::entry} and cvta.to.param{::entry} requires sm_70 or higher. Sub-qualifier ::cta requires sm_30 or higher. Sub-qualifier ::cluster requires sm_90 or higher.
- 範例：

```ptx
cvta.const.u32   ptr,cvar;
cvta.local.u32   ptr,lptr;
cvta.shared::cta.u32  p,As+4;
cvta.shared::cluster.u32 ptr, As;
cvta.to.global.u32  p,gptr;
cvta.param.u64   ptr,pvar;
cvta.to.param::entry.u64  epptr, ptr;
```

### 9.7.8.20 cvt

- 官方摘要：Convert a value from one type to another.
- 說明（官方節錄）：Convert between different types and sizes. For .f16x2 and .bf16x2 instruction type, two inputs a and b of .f32 type are converted into .f16 or .bf16 type and the converted values are packed in the destination register d, such that the value converted from input a is stored in the upper half of d and the value converted from input b is stored in the lower half of d For .f16x2 in…
- 語法：

```ptx
cvt{.irnd}{.ftz}{.sat}.dtype.atype         d, a;  // integer rounding
cvt{.frnd}{.ftz}{.sat}.dtype.atype         d, a;  // fp rounding
cvt.frnd2{.relu}{.satfinite}.f16.f32       d, a;
cvt.frnd2{.relu}{.satfinite}.f16x2.f32     d, a, b;
cvt.frnd2{.relu}{.satfinite}.bf16.f32      d, a;
cvt.frnd2{.relu}{.satfinite}.bf16x2.f32    d, a, b;
cvt.rna{.satfinite}.tf32.f32               d, a;
cvt.frnd2{.relu}.tf32.f32                  d, a;
cvt.rn.satfinite{.relu}.f8x2type.f32       d, a, b;
cvt.rn.satfinite{.relu}.f8x2type.f16x2     d, a;
cvt.rn.{.relu}.f16x2.f8x2type              d, a;

.irnd   = { .rni, .rzi, .rmi, .rpi };
.frnd   = { .rn,  .rz,  .rm,  .rp  };
.frnd2  = { .rn,  .rz };
.dtype = .atype = { .u8,   .u16, .u32, .u64,
                    .s8,   .s16, .s32, .s64,
                    .bf16, .f16, .f32, .f64 };
.f8x2type = { .e4m3x2, .e5m2x2 };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. .relu modifier and {.f16x2, .bf16, .bf16x2, .tf32} destination formats introduced in PTX ISA version 7.0. cvt.bf16.{u8/s8/u16/s16/u32/s32/u64/s64/f16/f64/bf16}, cvt.{u8/s8/u16/s16/u32/s32/u64/s64/f16/f64}.bf16, and cvt.tf32.f32.{relu}.{rn/rz} introduced in PTX ISA 7.8. cvt with .e4m3x2/.e5m2x2 for sm_90 or higher introduced in PTX ISA version 7.8. cvt.satfinite.{e4m3x2, e5m2x2}.{f32, f16x2} for sm_90 or higher introduced in PTX ISA version 7.8. cvt with .e4m3x2
- 目標架構：cvt to or from .f64 requires sm_13 or higher. .relu modifier and {.f16x2, .bf16, .bf16x2, .tf32} destination formats require sm_80 or higher. cvt.bf16.{u8/s8/u16/s16/u32/s32/u64/s64/f16/f64/bf16}, cvt.{u8/s8/u16/s16/u32/s32/u64/s64/f16/f64}.bf16, and cvt.tf32.f32.{relu}.{rn/rz} require sm_90 or higher. cvt with .e4m3x2/.e5m2x2 requires sm89 or higher. cvt.satfinite.{e4m3x2, e5m2x2}.{f32, f16x2} requires sm_89 or higher.
- 範例：

```ptx
cvt.f32.s32 f,i;
cvt.s32.f64 j,r;     // float-to-int saturates by default
cvt.rni.f32.f32 x,y; // round to nearest int, result is fp
cvt.f32.f32 x,y;     // note .ftz behavior for sm_1x targets
cvt.rn.relu.f16.f32      b, f;        // result is saturated with .relu saturation mode
cvt.rz.f16x2.f32         b1, f, f1;   // convert two fp32 values to packed fp16 outputs
cvt.rn.relu.satfinite.f16x2.f32    b1, f, f1;   // convert two fp32 values to packed fp16 outputs with .relu saturation on each output
cvt.rn.bf16.f32          b, f;        // convert fp32 to bf16
cvt.rz.relu.satfinite.bf16.f3 2    b, f;        // convert fp32 to bf16 with .relu and .satfinite saturation
cvt.rz.satfinite.bf16x2.f32        b1, f, f1;   // convert two fp32 values to packed bf16 outputs
cvt.rn.relu.bf16x2.f32   b1, f, f1;   // convert two fp32 values to packed bf16 outputs with .relu saturation on each output
cvt.rna.satfinite.tf32.f32         b1, f;       // convert fp32 to tf32 format
cvt.rn.relu.tf32.f32     d, a;        // convert fp32 to tf32 format
cvt.f64.bf16.rp          f, b;        // convert bf16 to f64 format
```

### 9.7.8.21 cvt.pack

- 官方摘要：Convert two integer values from one integer type to another and pack the results.
- 說明（官方節錄）：Convert two 32-bit integers a and b into specified type and pack the results into d. Destination d is an unsigned 32-bit integer. Source operands a and b are integers of type .abType and the source operand c is an integer of type .cType. The inputs a and b are converted to values of type specified by .convertType with saturation and the results after conversion are packed into …
- 語法：

```ptx
cvt.pack.sat.convertType.abType  d, a, b;
    .convertType  = { .u16, .s16 }
    .abType       = { .s32 }

cvt.pack.sat.convertType.abType.cType  d, a, b, c;
    .convertType  = { .u2, .s2, .u4, .s4, .u8, .s8 }
    .abType       = { .s32 }
    .cType        = { .b32 }
```

- PTX ISA 版本：Introduced in PTX ISA version 6.5.
- 目標架構：Requires sm_72 or higher. Sub byte types (.u4/.s4 and .u2/.s2) requires sm_75 or higher.
- 範例：

```ptx
cvt.pack.sat.s16.s32      %r1, %r2, %r3;           // 32-bit to 16-bit conversion
cvt.pack.sat.u8.s32.b32   %r4, %r5, %r6, 0;        // 32-bit to 8-bit conversion
cvt.pack.sat.u8.s32.b32   %r7, %r8, %r9, %r4;      // %r7 = { %r5, %r6, %r8, %r9 }
cvt.pack.sat.u4.s32.b32   %r10, %r12, %r13, %r14;  // 32-bit to 4-bit conversion
cvt.pack.sat.s2.s32.b32   %r15, %r16, %r17, %r18;  // 32-bits to 2-bit conversion
```

### 9.7.8.22 mapa

- 官方摘要：Map the address of the shared variable in the target CTA.
- 說明（官方節錄）：Get address in the CTA specified by operand b which corresponds to the address specified by operand a. Instruction type .type indicates the type of the destination operand d and the source operand a. When space is .shared::cluster, source a is either a shared memory variable or a register containing a valid shared memory address and register d contains a shared memory address. …
- 語法：

```ptx
mapa{.space}.type          d, a, b;

// Maps shared memory address in register a into CTA b.
mapa.shared::cluster.type  d, a, b;

// Maps shared memory variable into CTA b.
mapa.shared::cluster.type  d, sh, b;

// Maps shared memory variable into CTA b.
mapa.shared::cluster.type  d, sh + imm, b;

// Maps generic address in register a into CTA b.
mapa.type                  d, a, b;

.space = { .shared::cluster }
.type  = { .u32, .u64 }
```

- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
mapa.shared::cluster.u64 d1, %reg1, cta;
mapa.shared::cluster.u32 d2, sh, 3;
mapa.u64                 d3, %reg2, cta;
```

### 9.7.8.23 getctarank

- 官方摘要：Generate the CTA rank of the address.
- 說明（官方節錄）：Write the destination register d with the rank of the CTA which contains the address specified in operand a. Instruction type .type indicates the type of source operand a. When space is .shared::cluster, source a is either a shared memory variable or a register containing a valid shared memory address. When the optional qualifier .space is not specified, a is a register contain…
- 語法：

```ptx
getctarank{.space}.type d, a;

// Get cta rank from source shared memory address in register a.
getctarank.shared::cluster.type d, a;

// Get cta rank from shared memory variable.
getctarank.shared::cluster.type d, var;

// Get cta rank from shared memory variable+offset.
getctarank.shared::cluster.type d, var + imm;

// Get cta rank from generic address of shared memory variable in register a.
getctarank.type d, a;

.space = { .shared::cluster }
.type  = { .u32, .u64 }
```

- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
getctarank.shared::cluster.u32 d1, addr;
getctarank.shared::cluster.u64 d2, sh + 4;
getctarank.u64                 d3, src;
```

### 9.7.8.24 Asynchronous copy

> 概念說明（官方節錄）：An asynchronous copy operation performs the underlying operation asynchronously in the background, thus allowing the issuing threads to perform subsequent tasks. An asynchronous copy operation can be a bulk operation that operates on a large amount of data, or a non-bulk operation that operates on smaller sized data. The amount of data handled by a bulk asynchronous operation must be a multiple of 16 bytes.

#### 9.7.8.24.1 Completion Mechanisms for Asynchronous Copy Operations

> 概念說明（官方節錄）：A thread must explicitly wait for the completion of an asynchronous copy operation in order to access the result of the operation. Once an asynchronous copy operation is initiated, modifying the source memory location or reading from the destination memory location before the asynchronous operation completes, will cause unpredictable results. This section describes two asynchronous copy operation completion mechanisms supported in PTX: Async-group mechanism and mbarrier-based mechanism.

#### 9.7.8.24.2 Async Proxy

> 概念說明（官方節錄）：The cp{.reduce}.async.bulk operations are performed in the asynchronous proxy (or async proxy). Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async proxy, fence.proxy.async should be used to synchronize memory between generic proxy and the async proxy.

#### 9.7.8.24.3 cp.async

- 官方摘要：Initiates an asynchronous copy operation from one state space to another.
- 說明（官方節錄）：cp.async is a non-blocking instruction which initiates an asynchronous copy operation of data from the location specified by source address operand src to the location specified by destination address operand dst. Operand src specifies a location in the global state space and dst specifies a location in the shared state space. Operand cp-size is an integer constant which specif…
- 語法：

```ptx
cp.async.ca.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], cp-size{, src-size}{, cache-policy} ;
cp.async.cg.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], 16{, src-size}{, cache-policy} ;
cp.async.ca.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], cp-size{, ignore-src}{, cache-policy} ;
cp.async.cg.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], 16{, ignore-src}{, cache-policy} ;

.level::cache_hint =     { .L2::cache_hint }
.level::prefetch_size =  { .L2::64B, .L2::128B, .L2::256B }
cp-size =                { 4, 8, 16 }
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. Support for .level::cache_hint and .level::prefetch_size qualifiers introduced in PTX ISA version 7.4. Support for ignore-src operand introduced in PTX ISA version 7.5. Support for sub-qualifier ::cta introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_80 or higher. Sub-qualifier ::cta requires sm_30 or higher.
- 範例：

```ptx
cp.async.ca.shared.global  [shrd],    [gbl + 4], 4;
cp.async.ca.shared::cta.global  [%r0 + 8], [%r1],     8;
cp.async.cg.shared.global  [%r2],     [%r3],     16;

cp.async.cg.shared.global.L2::64B   [%r2],      [%r3],     16;
cp.async.cg.shared.global.L2::128B  [%r0 + 16], [%r1],     16;
cp.async.cg.shared.global.L2::256B  [%r2 + 32], [%r3],     16;

createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 cache-policy, 0.25;
cp.async.ca.shared.global.L2::cache_hint [%r2], [%r1], 4, cache-policy;

cp.async.ca.shared.global                   [shrd], [gbl], 4, p;
cp.async.cg.shared.global.L2::cache_hint   [%r0], [%r2], 16, q, cache-policy;
```

#### 9.7.8.24.4 cp.async.commit_group

- 官方摘要：Commits all prior initiated but uncommitted cp.async instructions into a cp.async-group.
- 說明（官方節錄）：cp.async.commit_group instruction creates a new cp.async-group per thread and batches all prior cp.async instructions initiated by the executing thread but not committed to any cp.async-group into the new cp.async-group. If there are no uncommitted cp.async instructions then cp.async.commit_group results in an empty cp.async-group. An executing thread can wait for the completio…
- 語法：

```ptx
cp.async.commit_group ;
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
// Example 1:
cp.async.ca.shared.global [shrd], [gbl], 4;
cp.async.commit_group ; // Marks the end of a cp.async group

// Example 2:
cp.async.ca.shared.global [shrd1],   [gbl1],   8;
cp.async.ca.shared.global [shrd1+8], [gbl1+8], 8;
cp.async.commit_group ; // Marks the end of cp.async group 1

cp.async.ca.shared.global [shrd2],    [gbl2],    16;
cp.async.cg.shared.global [shrd2+16], [gbl2+16], 16;
cp.async.commit_group ; // Marks the end of cp.async group 2
```

#### 9.7.8.24.5 cp.async.wait_group / cp.async.wait_all

- 官方摘要：Wait for completion of prior asynchronous copy operations.
- 說明（官方節錄）：cp.async.wait_group instruction will cause executing thread to wait till only N or fewer of the most recent cp.async-groups are pending and all the prior cp.async-groups committed by the executing threads are complete. For example, when N is 0, the executing thread waits on all the prior cp.async-groups to complete. Operand N is an integer constant. cp.async.wait_all is equival…
- 語法：

```ptx
cp.async.wait_group N;
cp.async.wait_all ;
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
// Example of .wait_all:
cp.async.ca.shared.global [shrd1], [gbl1], 4;
cp.async.cg.shared.global [shrd2], [gbl2], 16;
cp.async.wait_all;  // waits for all prior cp.async to complete

// Example of .wait_group :
cp.async.ca.shared.global [shrd3], [gbl3], 8;
cp.async.commit_group;  // End of group 1

cp.async.cg.shared.global [shrd4], [gbl4], 16;
cp.async.commit_group;  // End of group 2

cp.async.cg.shared.global [shrd5], [gbl5], 16;
cp.async.commit_group;  // End of group 3
```

#### 9.7.8.24.6 cp.async.bulk

- 官方摘要：Initiates an asynchronous copy operation from one state space to another.
- 說明（官方節錄）：cp.async.bulk is a non-blocking instruction which initiates an asynchronous bulk-copy operation from the location specified by source address operand srcMem to the location specified by destination address operand dstMem. The direction of bulk-copy is from the state space specified by the .src modifier to the state space specified by the .dst modifiers. The 32-bit operand size …
- 語法：

```ptx
cp.async.bulk.dst.src.completion_mechanism{.multicast}{.level::cache_hint}
                      [dstMem], [srcMem], size, [mbar] {, ctaMask} {, cache-policy}

.dst =                  { .shared::cluster }
.src =                  { .global }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.level::cache_hint =    { .L2::cache_hint }
.multicast =            { .multicast::cluster  }


cp.async.bulk.dst.src.completion_mechanism [dstMem], [srcMem], size, [mbar]

.dst =                  { .shared::cluster }
.src =                  { .shared::cta }
.completion_mechanism = { .mbarrier::complete_tx::bytes }


cp.async.bulk.dst.src.completion_mechanism{.level::cache_hint} [dstMem], [srcMem], size {, cache-policy}

.dst =                  { .global }
.src =                  { .shared::cta }
.completion_mechanism = { .bulk_group }
.level::cache_hint =    { .L2::cache_hint }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher. .multicast::cluster qualifier advised to be used with .target sm_90a.
- 範例：

```ptx
// .global -> .shared::cluster:
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [dstMem], [srcMem], size, [mbar];

cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
                                             [dstMem], [srcMem], size, [mbar], ctaMask;

cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint
                                             [dstMem], [srcMem], size, [mbar], cache-policy;


// .shared::cta -> .shared::cluster (strictly remote):
cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [dstMem], [srcMem], size, [mbar];

// .shared::cta -> .global:
```

#### 9.7.8.24.7 cp.reduce.async.bulk

- 官方摘要：Initiates an asynchronous reduction operation.
- 說明（官方節錄）：cp.reduce.async.bulk is a non-blocking instruction which initiates an asynchronous reduction operation on an array of memory locations specified by the destination address operand dstMem with the source array whose location is specified by the source address operand srcMem. The size of the source and the destination array must be the same and is specified by the operand size. E…
- 語法：

```ptx
cp.reduce.async.bulk.dst.src.completion_mechanism.redOp.type
              [dstMem], [srcMem], size, [mbar]

.dst =                  { .shared::cluster }
.src =                  { .shared::cta }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.redOp=                 { .and, .or, .xor,
                          .add, .inc, .dec,
                          .min, .max }
.type =                 { .b32, .u32, .s32, .b64, .u64 }


cp.reduce.async.bulk.dst.src.completion_mechanism{.level::cache_hint}.redOp.type
               [dstMem], [srcMem], size{, cache-policy}

.dst =                  { .global      }
.src =                  { .shared::cta }
.completion_mechanism = { .bulk_group }
.level::cache_hint    = { .L2::cache_hint }
.redOp=                 { .and, .or, .xor,
                          .add, .inc, .dec,
                          .min, .max }
.type =                 { .f16, .bf16, .b32, .u32, .s32, .b64, .u64, .s64, .f32, .f64 }


cp.reduce.async.bulk.dst.src.completion_mechanism{.level::cache_hint}.add.noftz.type
               [dstMem], [srcMem], size{, cache-policy}
.dst  =                 { .global }
.src  =                 { .shared::cta }
.completion_mechanism = { .bulk_group }
.type =                 { .f16, .bf16 }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
cp.reduce.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes.add.u64
                                                                  [dstMem], [srcMem], size, [mbar];

cp.reduce.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes.min.s32
                                                                  [dstMem], [srcMem], size, [mbar];

cp.reduce.async.bulk.global.shared::cta.bulk_group.min.f16 [dstMem], [srcMem], size;

cp.reduce.async.bulk.global.shared::cta.bulk_group.L2::cache_hint.xor.s32 [dstMem], [srcMem], size, policy;

cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [dstMem], [srcMem], size;
```

#### 9.7.8.24.8 cp.async.bulk.prefetch

- 官方摘要：Provides a hint to the system to initiate the asynchronous prefetch of data to the cache.
- 說明（官方節錄）：cp.async.bulk.prefetch is a non-blocking instruction which may initiate an asynchronous prefetch of data from the location specified by source address operand srcMem, in .src statespace, to the L2 cache. The 32-bit operand size specifies the amount of memory to be prefetched in terms of number of bytes. size must be a multiple of 16. If the value is not a multiple of 16, then t…
- 語法：

```ptx
cp.async.bulk.prefetch.L2.src{.level::cache_hint}   [srcMem], size {, cache-policy}

.src =                { .global }
.level::cache_hint =  { .L2::cache_hint }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
cp.async.bulk.prefetch.L2.global                 [srcMem], size;

cp.async.bulk.prefetch.L2.global.L2::cache_hint  [srcMem], size, policy;
```

#### 9.7.8.24.9 cp.async.bulk.tensor

- 官方摘要：Initiates an asynchronous copy operation on the tensor data from one state space to another.
- 說明（官方節錄）：cp.async.bulk.tensor is a non-blocking instruction which initiates an asynchronous copy operation of tensor data from the location in .src state space to the location in the .dst state space. The operand dstMem specifies the location in the .dst state space into which the tensor data has to be copied and srcMem specifies the location in the .src state space from which the tenso…
- 語法：

```ptx
// global -> shared::cluster:
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.multicast}{.level::cache_hint}
                                   [dstMem], [tensorMap, tensorCoords], [mbar]{, im2colOffsets}
                                   {, ctaMask} {, cache-policy}

.dst =                  { .shared::cluster }
.src =                  { .global }
.dim =                  { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.load_mode =            { .tile, .im2col }
.level::cache_hint =    { .L2::cache_hint }
.multicast =            { .multicast::cluster  }


// shared::cta -> global:
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.level::cache_hint}
                                   [tensorMap, tensorCoords], [srcMem] {, cache-policy}

.dst =                  { .global }
.src =                  { .shared::cta }
.dim =                  { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .bulk_group }
.load_mode =            { .tile, .im2col_no_offs }
.level::cache_hint =    { .L2::cache_hint }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher. .multicast::cluster qualifier advised to be used with .target sm_90a.
- 範例：

```ptx
.reg .b16 ctaMask;
.reg .u16 i2cOffW, i2cOffH, i2cOffD;
.reg .b64 l2CachePolicy;

cp.async.bulk.tensor.1d.shared::cluster.global.tile  [sMem0], [tensorMap0, {tc0}], [mbar0];

@p cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
                     [sMem1], [tensorMap1, {tc0, tc1}], [mbar2], ctaMask;

@p cp.async.bulk.tensor.5d.shared::cluster.global.im2col.mbarrier::complete_tx::bytes
                     [sMem2], [tensorMap2, {tc0, tc1, tc2, tc3, tc4}], [mbar2], {i2cOffW, i2cOffH, i2cOffD};

@p cp.async.bulk.tensor.3d.im2col.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint
                     [sMem3], [tensorMap3, {tc0, tc1, tc2}], [mbar3], {i2cOffW}, policy;
```

#### 9.7.8.24.10 cp.reduce.async.bulk.tensor

- 官方摘要：Initiates an asynchronous reduction operation on the tensor data.
- 說明（官方節錄）：cp.reduce.async.bulk.tensor is a non-blocking instruction which initiates an asynchronous reduction operation of tensor data in the .dst state space with tensor data in the .src state space. The operand srcMem specifies the location of the tensor data in the .src state space using which the reduction operation has to be performed. The operand tensorMap is the generic address of…
- 語法：

```ptx
// shared::cta -> global:
cp.reduce.async.bulk.tensor.dim.dst.src.redOp{.load_mode}.completion_mechanism{.level::cache_hint}
                                          [tensorMap, tensorCoords], [srcMem] {,cache-policy}

.dst =                  { .global }
.src =                  { .shared::cta }
.dim =                  { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .bulk_group }
.load_mode =            { .tile, .im2col_no_offs }
.redOp =                { .add, .min, .max, .inc, .dec, .and, .or, .xor}
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
cp.reduce.async.bulk.tensor.1d.global.shared::cta.add.tile.bulk_group
                                             [tensorMap0, {tc0}], [sMem0];

cp.reduce.async.bulk.tensor.2d.global.shared::cta.and.bulk_group.L2::cache_hint
                                             [tensorMap1, {tc0, tc1}], [sMem1] , policy;

cp.reduce.async.bulk.tensor.3d.global.shared::cta.xor.im2col.bulk_group
                                             [tensorMap2, {tc0, tc1, tc2}], [sMem2]
```

#### 9.7.8.24.11 cp.async.bulk.prefetch.tensor

- 官方摘要：Provides a hint to the system to initiate the asynchronous prefetch of tensor data to the cache.
- 說明（官方節錄）：cp.async.bulk.prefetch.tensor is a non-blocking instruction which may initiate an asynchronous prefetch of tensor data from the location in .src statespace to the L2 cache. The operand tensorMap is the generic address of the opaque tensor-map object which resides either in .param space or .const space or .global space. The operand tensorMap specifies the properties of the tenso…
- 語法：

```ptx
// global -> shared::cluster:
cp.async.bulk.prefetch.tensor.dim.L2.src{.load_mode}{.level::cache_hint} [tensorMap, tensorCoords]
                                                             {, im2colOffsets } {, cache-policy}

.src =                { .global }
.dim =                { .1d, .2d, .3d, .4d, .5d }
.load_mode =          { .tile, .im2col }
.level::cache_hint =  { .L2::cache_hint }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.reg .b16 ctaMask;
.reg .u16 i2cOffW, i2cOffH, i2cOffD;
.reg .b64 l2CachePolicy;

cp.async.bulk.prefetch.tensor.1d.L2.global.tile  [tensorMap0, {tc0}];

@p cp.async.bulk.prefetch.tensor.2d.L2.global    [tensorMap1, {tc0, tc1}];

@p cp.async.bulk.prefetch.tensor.5d.L2.global.im2col
                      [tensorMap2, {tc0, tc1, tc2, tc3, tc4}], {i2cOffW, i2cOffH, i2cOffD};

@p cp.async.bulk.prefetch.tensor.3d.L2.global.im2col.L2::cache_hint
                      [tensorMap3, {tc0, tc1, tc2}], {i2cOffW}, policy;
```

#### 9.7.8.24.12 cp.async.bulk.commit_group

- 官方摘要：Commits all prior initiated but uncommitted cp.async.bulk instructions into a cp.async.bulk-group.
- 說明（官方節錄）：cp.async.bulk.commit_group instruction creates a new per-thread bulk async-group and batches all prior cp{.reduce}.async.bulk.{.prefetch}{.tensor} instructions satisfying the following conditions into the new bulk async-group: The prior cp{.reduce}.async.bulk.{.prefetch}{.tensor} instructions use bulk_group based completion mechanism, and They are initiated by the executing thr…
- 語法：

```ptx
cp.async.bulk.commit_group;
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
cp.async.bulk.commit_group;
```

#### 9.7.8.24.13 cp.async.bulk.wait_group

- 官方摘要：Wait for completion of bulk async-groups.
- 說明（官方節錄）：cp.async.bulk.wait_group instruction will cause the executing thread to wait until only N or fewer of the most recent bulk async-groups are pending and all the prior bulk async-groups committed by the executing threads are complete. For example, when N is 0, the executing thread waits on all the prior bulk async-groups to complete. Operand N is an integer constant. By default, …
- 語法：

```ptx
cp.async.bulk.wait_group{.read} N;
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
cp.async.bulk.wait_group.read   0;
cp.async.bulk.wait_group        2;
```

### 9.7.8.25 tensormap.replace

- 官方摘要：Modifies the field of a tensor-map object.
- 說明（官方節錄）：The tensormap.replace instruction replaces the field, specified by .field qualifier, of the tensor-map object at the location specified by the address operand addr with a new value. The new value is specified by the argument new_val. Qualifier .mode specifies the mode of the tensor-map object located at the address operand addr. Instruction type .b1024 indicates the size of the…
- 語法：

```ptx
tensormap.replace.mode.field1{.ss}.b1024.type  [addr], new_val;
tensormap.replace.mode.field2{.ss}.b1024.type  [addr], ord, new_val;
tensormap.replace.mode.field3{.ss}.b1024.type  [addr], new_val;

.mode    = { .tile }
.field1  = { .global_address, .rank }
.field2  = { .box_dim, .global_dim, .global_stride, .element_stride  }
.field3  = { .elemtype,  .interleave_layout, .swizzle_mode, .fill_mode }
.ss      = { .global, .shared::cta }
.type    = { .b32, .b64 }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.3.
- 目標架構：Requires sm_90a.
- 範例：

```ptx
tensormap.replace.tile.global_address.shared::cta.b1024.b64   [sMem], new_val;
```

