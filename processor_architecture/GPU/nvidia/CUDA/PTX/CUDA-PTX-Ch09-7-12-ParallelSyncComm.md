---
title: PTX ISA Ch09.7.12 - 平行同步與通訊
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: bar/barrier、barrier.cluster、membar/fence、atom、red、vote、match、redux、mbarrier、elect.sync、griddepcontrol、activemask
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - sync
  - barrier
  - atomics
  - warp
  - mbarrier
---

# 9.7.12 Parallel Synchronization and Communication Instructions

> 官方章節：9.7.12. Parallel Synchronization and Communication Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`bar`/`barrier`、`barrier.cluster`、`membar`/`fence`、`atom`、`red`、`vote`、`match`、`redux`、`mbarrier`、`elect.sync`、`griddepcontrol`、`activemask`、`shfl` 等 warp／CTA／cluster／grid 同步與通訊。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.12.1 bar, barrier\|bar, barrier]] | Performs barrier synchronization and communication within a CTA. Each CTA instance has sixteen barriers numbered 0..15. |
| [[#9.7.12.2 bar.warp.sync\|bar.warp.sync]] | Barrier synchronization for threads in a warp. |
| [[#9.7.12.3 barrier.cluster\|barrier.cluster]] | Barrier synchronization within a cluster. |
| [[#9.7.12.4 membar/fence\|membar/fence]] | Enforce an ordering of memory operations. |
| [[#9.7.12.5 atom\|atom]] | Atomic reduction operations for thread-to-thread communication. |
| [[#9.7.12.6 red\|red]] | Reduction operations on global and shared memory. |
| [[#9.7.12.7 red.async\|red.async]] | Asynchronous reduction operation on shared memory. |
| [[#9.7.12.8 vote (deprecated)\|vote (deprecated)]] | The vote instruction without a .sync qualifier is deprecated in PTX ISA version 6.0. |
| [[#9.7.12.9 vote.sync\|vote.sync]] | vote.sync will cause executing thread to wait until all non-exited threads corresponding to membermask have executed vote.sync with the same |
| [[#9.7.12.10 match.sync\|match.sync]] | Broadcast and compare a value across threads in warp. |
| [[#9.7.12.11 activemask\|activemask]] | Queries the active threads within a warp. |
| [[#9.7.12.12 redux.sync\|redux.sync]] | Perform reduction operation on the data from each predicated active thread in the thread group. |
| [[#9.7.12.13 griddepcontrol\|griddepcontrol]] | Control execution of dependent grids. |
| [[#9.7.12.14 elect.sync\|elect.sync]] | Elect a leader thread from a set of threads. |
| [[#9.7.12.15.9 mbarrier.init\|mbarrier.init]] | Initialize the mbarrier object. |
| [[#9.7.12.15.10 mbarrier.inval\|mbarrier.inval]] | Invalidates the mbarrier object. |
| [[#9.7.12.15.11 mbarrier.expect_tx\|mbarrier.expect_tx]] | Perfoms expect-tx operation on the mbarrier object. |
| [[#9.7.12.15.12 mbarrier.complete_tx\|mbarrier.complete_tx]] | Perfoms complete-tx operation on the mbarrier object. |
| [[#9.7.12.15.13 mbarrier.arrive\|mbarrier.arrive]] | Performs arrive-on operation on the mbarrier object. |
| [[#9.7.12.15.14 mbarrier.arrive_drop\|mbarrier.arrive_drop]] | Decrements the expected count of the mbarrier object and performs arrive-on operation. |
| [[#9.7.12.15.15 cp.async.mbarrier.arrive\|cp.async.mbarrier.arrive]] | Makes the mbarrier object track all prior cp.async operations initiated by the executing thread. |
| [[#9.7.12.15.16 mbarrier.test_wait/mbarrier.try_wait\|mbarrier.test_wait/mbarrier.try_wait]] | mbarrier.test_wait/mbarrier.try_wait |
| [[#9.7.12.15.17 mbarrier.pending_count\|mbarrier.pending_count]] | Query the pending arrival count from the opaque mbarrier state. |
| [[#9.7.12.16 tensormap.cp_fenceproxy\|tensormap.cp_fenceproxy]] | A fused copy and fence operation. |

## 指令詳細

### 9.7.12.1 bar, barrier

- 官方摘要：Barrier synchronization.
- 說明（官方節錄）：Performs barrier synchronization and communication within a CTA. Each CTA instance has sixteen barriers numbered 0..15. barrier{.cta} instructions can be used by the threads within the CTA for synchronization and communication. Operands a, b, and d have type .u32; operands p and c are predicates. Source operand a specifies a logical barrier resource as an immediate constant or …
- 語法：

```ptx
barrier{.cta}.sync{.aligned}      a{, b};
barrier{.cta}.arrive{.aligned}    a, b;

barrier{.cta}.red.popc{.aligned}.u32  d, a{, b}, {!}c;
barrier{.cta}.red.op{.aligned}.pred   p, a{, b}, {!}c;

bar{.cta}.sync      a{, b};
bar{.cta}.arrive    a, b;

bar{.cta}.red.popc.u32  d, a{, b}, {!}c;
bar{.cta}.red.op.pred   p, a{, b}, {!}c;

.op = { .and, .or };
```

- PTX ISA 版本：bar.sync without a thread count introduced in PTX ISA version 1.0. Register operands, thread count, and bar.{arrive,red} introduced in PTX ISA version 2.0. barrier instruction introduced in PTX ISA version 6.0. .cta qualifier introduced in PTX ISA version 7.8.
- 目標架構：Register operands, thread count, and bar{.cta}.{arrive,red} require sm_20 or higher. Only bar{.cta}.sync with an immediate barrier number is supported for sm_1x targets. barrier{.cta} instruction requires sm_30 or higher.
- 範例：

```ptx
// Use bar.sync to arrive at a pre-computed barrier number and
// wait for all threads in CTA to also arrive:
    st.shared [r0],r1;  // write my result to shared memory
    bar.cta.sync  1;    // arrive, wait for others to arrive
    ld.shared r2,[r3];  // use shared results from other threads

// Use bar.sync to arrive at a pre-computed barrier number and
// wait for fixed number of cooperating threads to arrive:
    #define CNT1 (8*12) // Number of cooperating threads

    st.shared [r0],r1;     // write my result to shared memory
    bar.cta.sync  1, CNT1; // arrive, wait for others to arrive
    ld.shared r2,[r3];     // use shared results from other threads

```

### 9.7.12.2 bar.warp.sync

- 官方摘要：Barrier synchronization for threads in a warp.
- 說明（官方節錄）：bar.warp.sync will cause executing thread to wait until all threads corresponding to membermask have executed a bar.warp.sync with the same membermask value before resuming execution. Operand membermask specifies a 32-bit integer which is a mask indicating threads participating in barrier where the bit position corresponds to thread’s laneid. The behavior of bar.warp.sync is un…
- 語法：

```ptx
bar.warp.sync      membermask;
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0.
- 目標架構：Requires sm_30 or higher.
- 範例：

```ptx
st.shared.u32 [r0],r1;         // write my result to shared memory
bar.warp.sync  0xffffffff;     // arrive, wait for others to arrive
ld.shared.u32 r2,[r3];         // read results written by other threads
```

### 9.7.12.3 barrier.cluster

- 官方摘要：Barrier synchronization within a cluster.
- 說明（官方節錄）：Performs barrier synchronization and communication within a cluster. barrier.cluster instructions can be used by the threads within the cluster for synchronization and communication. barrier.cluster.arrive instruction marks warps’ arrival at barrier without causing executing thread to wait for threads of other participating warps. barrier.cluster.wait instruction causes the exe…
- 語法：

```ptx
barrier.cluster.arrive{.sem}{.aligned};
barrier.cluster.wait{.acquire}{.aligned};

.sem = {.release, .relaxed}
```

- PTX ISA 版本：Introduced in PTX ISA version 7.8. Support for .acquire, .relaxed, .release qualifiers introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
// use of arrive followed by wait
ld.shared::cluster.u32 r0, [addr];
barrier.cluster.arrive.aligned;
...
barrier.cluster.wait.aligned;
st.shared::cluster.u32 [addr], r1;

// use memory fence prior to arrive for relaxed barrier
@cta0 ld.shared::cluster.u32 r0, [addr];
fence.cluster.acq_rel;
barrier.cluster.arrive.relaxed.aligned;
...
barrier.cluster.wait.aligned;
@cta1 st.shared::cluster.u32 [addr], r1;
```

### 9.7.12.4 membar/fence

- 官方摘要：Enforce an ordering of memory operations.
- 說明（官方節錄）：The membar instruction guarantees that prior memory accesses requested by this thread (ld, st, atom and red instructions) are performed at the specified level, before later memory operations requested by this thread following the membar instruction. The level qualifier specifies the set of threads that may observe the ordering effect of this operation. A memory read (e.g., by l…
- 語法：

```ptx
// Thread fence :
fence{.sem}.scope;

// Operation fence :
fence.op_restrict.release.cluster;

// Proxy fence (bi-directional) :
fence.proxy.proxykind;

// Proxy fence (uni-directional) :
fence.proxy.to_proxykind::from_proxykind.release.scope;
fence.proxy.to_proxykind::from_proxykind.acquire.scope  [addr], size;

// Old style membar :
membar.level;
membar.proxy.proxykind;

.sem       = { .sc, .acq_rel };
.scope     = { .cta, .cluster, .gpu, .sys };
.level     = { .cta, .gl, .sys };
.proxykind = { .alias, .async, async.global, .async.shared::{cta, cluster} };
.op_restrict = { .mbarrier_init };
.to_proxykind::from_proxykind = {.tensormap::generic};
```

- PTX ISA 版本：membar.{cta,gl} introduced in PTX ISA version 1.4. membar.sys introduced in PTX ISA version 2.0. fence introduced in PTX ISA version 6.0. membar.proxy and fence.proxy introduced in PTX ISA version 7.5. .cluster scope qualifier introduced in PTX ISA version 7.8. .op_restrict qualifier introduced in PTX ISA version 8.0. fence.proxy.async is introduced in PTX ISA version 8.0. .to_proxykind::from_proxykind qualifier introduced in PTX ISA version 8.3.
- 目標架構：membar.{cta,gl} supported on all target architectures. membar.sys requires sm_20 or higher. fence requires sm_70 or higher. membar.proxy requires sm_60 or higher. fence.proxy requires sm_70 or higher. .cluster scope qualifier requires sm_90 or higher. .op_restrict qualifier requires sm_90 or higher. fence.proxy.async requires sm_90 or higher. .to_proxykind::from_proxykind qualifier requires sm_90 or higher.
- 範例：

```ptx
membar.gl;
membar.cta;
membar.sys;
fence.sc;
fence.sc.cluster;
fence.proxy.alias;
membar.proxy.alias;
fence.mbarrier_init.release.cluster;
fence.proxy.async;
fence.proxy.async.shared::cta;
fence.proxy.async.shared::cluster;
fence.proxy.async.global;

tensormap.replace.tile.global_address.global.b1024.b64   [gbl], new_addr;
```

### 9.7.12.5 atom

- 官方摘要：Atomic reduction operations for thread-to-thread communication.
- 說明（官方節錄）：Atomically loads the original value at location a into destination register d, performs a reduction operation with operand b and the value in location a, and stores the result of the specified operation at location a, overwriting the original value. Operand a specifies a location in the specified state space. If no state space is given, perform the memory accesses using Generic…
- 語法：

```ptx
atom{.sem}{.scope}{.space}.op{.level::cache_hint}.type d, [a], b{, cache-policy};
atom{.sem}{.scope}{.space}.op.type d, [a], b, c;

atom{.sem}{.scope}{.space}.cas.b16 d, [a], b, c;

atom{.sem}{.scope}{.space}.cas.b128 d, [a], b, c {, cache-policy};
atom{.sem}{.scope}{.space}.exch{.level::cache_hint}.b128 d, [a], b {, cache-policy};

atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.f16     d, [a], b{, cache-policy};
atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.f16x2   d, [a], b{, cache-policy};

atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.bf16    d, [a], b{, cache-policy};
atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.bf16x2  d, [a], b{, cache-policy};

.space =              { .global, .shared{::cta, ::cluster} };
.sem =                { .relaxed, .acquire, .release, .acq_rel };
.scope =              { .cta, .cluster, .gpu, .sys };

.op =                 { .and, .or, .xor,
                        .cas, .exch,
                        .add, .inc, .dec,
                        .min, .max };
.level::cache_hint =  { .L2::cache_hint };
.type =               { .b32, .b64, .u32, .u64, .s32, .s64, .f32, .f64 };
```

```ptx
atom{.sem}{.scope}{.global}.add{.level::cache_hint}.vec_32_bit.f32                  d, [a], b{, cache-policy};
atom{.sem}{.scope}{.global}.op.noftz{.level::cache_hint}.vec_16_bit.half_word_type  d, [a], b{, cache-policy};
atom{.sem}{.scope}{.global}.op.noftz{.level::cache_hint}.vec_32_bit.packed_type     d, [a], b{, cache-policy};

.sem =               { .relaxed, .acquire, .release, .acq_rel };
.scope =             { .cta, .cluster, .gpu, .sys };
.op =                { .add, .min, .max };
.half_word_type =    { .f16, .bf16 };
.packed_type =       { .f16x2, .bf16x2 };
.vec_16_bit =        { .v2, .v4, .v8 }
.vec_32_bit =        { .v2, .v4 };
.level::cache_hint = { .L2::cache_hint }
```

- PTX ISA 版本：32-bit atom.global introduced in PTX ISA version 1.1. atom.shared and 64-bitatom.global.{add,cas,exch} introduced in PTX ISA 1.2. atom.add.f32 and 64-bitatom.shared.{add,cas,exch} introduced in PTX ISA 2.0. 64-bit atom.{and,or,xor,min,max} introduced in PTX ISA 3.1. atom.add.f64 introduced in PTX ISA 5.0. .scope qualifier introduced in PTX ISA 5.0. .sem qualifier introduced in PTX ISA version 6.0. atom.add.noftz.f16x2 introduced in PTX ISA 6.2. atom.add.noftz.f16 and atom.cas.b16 introduced in P
- 目標架構：atom.global requires sm_11 or higher. atom.shared requires sm_12 or higher. 64-bit atom.global.{add,cas,exch} require sm_12 or higher. 64-bit atom.shared.{add,cas,exch} require sm_20 or higher. 64-bit atom.{and,or,xor,min,max} require sm_32 or higher. atom.add.f32 requires sm_20 or higher. atom.add.f64 requires sm_60 or higher. .scope qualifier requires sm_60 or higher. .sem qualifier requires sm_70 or higher. Use of generic addressing requires sm_20 or higher. atom.add.noftz.f16x2 requires sm_6
- 範例：

```ptx
atom.global.add.s32  d,[a],1;
atom.shared::cta.max.u32  d,[x+4],0;
@p  atom.global.cas.b32  d,[p],my_val,my_new_val;
atom.global.sys.add.u32 d, [a], 1;
atom.global.acquire.sys.inc.u32 ans, [gbl], %r0;
atom.add.noftz.f16x2 d, [a], b;
atom.add.noftz.f16   hd, [ha], hb;
atom.global.cas.b16  hd, [ha], hb, hc;
atom.add.noftz.bf16   hd, [a], hb;
atom.add.noftz.bf16x2 bd, [b], bb;
atom.add.shared::cluster.noftz.f16   hd, [ha], hb;
atom.shared.b128.cas d, a, b, c; // 128-bit atom
atom.global.b128.exch d, a, b;   // 128-bit atom

```

### 9.7.12.6 red

- 官方摘要：Reduction operations on global and shared memory.
- 說明（官方節錄）：Performs a reduction operation with operand b and the value in location a, and stores the result of the specified operation at location a, overwriting the original value. Operand a specifies a location in the specified state space. If no state space is given, perform the memory accesses using Generic Addressing. red with scalar type may be used only with .global and .shared spa…
- 語法：

```ptx
red{.sem}{.scope}{.space}.op{.level::cache_hint}.type          [a], b{, cache-policy};

red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.f16    [a], b{, cache-policy};

red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.f16x2  [a], b{, cache-policy};

red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.bf16
                                                      [a], b {, cache-policy};

red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.bf16x2
                                                      [a], b {, cache-policy};

.space =              { .global, .shared{::cta, ::cluster} };
.sem =                {.relaxed, .release};
.scope =              {.cta, .cluster, .gpu, .sys};

.op =                 { .and, .or, .xor,
                        .add, .inc, .dec,
                        .min, .max };
.level::cache_hint =  { .L2::cache_hint };
.type =               { .b32, .b64, .u32, .u64, .s32, .s64, .f32, .f64 };
```

```ptx
red{.sem}{.scope}{.global}.add{.level::cache_hint}.vec_32_bit.f32 [a], b{, cache-policy};
red{.sem}{.scope}{.global}.op.noftz{.level::cache_hint}. vec_16_bit.half_word_type [a], b{, cache-policy};
red{.sem}{.scope}{.global}.op.noftz{.level::cache_hint}.vec_32_bit.packed_type [a], b {, cache-policy};

.sem =                { .relaxed, .release };
.scope =              { .cta, .cluster, .gpu, .sys };
.op =                 { .add, .min, .max };
.half_word_type =     { .f16, .bf16 };
.packed_type =        { .f16x2,.bf16x2 };
.vec_16_bit =         { .v2, .v4, .v8 }
.vec_32_bit =         { .v2, .v4 };
.level::cache_hint =  { .L2::cache_hint }
```

- PTX ISA 版本：Introduced in PTX ISA version 1.2. red.add.f32 and red.shared.add.u64 introduced in PTX ISA 2.0. 64-bit red.{and,or,xor,min,max} introduced in PTX ISA 3.1. red.add.f64 introduced in PTX ISA 5.0. .scope qualifier introduced in PTX ISA 5.0. .sem qualifier introduced in PTX ISA version 6.0. red.add.noftz.f16x2 introduced in PTX ISA 6.2. red.add.noftz.f16 introduced in PTX ISA 6.3. Per-element atomicity of red.f16x2 clarified in PTX ISA version 6.3, with retrospective effect from PTX ISA version 6.2
- 目標架構：red.global requires sm_11 or higher red.shared requires sm_12 or higher. red.global.add.u64 requires sm_12 or higher. red.shared.add.u64 requires sm_20 or higher. 64-bit red.{and,or,xor,min,max} require sm_32 or higher. red.add.f32 requires sm_20 or higher. red.add.f64 requires sm_60 or higher. .scope qualifier requires sm_60 or higher. .sem qualifier requires sm_70 or higher. Use of generic addressing requires sm_20 or higher. red.add.noftz.f16x2 requires sm_60 or higher. red.add.noftz.f16 requ
- 範例：

```ptx
red.global.add.s32  [a],1;
red.shared::cluster.max.u32  [x+4],0;
@p  red.global.and.b32  [p],my_val;
red.global.sys.add.u32 [a], 1;
red.global.acquire.sys.add.u32 [gbl], 1;
red.add.noftz.f16x2 [a], b;
red.add.noftz.bf16   [a], hb;
red.add.noftz.bf16x2 [b], bb;
red.global.cluster.relaxed.add.u32 [a], 1;
red.shared::cta.min.u32  [x+4],0;

createpolicy.fractional.L2::evict_last.b64 cache-policy, 0.25;
red.global.and.L2::cache_hint.b32 [a], 1, cache-policy;

```

### 9.7.12.7 red.async

- 官方摘要：Asynchronous reduction operation on shared memory.
- 說明（官方節錄）：red.async is a non-blocking instruction which initiates an asynchronous reduction operation specified by .op, with the operand b and the value at destination shared memory location specified by operand a. The .inc and .dec operations return a result in the range [0..b]. The modifier .completion_mechanism specifies that upon completion of the asynchronous operation, complete-tx …
- 語法：

```ptx
// Increment and Decrement reductions
red.async.relaxed.cluster{.ss}.completion_mechanism.op.type [a], b, [mbar];

.ss   =                 { .shared::cluster };
.op   =                 { .inc, .dec };
.type =                 { .u32 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };


// MIN and MAX reductions
red.async.relaxed.cluster{.ss}.completion_mechanism.op.type [a], b, [mbar];

.ss   = { .shared::cluster };
.op   = { .min, .max };
.type = { .u32, .s32 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };

// Bitwise AND, OR and XOR reductions
red.async.relaxed.cluster{.ss}.completion_mechanism.op.type [a], b, [mbar];

.ss   = { .shared::cluster };
.op   = { .and, .or, .xor };
.type = { .b32 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };

// ADD reductions
red.async.relaxed.cluster{.ss}.completion_mechanism.add.type [a], b, [mbar];

.ss   = { .shared::cluster };
.type = { .u32, .s32, .u64 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };
```

- PTX ISA 版本：Introduced in PTX ISA version 8.1.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.min.u32 [addr], b, [mbar_addr];
```

### 9.7.12.8 vote (deprecated)

- 官方摘要：Vote across thread group.
- 說明（官方節錄）：Performs a reduction of the source predicate across all active threads in a warp. The destination predicate value is the same across all threads in the warp. The reduction modes are: True if source predicate is True for all active threads in warp. Negate the source predicate to compute .none. True if source predicate is True for some active thread in warp. Negate the source pre…
- 語法：

```ptx
vote.mode.pred  d, {!}a;
vote.ballot.b32 d, {!}a;  // 'ballot' form, returns bitmask

.mode = { .all, .any, .uni };
```

- PTX ISA 版本：Introduced in PTX ISA version 1.2. Deprecated in PTX ISA version 6.0 in favor of vote.sync. Not supported in PTX ISA version 6.4 for .target sm_70 or higher.
- 目標架構：vote requires sm_12 or higher. vote.ballot.b32 requires sm_20 or higher. vote is not supported on sm_70 or higher starting PTX ISA version 6.4. Release Notes Note that vote applies to threads in a single warp, not across an entire CTA.
- 範例：

```ptx
vote.all.pred    p,q;
vote.uni.pred    p,q;
vote.ballot.b32  r1,p;  // get 'ballot' across warp
```

### 9.7.12.9 vote.sync

- 官方摘要：Vote across thread group.
- 說明（官方節錄）：vote.sync will cause executing thread to wait until all non-exited threads corresponding to membermask have executed vote.sync with the same qualifiers and same membermask value before resuming execution. Operand membermask specifies a 32-bit integer which is a mask indicating threads participating in this instruction where the bit position corresponds to thread’s laneid. Opera…
- 語法：

```ptx
vote.sync.mode.pred  d, {!}a, membermask;
vote.sync.ballot.b32 d, {!}a, membermask;  // 'ballot' form, returns bitmask

.mode = { .all, .any, .uni };
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0.
- 目標架構：Requires sm_30 or higher.
- 範例：

```ptx
vote.sync.all.pred    p,q,0xffffffff;
vote.sync.ballot.b32  r1,p,0xffffffff;  // get 'ballot' across warp
```

### 9.7.12.10 match.sync

- 官方摘要：Broadcast and compare a value across threads in warp.
- 說明（官方節錄）：match.sync will cause executing thread to wait until all non-exited threads from membermask have executed match.sync with the same qualifiers and same membermask value before resuming execution. Operand membermask specifies a 32-bit integer which is a mask indicating threads participating in this instruction where the bit position corresponds to thread’s laneid. match.sync perf…
- 語法：

```ptx
match.any.sync.type  d, a, membermask;
match.all.sync.type  d[|p], a, membermask;

.type = { .b32, .b64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0.
- 目標架構：Requires sm_70 or higher. Release Notes Note that match.sync applies to threads in a single warp, not across an entire CTA.
- 範例：

```ptx
match.any.sync.b32    d, a, 0xffffffff;
match.all.sync.b64    d|p, a, mask;
```

### 9.7.12.11 activemask

- 官方摘要：Queries the active threads within a warp.
- 說明（官方節錄）：activemask queries predicated-on active threads from the executing warp and sets the destination d with 32-bit integer mask where bit position in the mask corresponds to the thread’s laneid. Destination d is a 32-bit destination register. An active thread will contribute 1 for its entry in the result and exited or inactive or predicated-off thread will contribute 0 for its entr…
- 語法：

```ptx
activemask.b32 d;
```

- PTX ISA 版本：Introduced in PTX ISA version 6.2.
- 目標架構：Requires sm_30 or higher.
- 範例：

```ptx
activemask.b32  %r1;
```

### 9.7.12.12 redux.sync

- 官方摘要：Perform reduction operation on the data from each predicated active thread in the thread group.
- 說明（官方節錄）：redux.sync will cause the executing thread to wait until all non-exited threads corresponding to membermask have executed redux.sync with the same qualifiers and same membermask value before resuming execution. Operand membermask specifies a 32-bit integer which is a mask indicating threads participating in this instruction where the bit position corresponds to thread’s laneid.…
- 語法：

```ptx
redux.sync.op.type dst, src, membermask;
.op   = {.add, .min, .max}
.type = {.u32, .s32}

redux.sync.op.b32 dst, src, membermask;
.op   = {.and, .or, .xor}
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0.
- 目標架構：Requires sm_80 or higher. Release Notes Note that redux.sync applies to threads in a single warp, not across an entire CTA.
- 範例：

```ptx
.reg .b32 dst, src, init, mask;
redux.sync.add.s32 dst, src, 0xff;
redux.sync.xor.b32 dst, src, mask;
```

### 9.7.12.13 griddepcontrol

- 官方摘要：Control execution of dependent grids.
- 說明（官方節錄）：The griddepcontrol instruction allows the dependent grids and prerequisite grids as defined by the runtime, to control execution in the following way: .launch_dependents modifier signals that specific dependents the runtime system designated to react to this instruction can be scheduled as soon as all other CTAs in the grid issue the same instruction or have completed. The depe…
- 語法：

```ptx
griddepcontrol.action;

.action   = { .launch_dependents, .wait }
```

- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
griddepcontrol.launch_dependents;
griddepcontrol.wait;
```

### 9.7.12.14 elect.sync

- 官方摘要：Elect a leader thread from a set of threads.
- 說明（官方節錄）：elect.sync elects one predicated active leader thread from among a set of threads specified by membermask. laneid of the elected thread is returned in the 32-bit destination operand d. The sink symbol ‘_’ can be used for destination operand d. The predicate destination p is set to True for the leader thread, and False for all other threads. Operand membermask specifies a 32-bit…
- 語法：

```ptx
elect.sync d|p, membermask;
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
elect.sync    %r0|%p0, 0xffffffff;
```

### 9.7.12.15 mbarrier

> 概念說明（官方節錄）：mbarrier is a barrier created in shared memory that supports : Synchronizing any subset of threads within a CTA

#### 9.7.12.15.1 Size and alignment of mbarrier object

> 概念說明（官方節錄）：An mbarrier object is an opaque object with the following type and alignment requirements :

#### 9.7.12.15.2 Contents of the mbarrier object

> 概念說明（官方節錄）：An opaque mbarrier object keeps track of the following information : Current phase of the mbarrier object

#### 9.7.12.15.3 Lifecycle of the mbarrier object

> 概念說明（官方節錄）：The mbarrier object must be initialized prior to use. An mbarrier object is used to synchronize threads and asynchronous memory operations.

#### 9.7.12.15.4 Phase of the mbarrier object

> 概念說明（官方節錄）：The phase of an mbarrier object is the number of times the mbarrier object has been used to synchronize threads and cp.async operations. In each phase {0, 1, 2, …}, threads perform in program order : arrive-on operations to complete the current phase and

#### 9.7.12.15.5 Tracking asynchronous operations by the mbarrier object

> 概念說明（官方節錄）：Starting with the Hopper architecture (sm_9x), mbarrier object supports a new count, called tx-count, which is used for tracking the completion of asynchronous memory operations or transactions. tx-count tracks the number of asynchronous transactions, in units specified by the asynchronous memory operation, that are outstanding and yet to be complete. The tx-count of an mbarrier object must be set to the total amount of asynchronous memory operations, in units as specified by the asynchronous op

##### 9.7.12.15.5.1 expect-tx operation

> 概念說明（官方節錄）：The expect-tx operation, with an expectCount argument, increases the tx-count of an mbarrier object by the value specified by expectCount. This makes the current phase of the mbarrier object to expect and track the completion of additional asynchronous transactions.

##### 9.7.12.15.5.2 complete-tx operation

> 概念說明（官方節錄）：The complete-tx operation, with an completeCount argument, on an mbarrier object consists of the following: Signals the completion of asynchronous transactions that were tracked by the current phase. As a result of this, tx-count is decremented by completeCount.

#### 9.7.12.15.6 Phase Completion of the mbarrier object

> 概念說明（官方節錄）：The requirements for completion of the current phase are described below. Upon completion of the current phase, the phase transitions to the subsequent phase as described below. An mbarrier object completes the current phase when all of the following conditions are met:

#### 9.7.12.15.7 Arrive-on operation on mbarrier object

> 概念說明（官方節錄）：An arrive-on operation, with an optional count argument, on an mbarrier object consists of the following 2 steps : mbarrier signalling:

#### 9.7.12.15.8 mbarrier support with shared memory

> 概念說明（官方節錄）：The following table summarizes the support of various mbarrier operations on mbarrier objects located at different shared memory locations:

#### 9.7.12.15.9 mbarrier.init

- 官方摘要：Initialize the mbarrier object.
- 說明（官方節錄）：mbarrier.init initializes the mbarrier object at the location specified by the address operand addr with the unsigned 32-bit integer count. The value of operand count must be in the range as specified in Contents of the mbarrier object. Initialization of the mbarrier object involves : Initializing the current phase to 0. Initializing the expected arrival count to count. Initial…
- 語法：

```ptx
mbarrier.init{.shared{::cta}}.b64 [addr], count;
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. Support for sub-qualifier ::cta on .shared introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
.shared .b64 shMem, shMem2;
.reg    .b64 addr;
.reg    .b32 %r1;

cvta.shared.u64          addr, shMem2;
mbarrier.init.b64        [addr],   %r1;
bar.cta.sync             0;
// ... other mbarrier operations on addr

mbarrier.init.shared::cta.b64 [shMem], 12;
bar.sync                 0;
// ... other mbarrier operations on shMem
```

#### 9.7.12.15.10 mbarrier.inval

- 官方摘要：Invalidates the mbarrier object.
- 說明（官方節錄）：mbarrier.inval invalidates the mbarrier object at the location specified by the address operand addr. An mbarrier object must be invalidated before using its memory location for any other purpose. Performing any mbarrier operation except mbarrier.init on an invalidated mbarrier object results in undefined behaviour. If no state space is specified then Generic Addressing is used…
- 語法：

```ptx
mbarrier.inval{.shared{::cta}}.b64 [addr];
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. Support for sub-qualifier ::cta on .shared introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
.shared .b64 shmem;
.reg    .b64 addr;
.reg    .b32 %r1;
.reg    .pred t0;

// Example 1 :
bar.sync                      0;
@t0 mbarrier.init.b64     [addr], %r1;
// ... other mbarrier operations on addr
bar.sync                      0;
@t0 mbarrier.inval.b64    [addr];


// Example 2 :
```

#### 9.7.12.15.11 mbarrier.expect_tx

- 官方摘要：Perfoms expect-tx operation on the mbarrier object.
- 說明（官方節錄）：A thread executing mbarrier.expect_tx performs an expect-tx operation on the mbarrier object at the location specified by the address operand addr. The 32-bit unsigned integer operand txCount specifies the expectCount argument to the expect-tx operation. If no state space is specified then Generic Addressing is used. If the address specified by addr does not fall within the add…
- 語法：

```ptx
mbarrier.expect_tx{.sem}{.scope}{.space}.b64 [addr], txCount;

.sem   = { .relaxed }
.scope = { .cta, .cluster }
.space = { .shared{::cta}, .shared::cluster }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
mbarrier.expect_tx.b64                       [addr], 32;
mbarrier.expect_tx.relaxed.cta.shared.b64    [mbarObj1], 512;
mbarrier.expect_tx.relaxed.cta.shared.b64    [mbarObj2], 512;
```

#### 9.7.12.15.12 mbarrier.complete_tx

- 官方摘要：Perfoms complete-tx operation on the mbarrier object.
- 說明（官方節錄）：A thread executing mbarrier.complete_tx performs a complete-tx operation on the mbarrier object at the location specified by the address operand addr. The 32-bit unsigned integer operand txCount specifies the completeCount argument to the complete-tx operation. mbarrier.complete_tx does not involve any asynchronous memory operations and only simulates the completion of an async…
- 語法：

```ptx
mbarrier.complete_tx{.sem}{.scope}{.space}.b64 [addr], txCount;

.sem   = { .relaxed }
.scope = { .cta, .cluster }
.space = { .shared{::cta}, .shared::cluster }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
mbarrier.complete_tx.b64             [addr],     32;
mbarrier.complete_tx.shared.b64      [mbarObj1], 512;
mbarrier.complete_tx.relaxed.cta.b64 [addr2],    32;
```

#### 9.7.12.15.13 mbarrier.arrive

- 官方摘要：Performs arrive-on operation on the mbarrier object.
- 說明（官方節錄）：A thread executing mbarrier.arrive performs an arrive-on operation on the mbarrier object at the location specified by the address operand addr. The 32-bit unsigned integer operand count specifies the count argument to the arrive-on operation. If no state space is specified then Generic Addressing is used. If the address specified by addr does not fall within the address window…
- 語法：

```ptx
mbarrier.arrive{.sem}{.scope}{.shared{::cta}}.b64           state, [addr]{, count};
mbarrier.arrive{.sem}{.scope}{.shared::cluster}.b64         _, [addr] {,count}
mbarrier.arrive.expect_tx{.sem}{.scope}{.shared{::cta}}.b64 state, [addr], txCount;
mbarrier.arrive.expect_tx{.sem}{.scope}{.shared::cluster}.b64   _, [addr], txCount;
mbarrier.arrive.noComplete{.sem}{.cta}{.shared{::cta}}.b64  state, [addr], count;

.sem   = { .release }
.scope = { .cta, .cluster }
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. Support for sink symbol ‘_’ as the destination operand is introduced in PTX ISA version 7.1. Support for sub-qualifier ::cta on .shared introduced in PTX ISA version 7.8. Support for count argument without the modifier .noComplete introduced in PTX ISA version 7.8. Support for sub-qualifier ::cluster introduced in PTX ISA version 8.0. Support for qualifier .expect_tx is introduced in PTX ISA version 8.0. Support for .scope and .sem qualifiers introduced in PTX 
- 目標架構：Requires sm_80 or higher. Support for count argument without the modifier .noComplete requires sm_90 or higher. Qualifier .expect_tx requires sm_90 or higher. Sub-qualifier ::cluster requires sm_90 or higher. Support for .cluster scope requires sm_90 or higher.
- 範例：

```ptx
.reg .b32 cnt, remoteAddr32, remoteCTAId, addr32;
.reg .b64 %r<3>, addr, remoteAddr64;
.shared .b64 shMem, shMem2;

cvta.shared.u64            addr, shMem2;
mov.b32                    addr32, shMem2;
mapa.shared::cluster.u32   remoteAddr32, addr32, remoteCTAId;
mapa.u64                   remoteAddr64, addr,   remoteCTAId;

cvta.shared.u64          addr, shMem2;

mbarrier.arrive.shared.b64                       %r0, [shMem];
mbarrier.arrive.shared::cta.b64                  %r0, [shMem2];
mbarrier.arrive.release.cta.shared::cluster.b64  _, [remoteAddr32];
```

#### 9.7.12.15.14 mbarrier.arrive_drop

- 官方摘要：Decrements the expected count of the mbarrier object and performs arrive-on operation.
- 說明（官方節錄）：A thread executing mbarrier.arrive_drop on the mbarrier object at the location specified by the address operand addr performs the following steps: Decrements the expected arrival count of the mbarrier object by the value specified by the 32-bit integer operand count. If count operand is not specified, it defaults to 1. Performs an arrive-on operation on the mbarrier object. The…
- 語法：

```ptx
mbarrier.arrive_drop{.sem}{.scope}{.shared{::cta}}.b64 state,           [addr]{, count};
mbarrier.arrive_drop{.sem}{.scope}{.shared::cluster}.b64           _,   [addr] {,count};
mbarrier.arrive_drop.expect_tx{.shared{::cta}}{.sem}{.scope}.b64 state, [addr], tx_count;
mbarrier.arrive_drop.expect_tx{.shared::cluster}{.sem}{.scope}.b64   _, [addr], tx_count;
mbarrier.arrive_drop.noComplete{.sem}{.cta}{.shared{::cta}}.b64 state,  [addr], count;

.sem   = { .release }
.scope = { .cta, .cluster }
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. Support for sub-qualifier ::cta on .shared introduced in PTX ISA version 7.8. Support for count argument without the modifier .noComplete introduced in PTX ISA version 7.8. Support for qualifier .expect_tx is introduced in PTX ISA version 8.0. Support for sub-qualifier ::cluster introduced in PTX ISA version 8.0. Support for .scope and .sem qualifiers introduced in PTX ISA version 8.0
- 目標架構：Requires sm_80 or higher. Support for count argument without the modifier .noComplete requires sm_90 or higher. Qualifier .expect_tx requires sm_90 or higher. Sub-qualifier ::cluster requires sm_90 or higher. Support for .cluster scope requires sm_90 or higher.
- 範例：

```ptx
.reg .b32 cnt;
.reg .b64 %r1;
.shared .b64 shMem;

// Example 1
@p mbarrier.arrive_drop.shared.b64 _, [shMem];
@p exit;
@p2 mbarrier.arrive_drop.noComplete.shared.b64 _, [shMem], %a;
@p2 exit;
..
@!p mbarrier.arrive.shared.b64   %r1, [shMem];
@!p mbarrier.test_wait.shared.b64  q, [shMem], %r1;

// Example 2
```

#### 9.7.12.15.15 cp.async.mbarrier.arrive

- 官方摘要：Makes the mbarrier object track all prior cp.async operations initiated by the executing thread.
- 說明（官方節錄）：Causes an arrive-on operation to be triggered by the system on the mbarrier object upon the completion of all prior cp.async operations initiated by the executing thread. The mbarrier object is at the location specified by the operand addr. The arrive-on operation is asynchronous to execution of cp.async.mbarrier.arrive. When .noinc modifier is not specified, the pending count …
- 語法：

```ptx
cp.async.mbarrier.arrive{.noinc}{.shared{::cta}}.b64 [addr];
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0. Support for sub-qualifier ::cta on .shared introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
// Example 1: no .noinc
mbarrier.init.shared.b64 [shMem], threadCount;
....
cp.async.ca.shared.global [shard1], [gbl1], 4;
cp.async.cg.shared.global [shard2], [gbl2], 16;
....
// Absence of .noinc accounts for arrive-on from completion of prior cp.async operations.
// So mbarrier.init must only account for arrive-on from mbarrier.arrive.
cp.async.mbarrier.arrive.shared.b64 [shMem];
....
mbarrier.arrive.shared.b64 state, [shMem];

waitLoop:
mbarrier.test_wait.shared.b64 p, [shMem], state;
```

#### 9.7.12.15.16 mbarrier.test_wait/mbarrier.try_wait

- 官方摘要：Checks whether the mbarrier object has completed the phase.
- 說明（官方節錄）：The test_wait and try_wait operations test for the completion of the current or the immediately preceding phase of an mbarrier object at the location specified by the operand addr. mbarrier.test_wait is a non-blocking instruction which tests for the completion of the phase. mbarrier.try_wait is a potentially blocking instruction which tests for the completion of the phase. If t…
- 語法：

```ptx
mbarrier.test_wait{.sem}{.scope}{.shared{::cta}}.b64        waitComplete, [addr], state;
mbarrier.test_wait.parity{.sem}{.scope}{.shared{::cta}}.b64 waitComplete, [addr], phaseParity;

mbarrier.try_wait{.sem}{.scope}{.shared{::cta}}.b64         waitComplete, [addr], state
                                                               {, suspendTimeHint};

mbarrier.try_wait.parity{.sem}{.scope}{.shared{::cta}}.b64  waitComplete, [addr], phaseParity
                                                               {, suspendTimeHint};

.sem   = { .acquire }
.scope = { .cta, .cluster }
```

- PTX ISA 版本：mbarrier.test_wait introduced in PTX ISA version 7.0. Modifier .parity is introduced in PTX ISA version 7.1. mbarrier.try_wait introduced in PTX ISA version 7.8. Support for sub-qualifier ::cta on .shared introduced in PTX ISA version 7.8. Support for .scope and .sem qualifiers introduced in PTX ISA version 8.0
- 目標架構：mbarrier.test_wait requires sm_80 or higher. mbarrier.try_wait requires sm_90 or higher. Support for .cluster scope requires sm_90 or higher.
- 範例：

```ptx
// Example 1a, thread synchronization with test_wait:

.reg .b64 %r1;
.shared .b64 shMem;

mbarrier.init.shared.b64 [shMem], N;  // N threads participating in the mbarrier.
...
mbarrier.arrive.shared.b64  %r1, [shMem]; // N threads executing mbarrier.arrive

// computation not requiring mbarrier synchronization...

waitLoop:
mbarrier.test_wait.shared.b64    complete, [shMem], %r1;
@!complete nanosleep.u32 20;
```

#### 9.7.12.15.17 mbarrier.pending_count

- 官方摘要：Query the pending arrival count from the opaque mbarrier state.
- 說明（官方節錄）：The pending count can be queried from the opaque mbarrier state using mbarrier.pending_count. The state operand is a 64-bit register that must be the result of a prior mbarrier.arrive.noComplete or mbarrier.arrive_drop.noComplete instruction. Otherwise, the behavior is undefined. The destination register count is a 32-bit unsigned integer representing the pending count of the m…
- 語法：

```ptx
mbarrier.pending_count.b64 count, state;
```

- PTX ISA 版本：Introduced in PTX ISA version 7.0.
- 目標架構：Requires sm_80 or higher.
- 範例：

```ptx
.reg .b32 %r1;
.reg .b64 state;
.shared .b64 shMem;

mbarrier.arrive.noComplete.b64 state, [shMem], 1;
mbarrier.pending_count.b64 %r1, state;
```

### 9.7.12.16 tensormap.cp_fenceproxy

- 官方摘要：A fused copy and fence operation.
- 說明（官方節錄）：The tensormap.cp_fence instructions perform the following operations in order : Copies data of size specified by the size argument, in bytes, from the location specified by the address operand src in shared memory to the location specified by the address operand dst in the global memory, in the generic proxy. Establishes a uni-directional proxy release pattern on the ordering f…
- 語法：

```ptx
tensormap.cp_fenceproxy.cp_qualifiers.fence_qualifiers.sync.aligned  [dst], [src], size;

.cp_qualifiers    = { .global.shared::cta }
.fence_qualifiers = { .to_proxy::from_proxy.release.scope }
.to_proxy::from_proxy  = { .tensormap::generic }
.scope            = { .cta, .cluster, .gpu , .sys }
```

- PTX ISA 版本：Introduced in PTX ISA version 8.3.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
// Example: manipulate a tensor-map object and then consume it in cp.async.bulk.tensor

.reg .b64 new_addr;
.global .align 128 .b8 gbl[128];
.shared .align 128 .b8 sMem[128];

cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [sMem], [gMem], 128, [mbar];
...
try_wait_loop:
mbarrier.try_wait.shared.b64 p, [mbar], state;
@!p bra try_wait loop;

tensormap.replace.tile.global_address.shared.b1024.b64   [sMem], new_addr;
tensormap.cp_fenceproxy.global.shared::cta.proxy.tensormap::generic.release.gpu
```

