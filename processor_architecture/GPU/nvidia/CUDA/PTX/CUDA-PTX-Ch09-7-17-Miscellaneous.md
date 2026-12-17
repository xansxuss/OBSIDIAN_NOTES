---
title: PTX ISA Ch09.7.17 - 其他指令
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: brkpt、nanosleep、pmevent、trap、setmaxnreg。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - misc
---

# 9.7.17 Miscellaneous Instructions

> 官方章節：9.7.17. Miscellaneous Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`brkpt`、`nanosleep`、`pmevent`、`trap`、`setmaxnreg`。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.17.1 brkpt\|brkpt]] | Introduced in PTX ISA version 1.0. |
| [[#9.7.17.2 nanosleep\|nanosleep]] | Suspend the thread for an approximate delay given in nanoseconds. |
| [[#9.7.17.3 pmevent\|pmevent]] | Trigger one or more Performance Monitor events. |
| [[#9.7.17.4 trap\|trap]] | Abort execution and generate an interrupt to the host CPU. |
| [[#9.7.17.5 setmaxnreg\|setmaxnreg]] | Hint to change the number of registers owned by the warp. |

## 指令詳細

### 9.7.17.1 brkpt

- 官方摘要：Breakpoint.
- 說明（官方節錄）：Suspends execution.
- 語法：

```ptx
brkpt;
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：brkpt requires sm_11 or higher.
- 範例：

```ptx
brkpt;
@p  brkpt;
```

### 9.7.17.2 nanosleep

- 官方摘要：Suspend the thread for an approximate delay given in nanoseconds.
- 說明（官方節錄）：Suspends the thread for a sleep duration approximately close to the delay t, specified in nanoseconds. t may be a register or an immediate value. The sleep duration is approximated, but guaranteed to be in the interval [0, 2*t]. The maximum sleep duration is 1 millisecond. The implementation may reduce the sleep duration for individual threads within a warp such that all sleepi…
- 語法：

```ptx
nanosleep.u32 t;
```

- PTX ISA 版本：nanosleep introduced in PTX ISA 6.3.
- 目標架構：nanosleep requires sm_70 or higher.
- 範例：

```ptx
.reg .b32 r;
.reg .pred p;

nanosleep.u32 r;
nanosleep.u32 42;
@p nanosleep.u32 r;
```

### 9.7.17.3 pmevent

- 官方摘要：Trigger one or more Performance Monitor events.
- 說明（官方節錄）：Triggers one or more of a fixed number of performance monitor events, with event index or mask specified by immediate operand a. pmevent (without modifier .mask) triggers a single performance monitor event indexed by immediate operand a, in the range 0..15. pmevent.mask triggers one or more of the performance monitor events. Each bit in the 16-bit immediate operand a controls a…
- 語法：

```ptx
pmevent       a;    // trigger a single performance monitor event
pmevent.mask  a;    // trigger one or more performance monitor events
```

- PTX ISA 版本：pmevent introduced in PTX ISA version 1.4. pmevent.mask introduced in PTX ISA version 3.0.
- 目標架構：pmevent supported on all target architectures. pmevent.mask requires sm_20 or higher.
- 範例：

```ptx
pmevent      1;
@p  pmevent      7;
@q  pmevent.mask 0xff;
```

### 9.7.17.4 trap

- 官方摘要：Perform trap operation.
- 說明（官方節錄）：Abort execution and generate an interrupt to the host CPU.
- 語法：

```ptx
trap;
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
trap;
@p  trap;
```

### 9.7.17.5 setmaxnreg

- 官方摘要：Hint to change the number of registers owned by the warp.
- 說明（官方節錄）：setmaxnreg provides a hint to the system to update the maximum number of per-thread registers owned by the executing warp to the value specified by the imm-reg-count operand. Qualifier .dec is used to release extra registers such that the absolute per-thread maximum register count is reduced from its current value to imm-reg-count. Qualifier .inc is used to request additional r…
- 語法：

```ptx
setmaxnreg.action.sync.aligned.u32 imm-reg-count;

.action = { .inc, .dec };
```

- PTX ISA 版本：Introduced in PTX ISA version 8.0.
- 目標架構：Requires sm_90a.
- 範例：

```ptx
setmaxnreg.dec.sync.aligned.u32 64;
setmaxnreg.inc.sync.aligned.u32 192;
```

