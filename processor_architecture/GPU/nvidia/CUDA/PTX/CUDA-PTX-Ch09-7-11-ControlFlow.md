---
title: PTX ISA Ch09.7.11 - 控制流程
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: 大括號區塊、@（述詞）、bra、brx.idx、call、ret、exit。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - branch
  - call
  - control-flow
---

# 9.7.11 Control Flow Instructions

> 官方章節：9.7.11. Control Flow Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`{ }`、`@`（述詞）、`bra`、`brx.idx`、`call`、`ret`、`exit`。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.11.1 {}\|{}]] | The curly braces create a group of instructions, used primarily for defining a function body. The curly braces also provide a mechanism for  |
| [[#9.7.11.2 @\|@]] | Execute an instruction or instruction block for threads that have the guard predicate True. Threads with a False guard predicate do nothing. |
| [[#9.7.11.3 bra\|bra]] | Branch to a target and continue execution there. |
| [[#9.7.11.4 brx.idx\|brx.idx]] | Branch to a label indexed from a list of potential branch targets. |
| [[#9.7.11.5 call\|call]] | Call a function, recording the return location. |
| [[#9.7.11.6 ret\|ret]] | Return from function to instruction after call. |
| [[#9.7.11.7 exit\|exit]] | Ends execution of a thread. |

## 指令詳細

### 9.7.11.1 {}

- 官方摘要：Instruction grouping.
- 說明（官方節錄）：The curly braces create a group of instructions, used primarily for defining a function body. The curly braces also provide a mechanism for determining the scope of a variable: any variable declared within a scope is not available outside the scope.
- 語法：

```ptx
{ instructionList }
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
{ add.s32  a,b,c; mov.s32  d,a; }
```

### 9.7.11.2 @

- 官方摘要：Predicated execution.
- 說明（官方節錄）：Execute an instruction or instruction block for threads that have the guard predicate True. Threads with a False guard predicate do nothing.
- 語法：

```ptx
@{!}p    instruction;
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
setp.eq.f32  p,y,0;     // is y zero?
@!p div.f32      ratio,x,y  // avoid division by zero

@q  bra L23;                // conditional branch
```

### 9.7.11.3 bra

- 官方摘要：Branch to a target and continue execution there.
- 說明（官方節錄）：Continue execution at the target. Conditional branches are specified by using a guard predicate. The branch target must be a label. bra.uni is guaranteed to be non-divergent, i.e. all active threads in a warp that are currently executing this instruction have identical values for the guard predicate and branch target.
- 語法：

```ptx
@p   bra{.uni}  tgt;           // tgt is a label
     bra{.uni}  tgt;           // unconditional branch
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0. Unimplemented indirect branch introduced in PTX ISA version 2.1 has been removed from the spec.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
bra.uni  L_exit;    // uniform unconditional jump
@q  bra      L23;   // conditional branch
```

### 9.7.11.4 brx.idx

- 官方摘要：Branch to a label indexed from a list of potential branch targets.
- 說明（官方節錄）：Index into a list of possible destination labels, and continue execution from the chosen label. Conditional branches are specified by using a guard predicate. brx.idx.uni guarantees that the branch is non-divergent, i.e. all active threads in a warp that are currently executing this instruction have identical values for the guard predicate and the index argument. The index oper…
- 語法：

```ptx
@p    brx.idx{.uni} index, tlist;
      brx.idx{.uni} index, tlist;
```

- PTX ISA 版本：Introduced in PTX ISA version 6.0.
- 目標架構：Requires sm_30 or higher.
- 範例：

```ptx
.function foo () {
    .reg .u32 %r0;
    ...
    L1:
    ...
    L2:
    ...
    L3:
    ...
    ts: .branchtargets L1, L2, L3;
    @p brx.idx %r0, ts;
    ...
}
```

### 9.7.11.5 call

- 官方摘要：Call a function, recording the return location.
- 說明（官方節錄）：The call instruction stores the address of the next instruction, so execution can resume at that point after executing a ret instruction. A call is assumed to be divergent unless the .uni suffix is present. The .uni suffix indicates that the call is guaranteed to be non-divergent, i.e. all active threads in a warp that are currently executing this instruction have identical val…
- 語法：

```ptx
// direct call to named function, func is a symbol
call{.uni} (ret-param), func, (param-list);
call{.uni} func, (param-list);
call{.uni} func;

// indirect call via pointer, with full list of call targets
call{.uni} (ret-param), fptr, (param-list), flist;
call{.uni} fptr, (param-list), flist;
call{.uni} fptr, flist;

// indirect call via pointer, with no knowledge of call targets
call{.uni} (ret-param), fptr, (param-list), fproto;
call{.uni} fptr, (param-list), fproto;
call{.uni} fptr, fproto;
```

- PTX ISA 版本：Direct call introduced in PTX ISA version 1.0. Indirect call introduced in PTX ISA version 2.1.
- 目標架構：Direct call supported on all target architectures. Indirect call requires sm_20 or higher.
- 範例：

```ptx
// examples of direct call
    call     init;    // call function 'init'
    call.uni g, (a);  // call function 'g' with parameter 'a'
@p  call     (d), h, (a, b);  // return value into register d

// call-via-pointer using jump table
.func (.reg .u32 rv) foo (.reg .u32 a, .reg .u32 b) ...
.func (.reg .u32 rv) bar (.reg .u32 a, .reg .u32 b) ...
.func (.reg .u32 rv) baz (.reg .u32 a, .reg .u32 b) ...

.global .u32 jmptbl[5] = { foo, bar, baz };
      ...
@p    ld.global.u32  %r0, [jmptbl+4];
@p    ld.global.u32  %r0, [jmptbl+8];
```

### 9.7.11.6 ret

- 官方摘要：Return from function to instruction after call.
- 說明（官方節錄）：Return execution to caller’s environment. A divergent return suspends threads until all threads are ready to return to the caller. This allows multiple divergent ret instructions. A ret is assumed to be divergent unless the .uni suffix is present, indicating that the return is guaranteed to be non-divergent. Any values returned from a function should be moved into the return pa…
- 語法：

```ptx
ret{.uni};
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
ret;
@p  ret;
```

### 9.7.11.7 exit

- 官方摘要：Terminate a thread.
- 說明（官方節錄）：Ends execution of a thread. As threads exit, barriers waiting on all threads are checked to see if the exiting threads are the only threads that have not yet made it to a barrier{.cta} for all threads in the CTA or to a barrier.cluster for all threads in the cluster. If the exiting threads are holding up the barrier, the barrier is released.
- 語法：

```ptx
exit;
```

- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
exit;
@p  exit;
```

