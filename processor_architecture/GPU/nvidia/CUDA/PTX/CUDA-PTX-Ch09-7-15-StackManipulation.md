---
title: PTX ISA Ch09.7.15 - 堆疊操作
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#instructions
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: stacksave、stackrestore、alloca（preview 功能）。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - stack
  - alloca
---

# 9.7.15 Stack Manipulation Instructions

> 官方章節：9.7.15. Stack Manipulation Instructions（所屬：9. Instruction Set → 9.7 Instructions）
> 總覽：[[CUDA-PTX-Ch09-InstructionSet]]｜型別／述詞規則：[[CUDA-PTX-Ch06-InstructionOperands]]
> 本篇為「語法速查」：每條指令列出官方摘要、語法、支援的 PTX 版本與 sm 目標，以及一個範例；完整語意（Semantics）與全部範例請查官方文件／PDF（[[ptx_isa_8.5.pdf]]）。

`stacksave`、`stackrestore`、`alloca`（preview 功能）。

## 指令一覽
| 指令 | 官方摘要 |
|------|----------|
| [[#9.7.15.1 stacksave\|stacksave]] | Save the value of stack pointer into a register. |
| [[#9.7.15.2 stackrestore\|stackrestore]] | Update the stack pointer with a new value. |
| [[#9.7.15.3 alloca\|alloca]] | Dynamically allocate memory on stack. |

## 指令詳細

### 9.7.15.1 stacksave

- 官方摘要：Save the value of stack pointer into a register.
- 說明（官方節錄）：Copies the current value of stack pointer into the destination register d. Pointer returned by stacksave can be used in a subsequent stackrestore instruction to restore the stack pointer. If d is modified prior to use in stackrestore instruction, it may corrupt data in the stack. Destination operand d has the same type as the instruction type.
- 語法：

```ptx
stacksave.type  d;

.type = { .u32, .u64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 7.3. stacksave is a preview feature in PTX ISA version 7.3. All details are subject to change with no guarantees of backward compatibility on future PTX ISA versions or SM architectures.
- 目標架構：stacksave requires sm_52 or higher.
- 範例：

```ptx
.reg .u32 rd;
stacksave.u32 rd;

.reg .u64 rd1;
stacksave.u64 rd1;
```

### 9.7.15.2 stackrestore

- 官方摘要：Update the stack pointer with a new value.
- 說明（官方節錄）：Sets the current stack pointer to source register a. When stackrestore is used with operand a written by a prior stacksave instruction, it will effectively restore the state of stack as it was before stacksave was executed. Note that if stackrestore is used with an arbitrary value of a, it may cause corruption of stack pointer. This implies that the correct use of this feature …
- 語法：

```ptx
stackrestore.type  a;

.type = { .u32, .u64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 7.3. stackrestore is a preview feature in PTX ISA version 7.3. All details are subject to change with no guarantees of backward compatibility on future PTX ISA versions or SM architectures.
- 目標架構：stackrestore requires sm_52 or higher.
- 範例：

```ptx
.reg .u32 ra;
stacksave.u32 ra;
// Code that may modify stack pointer
...
stackrestore.u32 ra;
```

### 9.7.15.3 alloca

- 官方摘要：Dynamically allocate memory on stack.
- 說明（官方節錄）：The alloca instruction dynamically allocates memory on the stack frame of the current function and updates the stack pointer accordingly. The returned pointer ptr points to local memory and can be used in the address operand of ld.local and st.local instructions. If sufficient memory is unavailable for allocation on the stack, then execution of alloca may result in stack overfl…
- 語法：

```ptx
alloca.type  ptr, size{, immAlign};

.type = { .u32, .u64 };
```

- PTX ISA 版本：Introduced in PTX ISA version 7.3. alloca is a preview feature in PTX ISA version 7.3. All details are subject to change with no guarantees of backward compatibility on future PTX ISA versions or SM architectures.
- 目標架構：alloca requires sm_52 or higher.
- 範例：

```ptx
.reg .u32 ra, stackptr, ptr, size;

stacksave.u32 stackptr;     // Save the current stack pointer
alloca ptr, size, 8;        // Allocate stack memory
st.local.u32 [ptr], ra;     // Use the allocated stack memory
stackrestore.u32 stackptr;  // Deallocate memory by restoring the stack pointer
```

