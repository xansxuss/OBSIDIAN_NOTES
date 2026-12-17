---
title: PTX ISA Ch13 - Descriptions of .pragma Strings
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#descriptions-of-pragma-strings
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: ptxas 定義的 .pragma 字串：nounroll（停用迴圈展開）與 used_bytes_mask（load 的實際使用位元組）。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - pragma
  - ptxas
  - loop-unroll
---

# 第 13 章 Descriptions of .pragma Strings

> 官方章節：13. Descriptions of .pragma Strings（13.1 “nounroll”、13.2 “used_bytes_mask”）
> 注意：章號採官方 PDF 編號（官方 HTML 編號為 14）。相關：[[CUDA-PTX-Ch11-Directives]]（`.pragma` 指示詞）

- 本章描述 `ptxas` 認得的 `.pragma` 字串；語法一律為 `.pragma "字串";`。

## 13.1 `nounroll`

- 用途：停用迴圈展開（module／entry／statement 三種層級）
- 官方摘要：Disable loop unrolling in optimizing the backend compiler.
- 語法：

```ptx
.pragma "nounroll";
```
- 說明（官方節錄）：The "nounroll" pragma is a directive to disable loop unrolling in the optimizing backend compiler. The "nounroll" pragma is allowed at module, entry-function, and statement levels, with the following meanings: module scope disables unrolling for all loops in module, including loops preceding the .pragma. entry-function scope disables unrolling for all loops in the entry function body. statement-level pragma disables unrolling of the loop for which the current block is the loop header. Note that in order to have the desired effect at statement level, the "nounroll" directive must appear before any instruction statements in the loop header basic block for the desired loop. The loop header block is defined as the block that dominates all blocks in the loop body and is the target of the loop backedge. Statement-level "nounroll" directives appearing outside of loop header blocks are silently…
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：Requires sm_20 or higher. Ignored for sm_1x targets.
- 範例：

```ptx
.entry foo (...)
.pragma "nounroll";  // do not unroll any loop in this function
{
...
}

.func bar (...)
{
...
L1_head:
     .pragma "nounroll";  // do not unroll this loop
     ...
@p   bra L1_end;
L1_body:
...
```

## 13.2 `used_bytes_mask`

- 用途：標示 load 實際用到的位元組遮罩（PTX 8.3、sm_50+）
- 官方摘要：Mask for indicating used bytes in data of ld operation.
- 語法：

```ptx
.pragma "used_bytes_mask mask";
```
- 說明（官方節錄）：The "used_bytes_mask" pragma is a directive that specifies used bytes in a load operation based on the mask provided. "used_bytes_mask" pragma needs to be specified prior to a load instruction for which information about bytes used from the load operation is needed. Pragma is ignored if instruction following it is not a load instruction. For a load instruction without this pragma, all bytes from the load operation are assumed to be used. Operand mask is a 32-bit integer with set bits indicating the used bytes in data of load operation.
```ptx
Each bit in mask operand corresponds to a byte data where each set bit represents the used byte.
Most-significant bit corresponds to most-significant byte of data.

// For 4 bytes load with only lower 3 bytes used
.pragma "used_bytes_mask 0x7";
ld.global.u32 %r0, [gbl];     // Higher 1 byte from %r0 is unused

// For vector load of 16 bytes with lower 12 bytes used
.pragma "used_bytes_mask 0xfff";
ld.global.v4.u32 {%r0, %r1, %r2, %r3}, [gbl];  // %r3 unused
```
- PTX ISA 版本：Introduced in PTX ISA version 8.3.
- 目標架構：Requires sm_50 or higher.
- 範例：

```ptx
.pragma "used_bytes_mask 0xfff";
ld.global.v4.u32 {%r0, %r1, %r2, %r3}, [gbl]; // Only lower 12 bytes used
```

---
上一章：[[CUDA-PTX-Ch12-ReleaseNotes]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch14-Notices]]
