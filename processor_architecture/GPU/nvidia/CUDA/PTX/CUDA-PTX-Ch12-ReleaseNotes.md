---
title: PTX ISA Ch12 - Release Notes
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#release-notes
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX ISA 各版本（1.0–8.5）與 CUDA 版本、sm 目標的對照表，以及每個版本的新功能與語意變更。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - release-notes
  - version-history
---

# 第 12 章 Release Notes

> 官方章節：12. Release Notes（12.1 PTX ISA 8.5 … 12.33 PTX ISA 2.0）
> 相關：[[CUDA-PTX-Ch11-Directives]]（`.version`、`.target`）、[[CUDA-PTX-Ch09-InstructionSet]]
> 本篇各版本只保留前 14 項異動，其餘請查官方文件／[[ptx_isa_8.5.pdf]]。

- 本章記錄 PTX ISA 與實作的演進；CUDA 12.6 對應 **PTX ISA 8.5**。
- 寫程式時，`.version` 要大於等於你用到的最新功能所屬版本，`.target` 需支援該指令（見各指令的 PTX ISA Notes／Target ISA Notes）。

## PTX 版本歷史（Table 34）
| PTX ISA Version | CUDA Release | Supported Targets |
|---|---|---|
| PTX ISA 1.0 | CUDA 1.0 | sm_{10,11} |
| PTX ISA 1.1 | CUDA 1.1 | sm_{10,11} |
| PTX ISA 1.2 | CUDA 2.0 | sm_{10,11,12,13} |
| PTX ISA 1.3 | CUDA 2.1 | sm_{10,11,12,13} |
| PTX ISA 1.4 | CUDA 2.2 | sm_{10,11,12,13} |
| PTX ISA 1.5 | driver r190 | sm_{10,11,12,13} |
| PTX ISA 2.0 | CUDA 3.0, driver r195 | sm_{10,11,12,13}, sm_20 |
| PTX ISA 2.1 | CUDA 3.1, driver r256 | sm_{10,11,12,13}, sm_20 |
| PTX ISA 2.2 | CUDA 3.2, driver r260 | sm_{10,11,12,13}, sm_20 |
| PTX ISA 2.3 | CUDA 4.0, driver r270 | sm_{10,11,12,13}, sm_20 |
| PTX ISA 3.0 | CUDA 4.1, driver r285 | sm_{10,11,12,13}, sm_20 |
| PTX ISA 3.0（續） | CUDA 4.2, driver r295 | sm_{10,11,12,13}, sm_20, sm_30 |
| PTX ISA 3.1 | CUDA 5.0, driver r302 | sm_{10,11,12,13}, sm_20, sm_{30,35} |
| PTX ISA 3.2 | CUDA 5.5, driver r319 | sm_{10,11,12,13}, sm_20, sm_{30,35} |
| PTX ISA 4.0 | CUDA 6.0, driver r331 | sm_{10,11,12,13}, sm_20, sm_{30,32,35}, sm_50 |
| PTX ISA 4.1 | CUDA 6.5, driver r340 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52} |
| PTX ISA 4.2 | CUDA 7.0, driver r346 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53} |
| PTX ISA 4.3 | CUDA 7.5, driver r352 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53} |
| PTX ISA 5.0 | CUDA 8.0, driver r361 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62} |
| PTX ISA 6.0 | CUDA 9.0, driver r384 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_70 |
| PTX ISA 6.1 | CUDA 9.1, driver r387 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_70, sm_72 |
| PTX ISA 6.2 | CUDA 9.2, driver r396 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_70, sm_72 |
| PTX ISA 6.3 | CUDA 10.0, driver r400 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_70, sm_72, sm_75 |
| PTX ISA 6.4 | CUDA 10.1, driver r418 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_70, sm_72, sm_75 |
| PTX ISA 6.5 | CUDA 10.2, driver r440 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_70, sm_72, sm_75 |
| PTX ISA 7.0 | CUDA 11.0, driver r445 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_80 |
| PTX ISA 7.1 | CUDA 11.1, driver r455 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86} |
| PTX ISA 7.2 | CUDA 11.2, driver r460 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86} |
| PTX ISA 7.3 | CUDA 11.3, driver r465 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86} |
| PTX ISA 7.4 | CUDA 11.4, driver r470 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87} |
| PTX ISA 7.5 | CUDA 11.5, driver r495 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87} |
| PTX ISA 7.6 | CUDA 11.6, driver r510 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87} |
| PTX ISA 7.7 | CUDA 11.7, driver r515 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87} |
| PTX ISA 7.8 | CUDA 11.8, driver r520 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87,89}, sm_90 |
| PTX ISA 8.0 | CUDA 12.0, driver r525 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87,89}, sm_{90,90a} |
| PTX ISA 8.1 | CUDA 12.1, driver r530 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87,89}, sm_{90,90a} |
| PTX ISA 8.2 | CUDA 12.2, driver r535 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87,89}, sm_{90,90a} |
| PTX ISA 8.3 | CUDA 12.3, driver r545 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87,89}, sm_{90,90a} |
| PTX ISA 8.4 | CUDA 12.4, driver r550 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87,89}, sm_{90,90a} |
| PTX ISA 8.5 | CUDA 12.5, driver r555 | sm_{10,11,12,13}, sm_20, sm_{30,32,35,37}, sm_{50,52,53}, sm_{60,61,62}, sm_{70,72,75}, sm_{80,86,87,89}, sm_{90,90a} |
| PTX ISA 8.5（續） | CUDA 12.6, driver r560 |

## 12.1 PTX ISA 8.5 的異動

**新功能（New Features）**

- Adds support for mma.sp::ordered_metadata instruction.

**語意變更與釐清（Semantic Changes and Clarifications）**

- Values 0b0000, 0b0101, 0b1010, 0b1111 for sparsity metadata (operand e) of instruction mma.sp are invalid and their usage results in undefined behavior.

## 12.2 PTX ISA 8.4 的異動

**新功能（New Features）**

- Extends ld, st and atom instructions with .b128 type to support .sys scope.
- Extends integer wgmma.mma_async instruction to support .u8.s8 and .s8.u8 as .atype and .btype respectively.
- Extends mma, mma.sp instructions to support FP8 types .e4m3 and .e5m2.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.3 PTX ISA 8.3 的異動

**新功能（New Features）**

- Adds support for pragma used_bytes_mask that is used to specify mask for used bytes for a load operation.
- Extends isspacep, cvta.to, ld and st instructions to accept ::entry and ::func sub-qualifiers with .param state space qualifier.
- Adds support for .b128 type on instructions ld, ld.global.nc, ldu, st, mov and atom.
- Add support for instructions tensormap.replace, tensormap.cp_fenceproxy and support for qualifier .to_proxykind::from_proxykind on instruction fence.proxy to support modifying tensor-map.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.4 PTX ISA 8.2 的異動

**新功能（New Features）**

- Adds support for .mmio qualifier on ld and st instructions.
- Extends lop3 instruction to allow predicate destination.
- Extends multimem.ld_reduce instruction to support .acc::f32 qualifer to allow .f32 precision of the intermediate accumulation.
- Extends the asynchronous warpgroup-level matrix multiply-and-accumulate operation wgmma.mma_async to support .sp modifier that allows matrix multiply-accumulate operation when input matrix A is sparse.

**語意變更與釐清（Semantic Changes and Clarifications）**

- The .multicast::cluster qualifier on cp.async.bulk and cp.async.bulk.tensor instructions is optimized for target architecture sm_90a and may have substantially reduced performance on other targets and hence .multicast::cluster is advised to be used with sm_90a…

## 12.5 PTX ISA 8.1 的異動

**新功能（New Features）**

- Adds support for st.async and red.async instructions for asynchronous store and asynchronous reduction operations respectively on shared memory.
- Adds support for .oob modifier on half-precision fma instruction.
- Adds support for .satfinite saturation modifer on cvt instruction for .f16, .bf16 and .tf32 formats.
- Extends support for cvt with .e4m3/.e5m2 to sm_89.
- Extends atom and red instructions to support vector types.
- Adds support for special register %aggr_smem_size.
- Extends sured instruction with 64-bit min/max operations.
- Adds support for increased kernel parameter size of 32764 bytes.
- Adds support for multimem addresses in memory consistency model.
- Adds support for multimem.ld_reduce, multimem.st and multimem.red instructions to perform memory operations on multimem addresses.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.6 PTX ISA 8.0 的異動

**新功能（New Features）**

- Adds support for target sm_90a that supports specialized accelerated features.
- Adds support for asynchronous warpgroup-level matrix multiply-and-accumulate operation wgmma.
- Extends the asynchronous copy operations with bulk operations that operate on large data, including tensor data.
- Introduces packed integer types .u16x2 and .s16x2.
- Extends integer arithmetic instruction add to allow packed integer types .u16x2 and .s16x2.
- Extends integer arithmetic instructions min and max to allow packed integer types .u16x2 and .s16x2, as well as saturation modifier .relu on .s16x2 and .s32 types.
- Adds support for special register %current_graph_exec that identifies the currently executing CUDA device graph.
- Adds support for elect.sync instruction.
- Adds support for .unified attribute on functions and variables.
- Adds support for setmaxnreg instruction.
- Adds support for .sem qualifier on barrier.cluster instruction.
- Extends the fence instruction to allow opcode-specific synchronizaion using op_restrict qualifier.
- Adds support for .cluster scope on mbarrier.arrive, mbarrier.arrive_drop, mbarrier.test_wait and mbarrier.try_wait operations.
- Adds support for transaction count operations on mbarrier objects, specified with .expect_tx and .complete_tx qualifiers.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.7 PTX ISA 7.8 的異動

**新功能（New Features）**

- Adds support for sm_89 target architecture.
- Adds support for sm_90 target architecture.
- Extends bar and barrier instructions to accept optional scope qualifier .cta.
- Extends .shared state space qualifier with optional sub-qualifier ::cta.
- Adds support for movmatrix instruction which transposes a matrix in registers across a warp.
- Adds support for stmatrix instruction which stores one or more matrices to shared memory.
- Extends the .f64 floating point type mma operation with shapes .m16n8k4, .m16n8k8, and .m16n8k16.
- Extends add, sub, mul, set, setp, cvt, tanh, ex2, atom and red instructions with bf16 alternate floating point data format.
- Adds support for new alternate floating-point data formats .e4m3 and .e5m2.
- Extends cvt instruction to convert .e4m3 and .e5m2 alternate floating point data formats.
- Adds support for griddepcontrol instruction as a communication mechanism to control the execution of dependent grids.
- Extends mbarrier instruction to allow a new phase completion check operation try_wait.
- Adds support for new thread scope .cluster which is a set of Cooperative Thread Arrays (CTAs).
- Extends fence/membar, ld, st, atom, and red instructions to accept .cluster scope.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無

- …（另有 9 項，見官方文件）

## 12.8 PTX ISA 7.7 的異動

**新功能（New Features）**

- Extends isspacep and cvta instructions to include the .param state space for kernel function parameters.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.9 PTX ISA 7.6 的異動

**新功能（New Features）**

- Support for szext instruction which performs sign-extension or zero-extension on a specified value.
- Support for bmsk instruction which creates a bitmask of the specified width starting at the specified bit position.
- Support for special registers %reserved_smem_offset_begin, %reserved_smem_offset_end, %reserved_smem_offset_cap, %reserved_smem_offset<2>.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.10 PTX ISA 7.5 的異動

**新功能（New Features）**

- Debug information enhancements to support label difference and negative values in the .section debugging directive.
- Support for ignore-src operand on cp.async instruction.
- Extensions to the memory consistency model to introduce the following new concepts:
- A memory proxy as an abstract label for different methods of memory access.
- Virtual aliases as distinct memory addresses accessing the same physical memory location.
- Support for new fence.proxy and membar.proxy instructions to allow synchronization of memory accesses performed via virtual aliases.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.11 PTX ISA 7.4 的異動

**新功能（New Features）**

- Support for sm_87 target architecture.
- Support for .level::eviction_priority qualifier which allows specifying cache eviction priority hints on ld, ld.global.nc, st, and prefetch instructions.
- Support for .level::prefetch_size qualifier which allows specifying data prefetch hints on ld and cp.async instructions.
- Support for createpolicy instruction which allows construction of different types of cache eviction policies.
- Support for .level::cache_hint qualifier which allows the use of cache eviction policies with ld, ld.global.nc, st, atom, red and cp.async instructions.
- Support for applypriority and discard operations on cached data.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.12 PTX ISA 7.3 的異動

**新功能（New Features）**

- Extends mask() operator used in initializers to also support integer constant expression.
- Adds support for stack manpulation instructions that allow manipulating stack using stacksave and stackrestore instructions and allocation of per-thread stack using alloca instruction.

**語意變更與釐清（Semantic Changes and Clarifications）**

- The unimplemented version of alloca from the older PTX ISA specification has been replaced with new stack manipulation instructions in PTX ISA version 7.3.

## 12.13 PTX ISA 7.2 的異動

**新功能（New Features）**

- Enhances .loc directive to represent inline function information.
- Adds support to define labels inside the debug sections.
- Extends min and max instructions to support .xorsign and .abs modifiers.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.14 PTX ISA 7.1 的異動

**新功能（New Features）**

- Support for sm_86 target architecture.
- Adds a new operator, mask(), to extract a specific byte from variable’s address used in initializers.
- Extends tex and tld4 instructions to return an optional predicate that indicates if data at specified coordinates is resident in memory.
- Extends single-bit wmma and mma instructions to support .and operation.
- Extends mma instruction to support .sp modifier that allows matrix multiply-accumulate operation when input matrix A is sparse.
- Extends mbarrier.test_wait instruction to test the completion of specific phase parity.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.15 PTX ISA 7.0 的異動

**新功能（New Features）**

- Support for sm_80 target architecture.
- Adds support for asynchronous copy instructions that allow copying of data asynchronously from one state space to another.
- Adds support for mbarrier instructions that allow creation of mbarrier objects in memory and use of these objects to synchronize threads and asynchronous copy operations initiated by threads.
- Adds support for redux.sync instruction which allows reduction operation across threads in a warp.
- Adds support for new alternate floating-point data formats .bf16 and .tf32.
- Extends wmma instruction to support .f64 type with shape .m8n8k4.
- Extends wmma instruction to support .bf16 data format.
- Extends wmma instruction to support .tf32 data format with shape .m16n16k8.
- Extends mma instruction to support .f64 type with shape .m8n8k4.
- Extends mma instruction to support .bf16 and .tf32 data formats with shape .m16n8k8.
- Extends mma instruction to support new shapes .m8n8k128, .m16n8k4, .m16n8k16, .m16n8k32, .m16n8k64, .m16n8k128 and .m16n8k256.
- Extends abs and neg instructions to support .bf16 and .bf16x2 data formats.
- Extends min and max instructions to support .NaN modifier and .f16, .f16x2, .bf16 and .bf16x2 data formats.
- Extends fma instruction to support .relu saturation mode and .bf16 and .bf16x2 data formats.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無

- …（另有 3 項，見官方文件）

## 12.16 PTX ISA 6.5 的異動

**新功能（New Features）**

- Adds support for integer destination types for half precision comparison instruction set.
- Extends abs instruction to support .f16 and .f16x2 types.
- Adds support for cvt.pack instruction which allows converting two integer values and packing the results together.
- Adds new shapes .m16n8k8, .m8n8k16 and .m8n8k32 on the mma instruction.
- Adds support for ldmatrix instruction which loads one or more matrices from shared memory for mma instruction.
- Removed Features
- PTX ISA version 6.5 removes the following features:
- Support for .satfinite qualifier on floating point wmma.mma instruction has been removed. This support was deprecated since PTX ISA version 6.4.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.17 PTX ISA 6.4 的異動

**新功能（New Features）**

- Adds support for .noreturn directive which can be used to indicate a function does not return to it’s caller function.
- Adds support for mma instruction which allows performing matrix multiply-and-accumulate operation.
- Deprecated Features
- PTX ISA version 6.4 deprecates the following features:
- Support for .satfinite qualifier on floating point wmma.mma instruction.
- Removed Features
- PTX ISA version 6.4 removes the following features:
- Support for shfl and vote instructions without the .sync qualifier has been removed for .targetsm_70 and higher. This support was deprecated since PTX ISA version 6.0 as documented in PTX ISA version 6.2.

**語意變更與釐清（Semantic Changes and Clarifications）**

- Clarified that resolving references of a .weak symbol considers only .weak or .visible symbols with the same name and does not consider local symbols with the same name.
- Clarified that in cvt instruction, modifier .ftz can only be specified when either .atype or .dtype is .f32.

## 12.18 PTX ISA 6.3 的異動

**新功能（New Features）**

- Support for sm_75 target architecture.
- Adds support for a new instruction nanosleep that suspends a thread for a specified duration.
- Adds support for .alias directive which allows definining alias to function symbol.
- Extends atom instruction to perform .f16 addition operation and .cas.b16 operation.
- Extends red instruction to perform .f16 addition operation.
- The wmma instructions are extended to support multiplicand matrices of type .s8, .u8, .s4, .u4, .b1 and accumulator matrices of type .s32.

**語意變更與釐清（Semantic Changes and Clarifications）**

- Introduced the mandatory .aligned qualifier for all wmma instructions.
- Specified the alignment required for the base address and stride parameters passed to wmma.load and wmma.store.
- Clarified that layout of fragment returned by wmma operation is architecture dependent and passing wmma fragments around functions compiled for different link compatible SM architectures may not work as expected.
- Clarified that atomicity for {atom/red}.f16x2} operations is guranteed separately for each of the two .f16 elements but not guranteed to be atomic as single 32-bit access.

## 12.19 PTX ISA 6.2 的異動

**新功能（New Features）**

- A new instruction activemask for querying active threads in a warp.
- Extends atomic and reduction instructions to perform .f16x2 addition operation with mandatory .noftz qualifier.
- Deprecated Features
- PTX ISA version 6.2 deprecates the following features:
- The use of shfl and vote instructions without the .sync is deprecated retrospectively from PTX ISA version 6.0, which introduced the sm_70 architecture that implements Independent Thread Scheduling.

**語意變更與釐清（Semantic Changes and Clarifications）**

- Clarified that wmma instructions can be used in conditionally executed code only if it is known that all threads in the warp evaluate the condition identically, otherwise behavior is undefined.
- In the memory consistency model, the definition of morally strong operations was updated to exclude fences from the requirement of complete overlap since fences do not access memory.

## 12.20 PTX ISA 6.1 的異動

**新功能（New Features）**

- Support for sm_72 target architecture.
- Support for new matrix shapes 32x8x16 and 8x32x16 in wmma instruction.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.21 PTX ISA 6.0 的異動

**新功能（New Features）**

- Support for sm_70 target architecture.
- Specifies the memory consistency model for programs running on sm_70 and later architectures.
- Various extensions to memory instructions to specify memory synchronization semantics and scopes at which such synchronization can be observed.
- New instruction wmma for matrix operations which allows loading matrices from memory, performing multiply-and-accumulate on them and storing result in memory.
- Support for new barrier instruction.
- Extends neg instruction to support .f16 and .f16x2 types.
- A new instruction fns which allows finding n-th set bit in integer.
- A new instruction bar.warp.sync which allows synchronizing threads in warp.
- Extends vote and shfl instructions with .sync modifier which waits for specified threads before executing the vote and shfl operation respectively.
- A new instruction match.sync which allows broadcasting and comparing a value across threads in warp.
- A new instruction brx.idx which allows branching to a label indexed from list of potential targets.
- Support for unsized array parameter for .func which can be used to implement variadic functions.
- Support for .b16 integer type in dwarf-lines.
- Support for taking address of device function return parameters using mov instruction.

**語意變更與釐清（Semantic Changes and Clarifications）**

- …（另有 4 項，見官方文件）

## 12.22 PTX ISA 5.0 的異動

**新功能（New Features）**

- Support for sm_60, sm_61, sm_62 target architecture.
- Extends atomic and reduction instructions to perform double-precision add operation.
- Extends atomic and reduction instructions to specify scope modifier.
- A new .common directive to permit linking multiple object files containing declarations of the same symbol with different size.
- A new dp4a instruction which allows 4-way dot product with accumulate operation.
- A new dp2a instruction which allows 2-way dot product with accumulate operation.
- Support for special register %clock_hi.

**語意變更與釐清（Semantic Changes and Clarifications）**

- Semantics of cache modifiers on ld and st instructions were clarified to reflect cache operations are treated as performance hint only and do not change memory consistency behavior of the program.
- Semantics of volatile operations on ld and st instructions were clarified to reflect how volatile operations are handled by optimizing compiler.

## 12.23 PTX ISA 4.3 的異動

**新功能（New Features）**

- A new lop3 instruction which allows arbitrary logical operation on 3 inputs.
- Adds support for 64-bit computations in extended precision arithmetic instructions.
- Extends tex.grad instruction to support cube and acube geometries.
- Extends tld4 instruction to support a2d, cube and acube geometries.
- Extends tex and tld4 instructions to support optional operands for offset vector and depth compare.
- Extends txq instruction to support querying texture fields from specific LOD.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.24 PTX ISA 4.2 的異動

**新功能（New Features）**

- Support for sm_53 target architecture.
- Support for arithmetic, comparsion and texture instructions for .f16 and .f16x2 types.
- Support for memory_layout field for surfaces and suq instruction support for querying this field.

**語意變更與釐清（Semantic Changes and Clarifications）**

- Semantics for parameter passing under ABI were updated to indicate ld.param and st.param instructions used for argument passing cannot be predicated.
- Semantics of {atom/red}.add.f32 were updated to indicate subnormal inputs and results are flushed to sign-preserving zero for atomic operations on global memory; whereas atomic operations on shared memory preserve subnormal inputs and results and don’t flush t…

## 12.25 PTX ISA 4.1 的異動

**新功能（New Features）**

- Support for sm_37 and sm_52 target architectures.
- Support for new fields array_size, num_mipmap_levels and num_samples for Textures, and the txq instruction support for querying these fields.
- Support for new field array_size for Surfaces, and the suq instruction support for querying this field.
- Support for special registers %total_smem_size and %dynamic_smem_size.

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.26 PTX ISA 4.0 的異動

**新功能（New Features）**

- Support for sm_32 and sm_50 target architectures.
- Support for 64bit performance counter special registers %pm0_64,..,%pm7_64.
- A new istypep instruction.
- A new instruction, rsqrt.approx.ftz.f64 has been added to compute a fast approximation of the square root reciprocal of a value.
- Support for a new directive .attribute for specifying special attributes of a variable.
- Support for .managed variable attribute.

**語意變更與釐清（Semantic Changes and Clarifications）**

- The vote instruction semantics were updated to clearly indicate that an inactive thread in a warp contributes a 0 for its entry when participating in vote.ballot.b32.

## 12.27 PTX ISA 3.2 的異動

**新功能（New Features）**

- The texture instruction supports reads from multi-sample and multisample array textures.
- Extends .section debugging directive to include label + immediate expressions.
- Extends .file directive to include timestamp and file size information.

**語意變更與釐清（Semantic Changes and Clarifications）**

- The vavrg2 and vavrg4 instruction semantics were updated to indicate that instruction adds 1 only if Va[i] + Vb[i] is non-negative, and that the addition result is shifted by 1 (rather than being divided by 2).

## 12.28 PTX ISA 3.1 的異動

**新功能（New Features）**

- Support for sm_35 target architecture.
- Support for CUDA Dynamic Parallelism, which enables a kernel to create and synchronize new work.
- ld.global.nc for loading read-only global data though the non-coherent texture cache.
- A new funnel shift instruction, shf.
- Extends atomic and reduction instructions to perform 64-bit {and, or, xor} operations, and 64-bit integer {min, max} operations.
- Adds support for mipmaps.
- Adds support for indirect access to textures and surfaces.
- Extends support for generic addressing to include the .const state space, and adds a new operator, generic(), to form a generic address for .global or .const variables used in initializers.
- A new .weak directive to permit linking multiple object files containing declarations of the same symbol.

**語意變更與釐清（Semantic Changes and Clarifications）**

- PTX 3.1 redefines the default addressing for global variables in initializers, from generic addresses to offsets in the global state space. Legacy PTX code is treated as having an implicit generic() operator for each global variable used in an initializer. PTX…
- Instruction mad.f32 requires a rounding modifier for sm_20 and higher targets. However for PTX ISA version 3.0 and earlier, ptxas does not enforce this requirement and mad.f32 silently defaults to mad.rn.f32. For PTX ISA version 3.1, ptxas generates a warning…

## 12.29 PTX ISA 3.0 的異動

**新功能（New Features）**

- Support for sm_30 target architectures.
- SIMD video instructions.
- A new warp shuffle instruction.
- Instructions mad.cc and madc for efficient, extended-precision integer multiplication.
- Surface instructions with 3D and array geometries.
- The texture instruction supports reads from cubemap and cubemap array textures.
- Platform option .target debug to declare that a PTX module contains DWARF debug information.
- pmevent.mask, for triggering multiple performance monitor events.
- Performance monitor counter special registers %pm4..%pm7.

**語意變更與釐清（Semantic Changes and Clarifications）**

- Special register %gridid has been extended from 32-bits to 64-bits.
- PTX ISA version 3.0 deprecates module-scoped .reg and .local variables when compiling to the Application Binary Interface (ABI). When compiling without use of the ABI, module-scoped .reg and .local variables are supported as before. When compiling legacy PTX c…
- The shfl instruction semantics were updated to clearly indicate that value of source operand a is unpredictable for inactive and predicated-off threads within the warp.
- PTX modules no longer allow duplicate .version directives. This feature was unimplemented, so there is no semantic change.
- Unimplemented instructions suld.p and sust.p.{u32,s32,f32} have been removed.

## 12.30 PTX ISA 2.3 的異動

**新功能（New Features）**

- PTX 2.3 adds support for texture arrays. The texture array feature supports access to an array of 1D or 2D textures, where an integer indexes into the array of textures, and then one or two single-precision floating point coordinates are used to address within…
- PTX 2.3 adds a new directive, .address_size, for specifying the size of addresses.
- Variables in .const and .global state spaces are initialized to zero by default.

**語意變更與釐清（Semantic Changes and Clarifications）**

- The semantics of the .maxntid directive have been updated to match the current implementation. Specifically, .maxntid only guarantees that the total number of threads in a thread block does not exceed the maximum. Previously, the semantics indicated that the m…
- Bit field extract and insert instructions BFE and BFI now indicate that the len and pos operands are restricted to the value range 0..255.
- Unimplemented instructions {atom,red}.{min,max}.f32 have been removed.

## 12.31 PTX ISA 2.2 的異動

**新功能（New Features）**

- PTX 2.2 adds a new directive for specifying kernel parameter attributes; specifically, there is a new directives for specifying that a kernel parameter is a pointer, for specifying to which state space the parameter points, and for optionally specifying the al…
- PTX 2.2 adds a new field named force_unnormalized_coords to the .samplerref opaque type. This field is used in the independent texturing mode to override the normalized_coords field in the texture header. This field is needed to support languages such as OpenC…
- PTX 2.2 deprecates explicit constant banks and supports a large, flat address space for the .const state space. Legacy PTX that uses explicit constant banks is still supported.
- PTX 2.2 adds a new tld4 instruction for loading a component (r, g, b, or a) from the four texels compising the bilinear interpolation footprint of a given texture location. This instruction may be used to compute higher-precision bilerp results in software, or…

**語意變更與釐清（Semantic Changes and Clarifications）**

- 無


## 12.32 PTX ISA 2.1 的異動

**新功能（New Features）**

- The underlying, stack-based ABI is supported in PTX ISA version 2.1 for sm_2x targets.
- Support for indirect calls has been implemented for sm_2x targets.
- New directives, .branchtargets and .calltargets, have been added for specifying potential targets for indirect branches and indirect function calls. A .callprototype directive has been added for declaring the type signatures for indirect function calls.
- The names of .global and .const variables can now be specified in variable initializers to represent their addresses.
- A set of thirty-two driver-specific execution environment special registers has been added. These are named %envreg0..%envreg31.
- Textures and surfaces have new fields for channel data type and channel order, and the txq and suq instructions support queries for these fields.
- Directive .minnctapersm has replaced the .maxnctapersm directive.
- Directive .reqntid has been added to allow specification of exact CTA dimensions.
- A new instruction, rcp.approx.ftz.f64, has been added to compute a fast, gross approximate reciprocal.

**語意變更與釐清（Semantic Changes and Clarifications）**

- A warning is emitted if .minnctapersm is specified without also specifying .maxntid.

## 12.33 PTX ISA 2.0 的異動

**新功能（New Features）**

- Floating Point Extensions
- This section describes the floating-point changes in PTX ISA version 2.0 for sm_20 targets. The goal is to achieve IEEE 754 compliance wherever possible, while maximizing backward compatibility with legacy PTX ISA version 1.x code and sm_1x targets.
- The changes from PTX ISA version 1.x are as follows:
- Single-precision instructions support subnormal numbers by default for sm_20 targets. The .ftz modifier may be used to enforce backward compatibility with sm_1x.
- Single-precision add, sub, and mul now support .rm and .rp rounding modifiers for sm_20 targets.
- A single-precision fused multiply-add (fma) instruction has been added, with support for IEEE 754 compliant rounding modifiers and support for subnormal numbers. The fma.f32 instruction also supports .ftz and .sat modifiers. fma.f32 requires sm_20. The mad.f32…
- The mad.f32 instruction without rounding is retained so that compilers can generate code for sm_1x targets. When code compiled for sm_1x is executed on sm_20 devices, mad.f32 maps to fma.rn.f32.
- Single- and double-precision div, rcp, and sqrt with IEEE 754 compliant rounding have been added. These are indicated by the use of a rounding modifier and require sm_20.
- Instructions testp and copysign have been added.
- New Instructions
- A load uniform instruction, ldu, has been added.
- Surface instructions support additional .clamp modifiers, .clamp and .zero.
- Instruction sust now supports formatted surface stores.
- A count leading zeros instruction, clz, has been added.

**語意變更與釐清（Semantic Changes and Clarifications）**

- …（另有 25 項，見官方文件）

---
上一章：[[CUDA-PTX-Ch11-Directives]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch13-PragmaStrings]]
