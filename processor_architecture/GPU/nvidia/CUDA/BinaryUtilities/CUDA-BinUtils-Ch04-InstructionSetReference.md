---
title: CUDA Binary Utilities Ch04 Instruction Set Reference（指令集參考）
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-binary-utilities/index.html#instruction-set-reference
author: NVIDIA
published:
created: 2026-11-12
description: 各世代 GPU 的 SASS 原生指令集（Maxwell 至 Hopper）助記符與功能對照表，供閱讀 cuobjdump/nvdisasm 輸出時查閱。
categorization: processor_architecture/GPU/nvidia/CUDA/BinaryUtilities
tags:
  - CUDA
  - SASS
  - instruction-set
  - GPU架構
  - nvdisasm
---

# Ch04 Instruction Set Reference

> 上一章：[[CUDA-BinUtils-Ch03-nvdisasm]]　下一章：[[CUDA-BinUtils-Ch05-cuFilt]]　索引：[[BinaryUtilities/_index|BinaryUtilities 索引]]

本章列出各 GPU 架構的 **SASS**（原生機器指令）助記符。搭配 [[CUDA-BinUtils-Ch02-cuobjdump]] 的 `-sass` 與 [[CUDA-BinUtils-Ch03-nvdisasm]] 輸出閱讀；PTX 虛擬指令請見 PTX ISA 筆記。SASS 為各世代專屬、**不保證向前相容**，所以應用程式發佈時應內嵌 PTX 作後備（見 [[CUDA-NVCC-Ch05-GPUCompilation]]）。

## 指令格式與運算元記法
- 格式：`(instruction) (destination) (source1), (source2) ...`
- `RX`：一般暫存器；`SRX`：特殊系統暫存器；`PX`：述詞（predicate）暫存器（Maxwell/Pascal 稱 condition register）
- `URX` / `UPX`：uniform 暫存器 / uniform 述詞暫存器（Turing 起）
- `c[X][Y]`：常數記憶體（bank X、offset Y）
- `desc[URX][RY]`：記憶體描述子（Hopper 起）

## 4.1. Maxwell and Pascal Instruction Set

適用：Maxwell/Pascal（CC 5.x / 6.x）。共 108 條指令。

官方說明（節錄重點）：

- The Maxwell (Compute Capability 5.x) and the Pascal (Compute Capability 6.x) architectures have the following instruction set format:
- Valid destination and source locations include:
- RX for registers
- SRX for special system-controlled registers
- PX for condition registers
- c[X][Y] for constant memory


### Floating Point Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `FADD` | FP32 Add |
| `FCHK` | Single Precision FP Divide Range Check |
| `FCMP` | FP32 Compare to Zero and Select Source |
| `FFMA` | FP32 Fused Multiply and Add |
| `FMNMX` | FP32 Minimum/Maximum |
| `FMUL` | FP32 Multiply |
| `FSET` | FP32 Compare And Set |
| `FSETP` | FP32 Compare And Set Predicate |
| `FSWZADD` | FP32 Add used for FSWZ emulation |
| `MUFU` | Multi Function Operation |
| `RRO` | Range Reduction Operator FP |
| `DADD` | FP64 Add |
| `DFMA` | FP64 Fused Mutiply Add |
| `DMNMX` | FP64 Minimum/Maximum |
| `DMUL` | FP64 Multiply |
| `DSET` | FP64 Compare And Set |
| `DSETP` | FP64 Compare And Set Predicate |
| `HADD2` | FP16 Add |
| `HFMA2` | FP16 Fused Mutiply Add |
| `HMUL2` | FP16 Multiply |
| `HSET2` | FP16 Compare And Set |
| `HSETP2` | FP16 Compare And Set Predicate |

### Integer Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BFE` | Bit Field Extract |
| `BFI` | Bit Field Insert |
| `FLO` | Find Leading One |
| `IADD` | Integer Addition |
| `IADD3` | 3-input Integer Addition |
| `ICMP` | Integer Compare to Zero and Select Source |
| `IMAD` | Integer Multiply And Add |
| `IMADSP` | Extracted Integer Multiply And Add. |
| `IMNMX` | Integer Minimum/Maximum |
| `IMUL` | Integer Multiply |
| `ISCADD` | Scaled Integer Addition |
| `ISET` | Integer Compare And Set |
| `ISETP` | Integer Compare And Set Predicate |
| `LEA` | Compute Effective Address |
| `LOP` | Logic Operation |
| `LOP3` | 3-input Logic Operation |
| `POPC` | Population count |
| `SHF` | Funnel Shift |
| `SHL` | Shift Left |
| `SHR` | Shift Right |
| `XMAD` | Integer Short Multiply Add |

### Conversion Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `F2F` | Floating Point To Floating Point Conversion |
| `F2I` | Floating Point To Integer Conversion |
| `I2F` | Integer To Floating Point Conversion |
| `I2I` | Integer To Integer Conversion |

### Movement Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `MOV` | Move |
| `PRMT` | Permute Register Pair |
| `SEL` | Select Source with Predicate |
| `SHFL` | Warp Wide Register Shuffle |

### Predicate/CC Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `CSET` | Test Condition Code And Set |
| `CSETP` | Test Condition Code and Set Predicate |
| `PSET` | Combine Predicates and Set |
| `PSETP` | Combine Predicates and Set Predicate |
| `P2R` | Move Predicate Register To Register |
| `R2P` | Move Register To Predicate/CC Register |

### Texture Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `TEX` | Texture Fetch |
| `TLD` | Texture Load |
| `TLD4` | Texture Load 4 |
| `TXQ` | Texture Query |
| `TEXS` | Texture Fetch with scalar/non-vec4 source/destinations |
| `TLD4S` | Texture Load 4 with scalar/non-vec4 source/destinations |
| `TLDS` | Texture Load with scalar/non-vec4 source/destinations |

### Compute Load/Store Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `LD` | Load from generic Memory |
| `LDC` | Load Constant |
| `LDG` | Load from Global Memory |
| `LDL` | Load within Local Memory Window |
| `LDS` | Local within Shared Memory Window |
| `ST` | Store to generic Memory |
| `STG` | Store to global Memory |
| `STL` | Store to Local Memory |
| `STS` | Store to Shared Memory |
| `ATOM` | Atomic Operation on generic Memory |
| `ATOMS` | Atomic Operation on Shared Memory |
| `RED` | Reduction Operation on generic Memory |
| `CCTL` | Cache Control |
| `CCTLL` | Cache Control |
| `MEMBAR` | Memory Barrier |
| `CCTLT` | Texture Cache Control |

### Surface Memory Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `SUATOM` | Atomic Op on Surface Memory |
| `SULD` | Surface Load |
| `SURED` | Reduction Op on Surface Memory |
| `SUST` | Surface Store |

### Control Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BRA` | Relative Branch |
| `BRX` | Relative Branch Indirect |
| `JMP` | Absolute Jump |
| `JMX` | Absolute Jump Indirect |
| `SSY` | Set Synchronization Point |
| `SYNC` | Converge threads after conditional branch |
| `CAL` | Relative Call |
| `JCAL` | Absolute Call |
| `PRET` | Pre-Return From Subroutine |
| `RET` | Return From Subroutine |
| `BRK` | Break |
| `PBK` | Pre-Break |
| `CONT` | Continue |
| `PCNT` | Pre-continue |
| `EXIT` | Exit Program |
| `PEXIT` | Pre-Exit |
| `BPT` | BreakPoint/Trap |

### Miscellaneous Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `NOP` | No Operation |
| `CS2R` | Move Special Register to Register |
| `S2R` | Move Special Register to Register |
| `B2R` | Move Barrier To Register |
| `BAR` | Barrier Synchronization |
| `R2B` | Move Register to Barrier |
| `VOTE` | Vote Across SIMD Thread Group |

## 4.2. Volta Instruction Set

適用：Volta（CC 7.0 / 7.2）。共 130 條指令。

官方說明（節錄重點）：

- The Volta architecture (Compute Capability 7.x) has the following instruction set format:
- Valid destination and source locations include:
- RX for registers
- SRX for special system-controlled registers
- PX for predicate registers
- c[X][Y] for constant memory


### Floating Point Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `FADD` | FP32 Add |
| `FADD32I` | FP32 Add |
| `FCHK` | Floating-point Range Check |
| `FFMA32I` | FP32 Fused Multiply and Add |
| `FFMA` | FP32 Fused Multiply and Add |
| `FMNMX` | FP32 Minimum/Maximum |
| `FMUL` | FP32 Multiply |
| `FMUL32I` | FP32 Multiply |
| `FSEL` | Floating Point Select |
| `FSET` | FP32 Compare And Set |
| `FSETP` | FP32 Compare And Set Predicate |
| `FSWZADD` | FP32 Swizzle Add |
| `MUFU` | FP32 Multi Function Operation |
| `HADD2` | FP16 Add |
| `HADD2_32I` | FP16 Add |
| `HFMA2` | FP16 Fused Mutiply Add |
| `HFMA2_32I` | FP16 Fused Mutiply Add |
| `HMMA` | Matrix Multiply and Accumulate |
| `HMUL2` | FP16 Multiply |
| `HMUL2_32I` | FP16 Multiply |
| `HSET2` | FP16 Compare And Set |
| `HSETP2` | FP16 Compare And Set Predicate |
| `DADD` | FP64 Add |
| `DFMA` | FP64 Fused Mutiply Add |
| `DMUL` | FP64 Multiply |
| `DSETP` | FP64 Compare And Set Predicate |

### Integer Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BMSK` | Bitfield Mask |
| `BREV` | Bit Reverse |
| `FLO` | Find Leading One |
| `IABS` | Integer Absolute Value |
| `IADD` | Integer Addition |
| `IADD3` | 3-input Integer Addition |
| `IADD32I` | Integer Addition |
| `IDP` | Integer Dot Product and Accumulate |
| `IDP4A` | Integer Dot Product and Accumulate |
| `IMAD` | Integer Multiply And Add |
| `IMMA` | Integer Matrix Multiply and Accumulate |
| `IMNMX` | Integer Minimum/Maximum |
| `IMUL` | Integer Multiply |
| `IMUL32I` | Integer Multiply |
| `ISCADD` | Scaled Integer Addition |
| `ISCADD32I` | Scaled Integer Addition |
| `ISETP` | Integer Compare And Set Predicate |
| `LEA` | LOAD Effective Address |
| `LOP` | Logic Operation |
| `LOP3` | Logic Operation |
| `LOP32I` | Logic Operation |
| `POPC` | Population count |
| `SHF` | Funnel Shift |
| `SHL` | Shift Left |
| `SHR` | Shift Right |
| `VABSDIFF` | Absolute Difference |
| `VABSDIFF4` | Absolute Difference |

### Conversion Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `F2F` | Floating Point To Floating Point Conversion |
| `F2I` | Floating Point To Integer Conversion |
| `I2F` | Integer To Floating Point Conversion |
| `I2I` | Integer To Integer Conversion |
| `I2IP` | Integer To Integer Conversion and Packing |
| `FRND` | Round To Integer |

### Movement Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `MOV` | Move |
| `MOV32I` | Move |
| `PRMT` | Permute Register Pair |
| `SEL` | Select Source with Predicate |
| `SGXT` | Sign Extend |
| `SHFL` | Warp Wide Register Shuffle |

### Predicate Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `PLOP3` | Predicate Logic Operation |
| `PSETP` | Combine Predicates and Set Predicate |
| `P2R` | Move Predicate Register To Register |
| `R2P` | Move Register To Predicate Register |

### Load/Store Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `LD` | Load from generic Memory |
| `LDC` | Load Constant |
| `LDG` | Load from Global Memory |
| `LDL` | Load within Local Memory Window |
| `LDS` | Load within Shared Memory Window |
| `ST` | Store to Generic Memory |
| `STG` | Store to Global Memory |
| `STL` | Store to Local Memory |
| `STS` | Store to Shared Memory |
| `MATCH` | Match Register Values Across Thread Group |
| `QSPC` | Query Space |
| `ATOM` | Atomic Operation on Generic Memory |
| `ATOMS` | Atomic Operation on Shared Memory |
| `ATOMG` | Atomic Operation on Global Memory |
| `RED` | Reduction Operation on Generic Memory |
| `CCTL` | Cache Control |
| `CCTLL` | Cache Control |
| `ERRBAR` | Error Barrier |
| `MEMBAR` | Memory Barrier |
| `CCTLT` | Texture Cache Control |

### Texture Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `TEX` | Texture Fetch |
| `TLD` | Texture Load |
| `TLD4` | Texture Load 4 |
| `TMML` | Texture MipMap Level |
| `TXD` | Texture Fetch With Derivatives |
| `TXQ` | Texture Query |

### Surface Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `SUATOM` | Atomic Op on Surface Memory |
| `SULD` | Surface Load |
| `SURED` | Reduction Op on Surface Memory |
| `SUST` | Surface Store |

### Control Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BMOV` | Move Convergence Barrier State |
| `BPT` | BreakPoint/Trap |
| `BRA` | Relative Branch |
| `BREAK` | Break out of the Specified Convergence Barrier |
| `BRX` | Relative Branch Indirect |
| `BSSY` | Barrier Set Convergence Synchronization Point |
| `BSYNC` | Synchronize Threads on a Convergence Barrier |
| `CALL` | Call Function |
| `EXIT` | Exit Program |
| `JMP` | Absolute Jump |
| `JMX` | Absolute Jump Indirect |
| `KILL` | Kill Thread |
| `NANOSLEEP` | Suspend Execution |
| `RET` | Return From Subroutine |
| `RPCMOV` | PC Register Move |
| `RTT` | Return From Trap |
| `WARPSYNC` | Synchronize Threads in Warp |
| `YIELD` | Yield Control |

### Miscellaneous Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `B2R` | Move Barrier To Register |
| `BAR` | Barrier Synchronization |
| `CS2R` | Move Special Register to Register |
| `DEPBAR` | Dependency Barrier |
| `GETLMEMBASE` | Get Local Memory Base Address |
| `LEPC` | Load Effective PC |
| `NOP` | No Operation |
| `PMTRIG` | Performance Monitor Trigger |
| `R2B` | Move Register to Barrier |
| `S2R` | Move Special Register to Register |
| `SETCTAID` | Set CTA ID |
| `SETLMEMBASE` | Set Local Memory Base Address |
| `VOTE` | Vote Across SIMD Thread Group |

## 4.3. Turing Instruction Set

適用：Turing（CC 7.5）。共 163 條指令。

官方說明（節錄重點）：

- The Turing architecture (Compute Capability 7.5) have the following instruction set format:
- Valid destination and source locations include:
- RX for registers
- URX for uniform registers
- SRX for special system-controlled registers
- PX for predicate registers
- c[X][Y] for constant memory


### Floating Point Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `FADD` | FP32 Add |
| `FADD32I` | FP32 Add |
| `FCHK` | Floating-point Range Check |
| `FFMA32I` | FP32 Fused Multiply and Add |
| `FFMA` | FP32 Fused Multiply and Add |
| `FMNMX` | FP32 Minimum/Maximum |
| `FMUL` | FP32 Multiply |
| `FMUL32I` | FP32 Multiply |
| `FSEL` | Floating Point Select |
| `FSET` | FP32 Compare And Set |
| `FSETP` | FP32 Compare And Set Predicate |
| `FSWZADD` | FP32 Swizzle Add |
| `MUFU` | FP32 Multi Function Operation |
| `HADD2` | FP16 Add |
| `HADD2_32I` | FP16 Add |
| `HFMA2` | FP16 Fused Mutiply Add |
| `HFMA2_32I` | FP16 Fused Mutiply Add |
| `HMMA` | Matrix Multiply and Accumulate |
| `HMUL2` | FP16 Multiply |
| `HMUL2_32I` | FP16 Multiply |
| `HSET2` | FP16 Compare And Set |
| `HSETP2` | FP16 Compare And Set Predicate |
| `DADD` | FP64 Add |
| `DFMA` | FP64 Fused Mutiply Add |
| `DMUL` | FP64 Multiply |
| `DSETP` | FP64 Compare And Set Predicate |

### Integer Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BMMA` | Bit Matrix Multiply and Accumulate |
| `BMSK` | Bitfield Mask |
| `BREV` | Bit Reverse |
| `FLO` | Find Leading One |
| `IABS` | Integer Absolute Value |
| `IADD` | Integer Addition |
| `IADD3` | 3-input Integer Addition |
| `IADD32I` | Integer Addition |
| `IDP` | Integer Dot Product and Accumulate |
| `IDP4A` | Integer Dot Product and Accumulate |
| `IMAD` | Integer Multiply And Add |
| `IMMA` | Integer Matrix Multiply and Accumulate |
| `IMNMX` | Integer Minimum/Maximum |
| `IMUL` | Integer Multiply |
| `IMUL32I` | Integer Multiply |
| `ISCADD` | Scaled Integer Addition |
| `ISCADD32I` | Scaled Integer Addition |
| `ISETP` | Integer Compare And Set Predicate |
| `LEA` | LOAD Effective Address |
| `LOP` | Logic Operation |
| `LOP3` | Logic Operation |
| `LOP32I` | Logic Operation |
| `POPC` | Population count |
| `SHF` | Funnel Shift |
| `SHL` | Shift Left |
| `SHR` | Shift Right |
| `VABSDIFF` | Absolute Difference |
| `VABSDIFF4` | Absolute Difference |

### Conversion Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `F2F` | Floating Point To Floating Point Conversion |
| `F2I` | Floating Point To Integer Conversion |
| `I2F` | Integer To Floating Point Conversion |
| `I2I` | Integer To Integer Conversion |
| `I2IP` | Integer To Integer Conversion and Packing |
| `FRND` | Round To Integer |

### Movement Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `MOV` | Move |
| `MOV32I` | Move |
| `MOVM` | Move Matrix with Transposition or Expansion |
| `PRMT` | Permute Register Pair |
| `SEL` | Select Source with Predicate |
| `SGXT` | Sign Extend |
| `SHFL` | Warp Wide Register Shuffle |

### Predicate Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `PLOP3` | Predicate Logic Operation |
| `PSETP` | Combine Predicates and Set Predicate |
| `P2R` | Move Predicate Register To Register |
| `R2P` | Move Register To Predicate Register |

### Load/Store Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `LD` | Load from generic Memory |
| `LDC` | Load Constant |
| `LDG` | Load from Global Memory |
| `LDL` | Load within Local Memory Window |
| `LDS` | Load within Shared Memory Window |
| `LDSM` | Load Matrix from Shared Memory with Element Size Expansion |
| `ST` | Store to Generic Memory |
| `STG` | Store to Global Memory |
| `STL` | Store to Local Memory |
| `STS` | Store to Shared Memory |
| `MATCH` | Match Register Values Across Thread Group |
| `QSPC` | Query Space |
| `ATOM` | Atomic Operation on Generic Memory |
| `ATOMS` | Atomic Operation on Shared Memory |
| `ATOMG` | Atomic Operation on Global Memory |
| `RED` | Reduction Operation on Generic Memory |
| `CCTL` | Cache Control |
| `CCTLL` | Cache Control |
| `ERRBAR` | Error Barrier |
| `MEMBAR` | Memory Barrier |
| `CCTLT` | Texture Cache Control |

### Uniform Datapath Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `R2UR` | Move from Vector Register to a Uniform Register |
| `S2UR` | Move Special Register to Uniform Register |
| `UBMSK` | Uniform Bitfield Mask |
| `UBREV` | Uniform Bit Reverse |
| `UCLEA` | Load Effective Address for a Constant |
| `UFLO` | Uniform Find Leading One |
| `UIADD3` | Uniform Integer Addition |
| `UIADD3.64` | Uniform Integer Addition |
| `UIMAD` | Uniform Integer Multiplication |
| `UISETP` | Integer Compare and Set Uniform Predicate |
| `ULDC` | Load from Constant Memory into a Uniform Register |
| `ULEA` | Uniform Load Effective Address |
| `ULOP` | Logic Operation |
| `ULOP3` | Logic Operation |
| `ULOP32I` | Logic Operation |
| `UMOV` | Uniform Move |
| `UP2UR` | Uniform Predicate to Uniform Register |
| `UPLOP3` | Uniform Predicate Logic Operation |
| `UPOPC` | Uniform Population Count |
| `UPRMT` | Uniform Byte Permute |
| `UPSETP` | Uniform Predicate Logic Operation |
| `UR2UP` | Uniform Register to Uniform Predicate |
| `USEL` | Uniform Select |
| `USGXT` | Uniform Sign Extend |
| `USHF` | Uniform Funnel Shift |
| `USHL` | Uniform Left Shift |
| `USHR` | Uniform Right Shift |
| `VOTEU` | Voting across SIMD Thread Group with Results in Uniform Destination |

### Texture Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `TEX` | Texture Fetch |
| `TLD` | Texture Load |
| `TLD4` | Texture Load 4 |
| `TMML` | Texture MipMap Level |
| `TXD` | Texture Fetch With Derivatives |
| `TXQ` | Texture Query |

### Surface Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `SUATOM` | Atomic Op on Surface Memory |
| `SULD` | Surface Load |
| `SURED` | Reduction Op on Surface Memory |
| `SUST` | Surface Store |

### Control Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BMOV` | Move Convergence Barrier State |
| `BPT` | BreakPoint/Trap |
| `BRA` | Relative Branch |
| `BREAK` | Break out of the Specified Convergence Barrier |
| `BRX` | Relative Branch Indirect |
| `BRXU` | Relative Branch with Uniform Register Based Offset |
| `BSSY` | Barrier Set Convergence Synchronization Point |
| `BSYNC` | Synchronize Threads on a Convergence Barrier |
| `CALL` | Call Function |
| `EXIT` | Exit Program |
| `JMP` | Absolute Jump |
| `JMX` | Absolute Jump Indirect |
| `JMXU` | Absolute Jump with Uniform Register Based Offset |
| `KILL` | Kill Thread |
| `NANOSLEEP` | Suspend Execution |
| `RET` | Return From Subroutine |
| `RPCMOV` | PC Register Move |
| `RTT` | Return From Trap |
| `WARPSYNC` | Synchronize Threads in Warp |
| `YIELD` | Yield Control |

### Miscellaneous Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `B2R` | Move Barrier To Register |
| `BAR` | Barrier Synchronization |
| `CS2R` | Move Special Register to Register |
| `DEPBAR` | Dependency Barrier |
| `GETLMEMBASE` | Get Local Memory Base Address |
| `LEPC` | Load Effective PC |
| `NOP` | No Operation |
| `PMTRIG` | Performance Monitor Trigger |
| `R2B` | Move Register to Barrier |
| `S2R` | Move Special Register to Register |
| `SETCTAID` | Set CTA ID |
| `SETLMEMBASE` | Set Local Memory Base Address |
| `VOTE` | Vote Across SIMD Thread Group |

## 4.4. NVIDIA Ampere GPU and Ada Instruction Set

適用：Ampere / Ada（CC 8.0 / 8.6 / 8.9）。共 169 條指令。

官方說明（節錄重點）：

- The NVIDIA Ampere GPU and Ada architectures (Compute Capability 8.0 and 8.6) have the following instruction set format:
- Valid destination and source locations include:
- RX for registers
- URX for uniform registers
- SRX for special system-controlled registers
- PX for predicate registers
- UPX for uniform predicate registers
- c[X][Y] for constant memory


### Floating Point Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `FADD` | FP32 Add |
| `FADD32I` | FP32 Add |
| `FCHK` | Floating-point Range Check |
| `FFMA32I` | FP32 Fused Multiply and Add |
| `FFMA` | FP32 Fused Multiply and Add |
| `FMNMX` | FP32 Minimum/Maximum |
| `FMUL` | FP32 Multiply |
| `FMUL32I` | FP32 Multiply |
| `FSEL` | Floating Point Select |
| `FSET` | FP32 Compare And Set |
| `FSETP` | FP32 Compare And Set Predicate |
| `FSWZADD` | FP32 Swizzle Add |
| `MUFU` | FP32 Multi Function Operation |
| `HADD2` | FP16 Add |
| `HADD2_32I` | FP16 Add |
| `HFMA2` | FP16 Fused Mutiply Add |
| `HFMA2_32I` | FP16 Fused Mutiply Add |
| `HMMA` | Matrix Multiply and Accumulate |
| `HMNMX2` | FP16 Minimum / Maximum |
| `HMUL2` | FP16 Multiply |
| `HMUL2_32I` | FP16 Multiply |
| `HSET2` | FP16 Compare And Set |
| `HSETP2` | FP16 Compare And Set Predicate |
| `DADD` | FP64 Add |
| `DFMA` | FP64 Fused Mutiply Add |
| `DMMA` | Matrix Multiply and Accumulate |
| `DMUL` | FP64 Multiply |
| `DSETP` | FP64 Compare And Set Predicate |

### Integer Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BMMA` | Bit Matrix Multiply and Accumulate |
| `BMSK` | Bitfield Mask |
| `BREV` | Bit Reverse |
| `FLO` | Find Leading One |
| `IABS` | Integer Absolute Value |
| `IADD` | Integer Addition |
| `IADD3` | 3-input Integer Addition |
| `IADD32I` | Integer Addition |
| `IDP` | Integer Dot Product and Accumulate |
| `IDP4A` | Integer Dot Product and Accumulate |
| `IMAD` | Integer Multiply And Add |
| `IMMA` | Integer Matrix Multiply and Accumulate |
| `IMNMX` | Integer Minimum/Maximum |
| `IMUL` | Integer Multiply |
| `IMUL32I` | Integer Multiply |
| `ISCADD` | Scaled Integer Addition |
| `ISCADD32I` | Scaled Integer Addition |
| `ISETP` | Integer Compare And Set Predicate |
| `LEA` | LOAD Effective Address |
| `LOP` | Logic Operation |
| `LOP3` | Logic Operation |
| `LOP32I` | Logic Operation |
| `POPC` | Population count |
| `SHF` | Funnel Shift |
| `SHL` | Shift Left |
| `SHR` | Shift Right |
| `VABSDIFF` | Absolute Difference |
| `VABSDIFF4` | Absolute Difference |

### Conversion Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `F2F` | Floating Point To Floating Point Conversion |
| `F2I` | Floating Point To Integer Conversion |
| `I2F` | Integer To Floating Point Conversion |
| `I2I` | Integer To Integer Conversion |
| `I2IP` | Integer To Integer Conversion and Packing |
| `I2FP` | Integer to FP32 Convert and Pack |
| `F2IP` | FP32 Down-Convert to Integer and Pack |
| `FRND` | Round To Integer |

### Movement Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `MOV` | Move |
| `MOV32I` | Move |
| `MOVM` | Move Matrix with Transposition or Expansion |
| `PRMT` | Permute Register Pair |
| `SEL` | Select Source with Predicate |
| `SGXT` | Sign Extend |
| `SHFL` | Warp Wide Register Shuffle |

### Predicate Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `PLOP3` | Predicate Logic Operation |
| `PSETP` | Combine Predicates and Set Predicate |
| `P2R` | Move Predicate Register To Register |
| `R2P` | Move Register To Predicate Register |

### Load/Store Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `LD` | Load from generic Memory |
| `LDC` | Load Constant |
| `LDG` | Load from Global Memory |
| `LDGDEPBAR` | Global Load Dependency Barrier |
| `LDGSTS` | Asynchronous Global to Shared Memcopy |
| `LDL` | Load within Local Memory Window |
| `LDS` | Load within Shared Memory Window |
| `LDSM` | Load Matrix from Shared Memory with Element Size Expansion |
| `ST` | Store to Generic Memory |
| `STG` | Store to Global Memory |
| `STL` | Store to Local Memory |
| `STS` | Store to Shared Memory |
| `MATCH` | Match Register Values Across Thread Group |
| `QSPC` | Query Space |
| `ATOM` | Atomic Operation on Generic Memory |
| `ATOMS` | Atomic Operation on Shared Memory |
| `ATOMG` | Atomic Operation on Global Memory |
| `RED` | Reduction Operation on Generic Memory |
| `CCTL` | Cache Control |
| `CCTLL` | Cache Control |
| `ERRBAR` | Error Barrier |
| `MEMBAR` | Memory Barrier |
| `CCTLT` | Texture Cache Control |

### Uniform Datapath Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `R2UR` | Move from Vector Register to a Uniform Register |
| `REDUX` | Reduction of a Vector Register into a Uniform Register |
| `S2UR` | Move Special Register to Uniform Register |
| `UBMSK` | Uniform Bitfield Mask |
| `UBREV` | Uniform Bit Reverse |
| `UCLEA` | Load Effective Address for a Constant |
| `UF2FP` | Uniform FP32 Down-convert and Pack |
| `UFLO` | Uniform Find Leading One |
| `UIADD3` | Uniform Integer Addition |
| `UIADD3.64` | Uniform Integer Addition |
| `UIMAD` | Uniform Integer Multiplication |
| `UISETP` | Integer Compare and Set Uniform Predicate |
| `ULDC` | Load from Constant Memory into a Uniform Register |
| `ULEA` | Uniform Load Effective Address |
| `ULOP` | Logic Operation |
| `ULOP3` | Logic Operation |
| `ULOP32I` | Logic Operation |
| `UMOV` | Uniform Move |
| `UP2UR` | Uniform Predicate to Uniform Register |
| `UPLOP3` | Uniform Predicate Logic Operation |
| `UPOPC` | Uniform Population Count |
| `UPRMT` | Uniform Byte Permute |
| `UPSETP` | Uniform Predicate Logic Operation |
| `UR2UP` | Uniform Register to Uniform Predicate |
| `USEL` | Uniform Select |
| `USGXT` | Uniform Sign Extend |
| `USHF` | Uniform Funnel Shift |
| `USHL` | Uniform Left Shift |
| `USHR` | Uniform Right Shift |
| `VOTEU` | Voting across SIMD Thread Group with Results in Uniform Destination |

### Texture Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `TEX` | Texture Fetch |
| `TLD` | Texture Load |
| `TLD4` | Texture Load 4 |
| `TMML` | Texture MipMap Level |
| `TXD` | Texture Fetch With Derivatives |
| `TXQ` | Texture Query |

### Surface Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `SUATOM` | Atomic Op on Surface Memory |
| `SULD` | Surface Load |
| `SURED` | Reduction Op on Surface Memory |
| `SUST` | Surface Store |

### Control Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BMOV` | Move Convergence Barrier State |
| `BPT` | BreakPoint/Trap |
| `BRA` | Relative Branch |
| `BREAK` | Break out of the Specified Convergence Barrier |
| `BRX` | Relative Branch Indirect |
| `BRXU` | Relative Branch with Uniform Register Based Offset |
| `BSSY` | Barrier Set Convergence Synchronization Point |
| `BSYNC` | Synchronize Threads on a Convergence Barrier |
| `CALL` | Call Function |
| `EXIT` | Exit Program |
| `JMP` | Absolute Jump |
| `JMX` | Absolute Jump Indirect |
| `JMXU` | Absolute Jump with Uniform Register Based Offset |
| `KILL` | Kill Thread |
| `NANOSLEEP` | Suspend Execution |
| `RET` | Return From Subroutine |
| `RPCMOV` | PC Register Move |
| `WARPSYNC` | Synchronize Threads in Warp |
| `YIELD` | Yield Control |

### Miscellaneous Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `B2R` | Move Barrier To Register |
| `BAR` | Barrier Synchronization |
| `CS2R` | Move Special Register to Register |
| `DEPBAR` | Dependency Barrier |
| `GETLMEMBASE` | Get Local Memory Base Address |
| `LEPC` | Load Effective PC |
| `NOP` | No Operation |
| `PMTRIG` | Performance Monitor Trigger |
| `S2R` | Move Special Register to Register |
| `SETCTAID` | Set CTA ID |
| `SETLMEMBASE` | Set Local Memory Base Address |
| `VOTE` | Vote Across SIMD Thread Group |

## 4.5. Hopper Instruction Set

適用：Hopper（CC 9.0）。共 204 條指令。

官方說明（節錄重點）：

- The Hopper architecture (Compute Capability 9.0) has the following instruction set format:
- Valid destination and source locations include:
- RX for registers
- URX for uniform registers
- SRX for special system-controlled registers
- PX for predicate registers
- UPX for uniform predicate registers
- c[X][Y] for constant memory
- desc[URX][RY] for memory descriptors


### Floating Point Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `FADD` | FP32 Add |
| `FADD32I` | FP32 Add |
| `FCHK` | Floating-point Range Check |
| `FFMA32I` | FP32 Fused Multiply and Add |
| `FFMA` | FP32 Fused Multiply and Add |
| `FMNMX` | FP32 Minimum/Maximum |
| `FMUL` | FP32 Multiply |
| `FMUL32I` | FP32 Multiply |
| `FSEL` | Floating Point Select |
| `FSET` | FP32 Compare And Set |
| `FSETP` | FP32 Compare And Set Predicate |
| `FSWZADD` | FP32 Swizzle Add |
| `MUFU` | FP32 Multi Function Operation |
| `HADD2` | FP16 Add |
| `HADD2_32I` | FP16 Add |
| `HFMA2` | FP16 Fused Mutiply Add |
| `HFMA2_32I` | FP16 Fused Mutiply Add |
| `HMMA` | Matrix Multiply and Accumulate |
| `HMNMX2` | FP16 Minimum / Maximum |
| `HMUL2` | FP16 Multiply |
| `HMUL2_32I` | FP16 Multiply |
| `HSET2` | FP16 Compare And Set |
| `HSETP2` | FP16 Compare And Set Predicate |
| `DADD` | FP64 Add |
| `DFMA` | FP64 Fused Mutiply Add |
| `DMMA` | Matrix Multiply and Accumulate |
| `DMUL` | FP64 Multiply |
| `DSETP` | FP64 Compare And Set Predicate |

### Integer Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BMMA` | Bit Matrix Multiply and Accumulate |
| `BMSK` | Bitfield Mask |
| `BREV` | Bit Reverse |
| `FLO` | Find Leading One |
| `IABS` | Integer Absolute Value |
| `IADD` | Integer Addition |
| `IADD3` | 3-input Integer Addition |
| `IADD32I` | Integer Addition |
| `IDP` | Integer Dot Product and Accumulate |
| `IDP4A` | Integer Dot Product and Accumulate |
| `IMAD` | Integer Multiply And Add |
| `IMMA` | Integer Matrix Multiply and Accumulate |
| `IMNMX` | Integer Minimum/Maximum |
| `IMUL` | Integer Multiply |
| `IMUL32I` | Integer Multiply |
| `ISCADD` | Scaled Integer Addition |
| `ISCADD32I` | Scaled Integer Addition |
| `ISETP` | Integer Compare And Set Predicate |
| `LEA` | LOAD Effective Address |
| `LOP` | Logic Operation |
| `LOP3` | Logic Operation |
| `LOP32I` | Logic Operation |
| `POPC` | Population count |
| `SHF` | Funnel Shift |
| `SHL` | Shift Left |
| `SHR` | Shift Right |
| `VABSDIFF` | Absolute Difference |
| `VABSDIFF4` | Absolute Difference |
| `VHMNMX` | SIMD FP16 3-Input Minimum / Maximum |
| `VIADD` | SIMD Integer Addition |
| `VIADDMNMX` | SIMD Integer Addition and Fused Min/Max Comparison |
| `VIMNMX` | SIMD Integer Minimum / Maximum |
| `VIMNMX3` | SIMD Integer 3-Input Minimum / Maximum |

### Conversion Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `F2F` | Floating Point To Floating Point Conversion |
| `F2I` | Floating Point To Integer Conversion |
| `I2F` | Integer To Floating Point Conversion |
| `I2I` | Integer To Integer Conversion |
| `I2IP` | Integer To Integer Conversion and Packing |
| `I2FP` | Integer to FP32 Convert and Pack |
| `F2IP` | FP32 Down-Convert to Integer and Pack |
| `FRND` | Round To Integer |

### Movement Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `MOV` | Move |
| `MOV32I` | Move |
| `MOVM` | Move Matrix with Transposition or Expansion |
| `PRMT` | Permute Register Pair |
| `SEL` | Select Source with Predicate |
| `SGXT` | Sign Extend |
| `SHFL` | Warp Wide Register Shuffle |

### Predicate Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `PLOP3` | Predicate Logic Operation |
| `PSETP` | Combine Predicates and Set Predicate |
| `P2R` | Move Predicate Register To Register |
| `R2P` | Move Register To Predicate Register |

### Load/Store Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `FENCE` | Memory Visibility Guarantee for Shared or Global Memory |
| `LD` | Load from generic Memory |
| `LDC` | Load Constant |
| `LDG` | Load from Global Memory |
| `LDGDEPBAR` | Global Load Dependency Barrier |
| `LDGMC` | Reducing Load |
| `LDGSTS` | Asynchronous Global to Shared Memcopy |
| `LDL` | Load within Local Memory Window |
| `LDS` | Load within Shared Memory Window |
| `LDSM` | Load Matrix from Shared Memory with Element Size Expansion |
| `STSM` | Store Matrix to Shared Memory |
| `ST` | Store to Generic Memory |
| `STG` | Store to Global Memory |
| `STL` | Store to Local Memory |
| `STS` | Store to Shared Memory |
| `STAS` | Asynchronous Store to Distributed Shared Memory With Explicit Synchronization |
| `SYNCS` | Sync Unit |
| `MATCH` | Match Register Values Across Thread Group |
| `QSPC` | Query Space |
| `ATOM` | Atomic Operation on Generic Memory |
| `ATOMS` | Atomic Operation on Shared Memory |
| `ATOMG` | Atomic Operation on Global Memory |
| `REDAS` | Asynchronous Reduction on Distributed Shared Memory With Explicit Synchronization |
| `REDG` | Reduction Operation on Generic Memory |
| `CCTL` | Cache Control |
| `CCTLL` | Cache Control |
| `ERRBAR` | Error Barrier |
| `MEMBAR` | Memory Barrier |
| `CCTLT` | Texture Cache Control |

### Uniform Datapath Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `R2UR` | Move from Vector Register to a Uniform Register |
| `REDUX` | Reduction of a Vector Register into a Uniform Register |
| `S2UR` | Move Special Register to Uniform Register |
| `UBMSK` | Uniform Bitfield Mask |
| `UBREV` | Uniform Bit Reverse |
| `UCGABAR_ARV` | CGA Barrier Synchronization |
| `UCGABAR_WAIT` | CGA Barrier Synchronization |
| `UCLEA` | Load Effective Address for a Constant |
| `UF2FP` | Uniform FP32 Down-convert and Pack |
| `UFLO` | Uniform Find Leading One |
| `UIADD3` | Uniform Integer Addition |
| `UIADD3.64` | Uniform Integer Addition |
| `UIMAD` | Uniform Integer Multiplication |
| `UISETP` | Integer Compare and Set Uniform Predicate |
| `ULDC` | Load from Constant Memory into a Uniform Register |
| `ULEA` | Uniform Load Effective Address |
| `ULEPC` | Uniform Load Effective PC |
| `ULOP` | Logic Operation |
| `ULOP3` | Logic Operation |
| `ULOP32I` | Logic Operation |
| `UMOV` | Uniform Move |
| `UP2UR` | Uniform Predicate to Uniform Register |
| `UPLOP3` | Uniform Predicate Logic Operation |
| `UPOPC` | Uniform Population Count |
| `UPRMT` | Uniform Byte Permute |
| `UPSETP` | Uniform Predicate Logic Operation |
| `UR2UP` | Uniform Register to Uniform Predicate |
| `USEL` | Uniform Select |
| `USETMAXREG` | Release, Deallocate and Allocate Registers |
| `USGXT` | Uniform Sign Extend |
| `USHF` | Uniform Funnel Shift |
| `USHL` | Uniform Left Shift |
| `USHR` | Uniform Right Shift |
| `VOTEU` | Voting across SIMD Thread Group with Results in Uniform Destination |

### Warpgroup Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `BGMMA` | Bit Matrix Multiply and Accumulate Across Warps |
| `HGMMA` | Matrix Multiply and Accumulate Across a Warpgroup |
| `IGMMA` | Integer Matrix Multiply and Accumulate Across a Warpgroup |
| `QGMMA` | FP8 Matrix Multiply and Accumulate Across a Warpgroup |
| `WARPGROUP` | Warpgroup Synchronization |
| `WARPGROUPSET` | Set Warpgroup Counters |

### Tensor Memory Access Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `UBLKCP` | Bulk Data Copy |
| `UBLKPF` | Bulk Data Prefetch |
| `UBLKRED` | Bulk Data Copy from Shared Memory with Reduction |
| `UTMACCTL` | TMA Cache Control |
| `UTMACMDFLUSH` | TMA Command Flush |
| `UTMALDG` | Tensor Load from Global to Shared Memory |
| `UTMAPF` | Tensor Prefetch |
| `UTMAREDG` | Tensor Store from Shared to Global Memory with Reduction |
| `UTMASTG` | Tensor Store from Shared to Global Memory |

### Texture Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `TEX` | Texture Fetch |
| `TLD` | Texture Load |
| `TLD4` | Texture Load 4 |
| `TMML` | Texture MipMap Level |
| `TXD` | Texture Fetch With Derivatives |
| `TXQ` | Texture Query |

### Surface Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `SUATOM` | Atomic Op on Surface Memory |
| `SULD` | Surface Load |
| `SURED` | Reduction Op on Surface Memory |
| `SUST` | Surface Store |

### Control Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `ACQBULK` | Wait for Bulk Release Status Warp State |
| `BMOV` | Move Convergence Barrier State |
| `BPT` | BreakPoint/Trap |
| `BRA` | Relative Branch |
| `BREAK` | Break out of the Specified Convergence Barrier |
| `BRX` | Relative Branch Indirect |
| `BRXU` | Relative Branch with Uniform Register Based Offset |
| `BSSY` | Barrier Set Convergence Synchronization Point |
| `BSYNC` | Synchronize Threads on a Convergence Barrier |
| `CALL` | Call Function |
| `CGAERRBAR` | CGA Error Barrier |
| `ELECT` | Elect a Leader Thread |
| `ENDCOLLECTIVE` | Reset the MCOLLECTIVE mask |
| `EXIT` | Exit Program |
| `JMP` | Absolute Jump |
| `JMX` | Absolute Jump Indirect |
| `JMXU` | Absolute Jump with Uniform Register Based Offset |
| `KILL` | Kill Thread |
| `NANOSLEEP` | Suspend Execution |
| `PREEXIT` | Dependent Task Launch Hint |
| `RET` | Return From Subroutine |
| `RPCMOV` | PC Register Move |
| `WARPSYNC` | Synchronize Threads in Warp |
| `YIELD` | Yield Control |

### Miscellaneous Instructions

| Opcode | 說明（官方原文） |
|---|---|
| `B2R` | Move Barrier To Register |
| `BAR` | Barrier Synchronization |
| `CS2R` | Move Special Register to Register |
| `DEPBAR` | Dependency Barrier |
| `GETLMEMBASE` | Get Local Memory Base Address |
| `LEPC` | Load Effective PC |
| `NOP` | No Operation |
| `PMTRIG` | Performance Monitor Trigger |
| `S2R` | Move Special Register to Register |
| `SETCTAID` | Set CTA ID |
| `SETLMEMBASE` | Set Local Memory Base Address |
| `VOTE` | Vote Across SIMT Thread Group |

## 閱讀 SASS 的小提醒
- 助記符後綴（如 `.F32`、`.WIDE`、`.U32`）是型態/寬度修飾，細節以各指令實際輸出為準；官方本章僅列助記符與簡述。
- `@P0` / `@!P0` 前綴代表述詞執行；`BRA`、`EXIT` 等屬 Control Instructions。
- 想查暫存器壓力與資源，使用 `cuobjdump -res-usage`，詳見 [[CUDA-BinUtils-Ch02-cuobjdump]]。
