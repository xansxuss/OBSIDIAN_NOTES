---
title: PTX ISA Ch11 - Directives
source: https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#directives
author: NVIDIA Corporation
published: 2024-08-01
created: 2026-11-12
description: PTX 指示詞：.version/.target、.entry/.func、控制流程、效能調校（.maxnreg 等）、偵錯、連結與 cluster 維度指示詞。
categorization: processor_architecture/GPU/nvidia/CUDA/PTX
tags:
  - PTX
  - GPU
  - nvidia
  - ISA
  - directives
  - entry
  - linking
  - cluster
---

# 第 11 章 Directives

> 官方章節：11. Directives（11.1 Module、11.2 Kernel/Function、11.3 Control Flow、11.4 Performance-Tuning、11.5 Debugging、11.6 Linking、11.7 Cluster Dimension）
> 相關：[[CUDA-PTX-Ch04-Syntax]]、[[CUDA-PTX-Ch07-AbstractingTheABI]]、[[CUDA-PTX-Ch13-PragmaStrings]]、[[CUDA-NVCC-Ch05-GPUCompilation|NVCC GPU 編譯]]

- 指示詞（directive）以 `.` 開頭，描述模組、函式、資源限制與偵錯資訊，不產生指令。
- 最小 PTX 檔頭：

```ptx
.version 8.5
.target sm_90
.address_size 64

.visible .entry kern(.param .u64 p)
{
    ret;
}
```
- 對應 CUDA C++：`__launch_bounds__(maxThreads, minBlocks)` → `.maxntid`／`.minnctapersm`；`__cluster_dims__` → `.reqnctapercluster`；`-maxrregcount` → `.maxnreg`。

## 指示詞一覽
| 章節 | 指示詞 | 用途 |
|------|--------|------|
| 11.1.1 | `.version` | 宣告 PTX ISA 版本（主.次） |
| 11.1.2 | `.target` | 宣告目標架構 sm_XX 與選項（texmode、debug、map_f64_to_f32） |
| 11.1.3 | `.address_size` | 宣告位址大小 32 或 64 位元 |
| 11.2.1 | `.entry` | 宣告 kernel 入口點 |
| 11.2.2 | `.func` | 宣告（或定義）device 函式 |
| 11.2.3 | `.alias` | 為函式定義別名 |
| 11.3.1 | `.branchtargets` | 列出 brx.idx 的可能分支目標 |
| 11.3.2 | `.calltargets` | 列出間接呼叫的可能目標 |
| 11.3.3 | `.callprototype` | 宣告間接呼叫的函式原型 |
| 11.4.1 | `.maxnreg` | 限制每個執行緒的暫存器數 |
| 11.4.2 | `.maxntid` | 宣告 CTA 最大執行緒數（各維度） |
| 11.4.3 | `.reqntid` | 要求 CTA 必須剛好是指定維度 |
| 11.4.4 | `.minnctapersm` | 每個 SM 至少駐留的 CTA 數 |
| 11.4.5 | `.maxnctapersm (deprecated)` | 已棄用，改用 .minnctapersm |
| 11.4.6 | `.noreturn` | 標示函式不會返回 |
| 11.4.7 | `.pragma` | 傳遞給 ptxas 的提示字串 |
| 11.5.1 | `@@dwarf` | 舊式 DWARF 偵錯資料語法（已由 .section 取代） |
| 11.5.2 | `.section` | 定義偵錯資訊區段 |
| 11.5.3 | `.file` | 偵錯：宣告原始檔 |
| 11.5.4 | `.loc` | 偵錯：標示原始碼行號 |
| 11.6.1 | `.extern` | 宣告外部符號 |
| 11.6.2 | `.visible` | 讓符號可被外部連結 |
| 11.6.3 | `.weak` | 弱符號（可被覆蓋） |
| 11.6.4 | `.common` | common 符號（未初始化的共用定義） |
| 11.7.1 | `.reqnctapercluster` | 要求 cluster 的 CTA 維度（sm_90） |
| 11.7.2 | `.explicitcluster` | 標示 kernel 必須以明確 cluster 啟動 |
| 11.7.3 | `.maxclusterrank` | 限制 cluster 的最大 rank 數 |

## 11.1 PTX Module Directives

> 概念說明（官方節錄）：The following directives declare the PTX ISA version of the code in the module, the target architecture for which the code was generated, and the size of addresses within the PTX module. .version

### 11.1.1 `.version`

- 用途：宣告 PTX ISA 版本（主.次）
- 官方摘要：PTX ISA version number.
- 語法：

```ptx
.version  major.minor    // major, minor are integers
```
- 說明（官方節錄）：Specifies the PTX language version number. The major number is incremented when there are incompatible changes to the PTX language, such as changes to the syntax or semantics. The version major number is used by the PTX compiler to ensure correct execution of legacy PTX code. The minor number is incremented when new features are added to PTX.
- 語意（官方節錄）：Indicates that this module must be compiled with tools that support an equal or greater version number. Each PTX module must begin with a .version directive, and no other .version directive is allowed anywhere else within the module.
- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.version 3.1
.version 3.0
.version 2.3
```

### 11.1.2 `.target`

- 用途：宣告目標架構 sm_XX 與選項（texmode、debug、map_f64_to_f32）
- 官方摘要：Architecture and Platform target.
- 語法：

```ptx
.target stringlist         // comma separated list of target specifiers
string = { sm_90a, sm_90,               // sm_9x target architectures
           sm_80, sm_86, sm_87, sm_89,  // sm_8x target architectures
           sm_70, sm_72, sm_75,         // sm_7x target architectures
           sm_60, sm_61, sm_62,         // sm_6x target architectures
           sm_50, sm_52, sm_53,         // sm_5x target architectures
           sm_30, sm_32, sm_35, sm_37,  // sm_3x target architectures
           sm_20,                       // sm_2x target architectures
           sm_10, sm_11, sm_12, sm_13,  // sm_1x target architectures
           texmode_unified, texmode_independent,   // texturing mode
           debug,                                  // platform option
           map_f64_to_f32 };                       // platform option
```
- 說明（官方節錄）：Specifies the set of features in the target architecture for which the current PTX code was generated. In general, generations of SM architectures follow an onion layer model, where each generation adds new features and retains all features of previous generations. The onion layer model allows the PTX code generated for a given target to be run on later generation devices. Target architectures with suffix “a”, such as sm_90a, include architecture-accelerated features that are supported on the specified architecture only, hence such targets do not follow the onion layer model. Therefore, PTX co…
- 語意（官方節錄）：Each PTX module must begin with a .version directive, immediately followed by a .target directive containing a target architecture and optional platform options. A .target directive specifies a single target architecture, but subsequent .target directives can be used to change the set of target features allowed during parsing. A program with multiple .target directives will compile and run only on devices that support all features of the highest-numbered architecture listed in the program. PTX features are checked against the specified target architecture, and an error is generated if an unsup…
| Target | Description |
|---|---|
| sm_90 | Baseline feature set for sm_90 architecture. |
| sm_90a | Adds support for sm_90a accelerated wgmma and setmaxnreg instructions. |
| Target | Description |
|---|---|
| sm_80 | Baseline feature set for sm_80 architecture. |
| sm_86 | Adds support for .xorsign modifier on min and max instructions. |
| sm_87 | Baseline feature set for sm_86 architecture. |
| sm_89 | Baseline feature set for sm_86 architecture. |
| Target | Description |
|---|---|
| sm_70 | Baseline feature set for sm_70 architecture. |
| sm_72 | Adds support for integer multiplicand and accumulator matrices in wmma instructions. Adds support for cvt.pack instruction. |
| sm_75 | Adds support for sub-byte integer and single-bit multiplicant matrices in wmma instructions. Adds support for ldmatrix instruction. Adds support for movmatrix instruction. Adds support for tanh instruction. |
| Target | Description |
|---|---|
| sm_60 | Baseline feature set for sm_60 architecture. |
| sm_61 | Adds support for dp2a and dp4a instructions. |
| sm_62 | Baseline feature set for sm_61 architecture. |
| Target | Description |
|---|---|
| sm_50 | Baseline feature set for sm_50 architecture. |
| sm_52 | Baseline feature set for sm_50 architecture. |
| sm_53 | Adds support for arithmetic, comparsion and texture instructions for .f16 and .f16x2 types. |
| Target | Description |
|---|---|
| sm_30 | Baseline feature set for sm_30 architecture. |
| sm_32 | Adds 64-bit {atom,red}.{and,or,xor,min,max} instructions. Adds shf instruction. Adds ld.global.nc instruction. |
| sm_35 | Adds support for CUDA Dynamic Parallelism. |
| sm_37 | Baseline feature set for sm_35 architecture. |
| Target | Description |
|---|---|
| sm_20 | Baseline feature set for sm_20 architecture. |
| Target | Description |
|---|---|
| sm_10 | Baseline feature set for sm_10 architecture. Requires map_f64_to_f32 if any .f64 instructions used. |
| sm_11 | Adds 64-bit {atom,red}.{and,or,xor,min,max} instructions. Requires map_f64_to_f32 if any .f64 instructions used. |
| sm_12 | Adds {atom,red}.shared, 64-bit {atom,red}.global, vote instructions. Requires map_f64_to_f32 if any .f64 instructions used. |
| sm_13 | Adds double-precision support, including expanded rounding modifiers. Disallows use of map_f64_to_f32. |
- 備註（官方節錄）：Targets of the form compute_xx are also accepted as synonyms for sm_xx targets.
- PTX ISA 版本：Introduced in PTX ISA version 1.0. Target strings sm_10 and sm_11 introduced in PTX ISA version 1.0. Target strings sm_12 and sm_13 introduced in PTX ISA version 1.2. Texturing mode introduced in PTX ISA version 1.5. Target string sm_20 introduced in PTX ISA version 2.0. Target string sm_30 introduced in PTX ISA version 3.0. Platform option debug introduced in PTX ISA version 3.0. Target string sm…
- 目標架構：The .target directive is supported on all target architectures.
- 範例：

```ptx
.target sm_10       // baseline target architecture
.target sm_13       // supports double-precision
.target sm_20, texmode_independent
.target sm_90       // baseline target architecture
.target sm_90a      // PTX using arch accelerated features
```

### 11.1.3 `.address_size`

- 用途：宣告位址大小 32 或 64 位元
- 官方摘要：Address size used throughout PTX module.
- 語法：

```ptx
.address_size  address-size
address-size = { 32, 64 };
```
- 說明（官方節錄）：Specifies the address size assumed throughout the module by the PTX code and the binary DWARF information in PTX. Redefinition of this directive within a module is not allowed. In the presence of separate compilation all modules must specify (or default to) the same address size. The .address_size directive is optional, but it must immediately follow the .targetdirective if present within a module.
- 語意（官方節錄）：If the .address_size directive is omitted, the address size defaults to 32.
- PTX ISA 版本：Introduced in PTX ISA version 2.3.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
// example directives
   .address_size 32       // addresses are 32 bit
   .address_size 64       // addresses are 64 bit

// example of directive placement within a module
   .version 2.3
   .target sm_20
   .address_size 64
...
.entry foo () {
...
}
```

## 11.2 Specifying Kernel Entry Points and Functions

> 概念說明（官方節錄）：The following directives specify kernel entry points and functions. .entry

### 11.2.1 `.entry`

- 用途：宣告 kernel 入口點
- 官方摘要：Kernel entry point and body, with optional parameters.
- 語法：

```ptx
.entry kernel-name ( param-list )  kernel-body
.entry kernel-name  kernel-body
```
- 說明（官方節錄）：Defines a kernel entry point name, parameters, and body for the kernel function. Parameters are passed via .param space memory and are listed within an optional parenthesized parameter list. Parameters may be referenced by name within the kernel body and loaded into registers using ld.param{::entry} instructions. In addition to normal parameters, opaque .texref, .samplerref, and .surfref variables may be passed as parameters. These parameters can only be referenced by name within texture and surface load, store, and query instructions and cannot be accessed via ld.param instructions. The shape…
- 語意（官方節錄）：Specify the entry point for a kernel program. At kernel launch, the kernel dimensions and properties are established and made available via special registers, e.g., %ntid, %nctaid, etc.
- PTX ISA 版本：For PTX ISA version 1.4 and later, parameter variables are declared in the kernel parameter list. For PTX ISA versions 1.0 through 1.3, parameter variables are declared in the kernel body. The maximum memory size supported by PTX for normal (non-opaque type) parameters is 32764 bytes. Depending upon the PTX ISA version, the parameter size limit varies. The following table shows the allowed paramet…
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.entry cta_fft
.entry filter ( .param .b32 x, .param .b32 y, .param .b32 z )
{
    .reg .b32 %r<99>;
    ld.param.b32  %r1, [x];
    ld.param.b32  %r2, [y];
    ld.param.b32  %r3, [z];
    ...
}

.entry prefix_sum ( .param .align 4 .s32 pitch[8000] )
{
    .reg .s32 %t;
    ld.param::entry.s32  %t, [pitch];
...
```

### 11.2.2 `.func`

- 用途：宣告（或定義）device 函式
- 官方摘要：Function definition.
- 語法：

```ptx
.func {.attribute(attr-list)} fname {.noreturn} function-body
.func {.attribute(attr-list)} fname (param-list) {.noreturn} function-body
.func {.attribute(attr-list)} (ret-param) fname (param-list) function-body
```
- 說明（官方節錄）：Defines a function, including input and return parameters and optional function body. An optional .noreturn directive indicates that the function does not return to the caller function. .noreturn directive cannot be specified on functions which have return parameters. See the description of .noreturn directive in Performance-Tuning Directives: .noreturn. An optional .attribute directive specifies additional information associated with the function. See the description of Variable and Function Attribute Directive: .attribute for allowed attributes. A .func definition with no body provides a fun…
- 語意（官方節錄）：The PTX syntax hides all details of the underlying calling convention and ABI. The implementation of parameter passing is left to the optimizing translator, which may use a combination of registers and stack locations to pass parameters. Release Notes For PTX ISA version 1.x code, parameters must be in the register state space, there is no stack, and recursion is illegal. PTX ISA versions 2.0 and later with target sm_20 or higher allow parameters in the .param state space, implements an ABI with stack, and supports recursion. PTX ISA versions 2.0 and later with target sm_20 or higher support a…
- PTX ISA 版本：Introduced in PTX ISA version 1.0. Support for unsized array parameter introduced in PTX ISA version 6.0. Support for .noreturn directive introduced in PTX ISA version 6.4. Support for .attribute directive introduced in PTX ISA version 8.0.
- 目標架構：Functions without unsized array parameter supported on all target architectures. Unsized array parameter requires sm_30 or higher. .noreturn directive requires sm_30 or higher. .attribute directive requires sm_90 or higher.
- 範例：

```ptx
.func (.reg .b32 rval) foo (.reg .b32 N, .reg .f64 dbl)
{
.reg .b32 localVar;

... use N, dbl;
other code;

mov.b32 rval,result;
ret;
}

...
call (fooval), foo, (val0, val1);  // return value in fooval
...
...
```

### 11.2.3 `.alias`

- 用途：為函式定義別名
- 官方摘要：Define an alias to existing function symbol.
- 語法：

```ptx
.alias fAlias, fAliasee;
```
- 說明（官方節錄）：.alias is a module scope directive that defines identifier fAlias to be an alias to function specified by fAliasee. Both fAlias and fAliasee are non-entry function symbols. Identifier fAlias is a function declaration without body. Identifier fAliasee is a function symbol which must be defined in the same module as .alias declaration. Function fAliasee cannot have .weak linkage. Prototype of fAlias and fAliasee must match. Program can use either fAlias or fAlisee identifiers to reference function defined with fAliasee.
- PTX ISA 版本：.alias directive introduced in PTX ISA 6.3.
- 目標架構：.alias directive requires sm_30 or higher.
- 範例：

```ptx
.visible .func foo(.param .u32 p) {
   ...
}
.visible .func bar(.param .u32 p);
.alias bar, foo;
.entry test()
{
      .param .u32 p;
      ...
      call foo, (p);       // call foo directly
       ...
       .param .u32 p;
       call bar, (p);        // call foo through alias
}
...
```

## 11.3 Control Flow Directives

> 概念說明（官方節錄）：PTX provides directives for specifying potential targets for brx.idx and call instructions. See the descriptions of brx.idx and call for more information. .branchtargets

### 11.3.1 `.branchtargets`

- 用途：列出 brx.idx 的可能分支目標
- 官方摘要：Declare a list of potential branch targets.
- 語法：

```ptx
Label:   .branchtargets  list-of-labels ;
```
- 說明（官方節錄）：Declares a list of potential branch targets for a subsequent brx.idx, and associates the list with the label at the start of the line. All control flow labels in the list must occur within the same function as the declaration. The list of labels may use the compact, shorthand syntax for enumerating a range of labels having a common prefix, similar to the syntax described in Parameterized Variable Names.
- PTX ISA 版本：Introduced in PTX ISA version 2.1.
- 目標架構：Requires sm_20 or higher.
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

.function bar() {
...
```

### 11.3.2 `.calltargets`

- 用途：列出間接呼叫的可能目標
- 官方摘要：Declare a list of potential call targets.
- 語法：

```ptx
Label:   .calltargets  list-of-functions ;
```
- 說明（官方節錄）：Declares a list of potential call targets for a subsequent indirect call, and associates the list with the label at the start of the line. All functions named in the list must be declared prior to the .calltargets directive, and all functions must have the same type signature.
- PTX ISA 版本：Introduced in PTX ISA version 2.1.
- 目標架構：Requires sm_20 or higher.
- 範例：

```ptx
calltgt:  .calltargets  fastsin, fastcos;
...
@p   call  (%f1), %r0, (%x), calltgt;
...
```

### 11.3.3 `.callprototype`

- 用途：宣告間接呼叫的函式原型
- 官方摘要：Declare a prototype for use in an indirect call.
- 語法：

```ptx
// no input or return parameters
label: .callprototype _ .noreturn;
// input params, no return params
label: .callprototype _ (param-list) .noreturn;
// no input params, // return params
label: .callprototype (ret-param) _ ;
// input, return parameters
label: .callprototype (ret-param) _ (param-list);
```
- 說明（官方節錄）：Defines a prototype with no specific function name, and associates the prototype with a label. The prototype may then be used in indirect call instructions where there is incomplete knowledge of the possible call targets. Parameters may have either base types in the register or parameter state spaces, or array types in parameter state space. The sink symbol '_' may be used to avoid dummy parameter names. An optional .noreturn directive indicates that the function does not return to the caller function. .noreturn directive cannot be specified on functions which have return parameters. See the d…
- PTX ISA 版本：Introduced in PTX ISA version 2.1. Support for .noreturn directive introduced in PTX ISA version 6.4.
- 目標架構：Requires sm_20 or higher. .noreturn directive requires sm_30 or higher.
- 範例：

```ptx
Fproto1: .callprototype  _ ;
Fproto2: .callprototype  _ (.param .f32 _);
Fproto3: .callprototype  (.param .u32 _) _ ;
Fproto4: .callprototype  (.param .u32 _) _ (.param .f32 _);
...
@p   call  (%val), %r0, (%f1), Fproto4;
...

// example of array parameter
Fproto5: .callprototype _ (.param .b8 _[12]);

Fproto6: .callprototype  _ (.param .f32 _) .noreturn;
...
@p   call  %r0, (%f1), Fproto6;
...
```

## 11.4 Performance-Tuning Directives

> 概念說明（官方節錄）：To provide a mechanism for low-level performance tuning, PTX supports the following directives, which pass information to the backend optimizing compiler. .maxnreg

### 11.4.1 `.maxnreg`

- 用途：限制每個執行緒的暫存器數
- 官方摘要：Maximum number of registers that can be allocated per thread.
- 語法：

```ptx
.maxnreg n
```
- 說明（官方節錄）：Declare the maximum number of registers per thread in a CTA.
- 語意（官方節錄）：The compiler guarantees that this limit will not be exceeded. The actual number of registers used may be less; for example, the backend may be able to compile to fewer registers, or the maximum number of registers may be further constrained by .maxntid and .maxctapersm.
- PTX ISA 版本：Introduced in PTX ISA version 1.3.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.entry foo .maxnreg 16 { ... }  // max regs per thread = 16
```

### 11.4.2 `.maxntid`

- 用途：宣告 CTA 最大執行緒數（各維度）
- 官方摘要：Maximum number of threads in the thread block (CTA).
- 語法：

```ptx
.maxntid nx
.maxntid nx, ny
.maxntid nx, ny, nz
```
- 說明（官方節錄）：Declare the maximum number of threads in the thread block (CTA). This maximum is specified by giving the maximum extent of each dimension of the 1D, 2D, or 3D CTA.  The maximum number of threads is the product of the maximum extent in each dimension.
- 語意（官方節錄）：The maximum number of threads in the thread block, computed as the product of the maximum extent specified for each dimension, is guaranteed not to be exceeded in any invocation of the kernel in which this directive appears. Exceeding the maximum number of threads results in a runtime error or kernel launch failure. Note that this directive guarantees that the total number of threads does not exceed the maximum, but does not guarantee that the limit in any particular dimension is not exceeded.
- PTX ISA 版本：Introduced in PTX ISA version 1.3.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.entry foo .maxntid 256       { ... }  // max threads = 256
.entry bar .maxntid 16,16,4   { ... }  // max threads = 1024
```

### 11.4.3 `.reqntid`

- 用途：要求 CTA 必須剛好是指定維度
- 官方摘要：Number of threads in the thread block (CTA).
- 語法：

```ptx
.reqntid nx
.reqntid nx, ny
.reqntid nx, ny, nz
```
- 說明（官方節錄）：Declare the number of threads in the thread block (CTA) by specifying the extent of each dimension of the 1D, 2D, or 3D CTA. The total number of threads is the product of the number of threads in each dimension.
- 語意（官方節錄）：The size of each CTA dimension specified in any invocation of the kernel is required to be equal to that specified in this directive. Specifying a different CTA dimension at launch will result in a runtime error or kernel launch failure.
- 備註（官方節錄）：The .reqntid directive cannot be used in conjunction with the .maxntid directive.
- PTX ISA 版本：Introduced in PTX ISA version 2.1.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.entry foo .reqntid 256       { ... }  // num threads = 256
.entry bar .reqntid 16,16,4   { ... }  // num threads = 1024
```

### 11.4.4 `.minnctapersm`

- 用途：每個 SM 至少駐留的 CTA 數
- 官方摘要：Minimum number of CTAs per SM.
- 語法：

```ptx
.minnctapersm ncta
```
- 說明（官方節錄）：Declare the minimum number of CTAs from the kernel’s grid to be mapped to a single multiprocessor (SM).
- 備註（官方節錄）：Optimizations based on .minnctapersm need either .maxntid or .reqntid to be specified as well. If the total number of threads on a single SM resulting from .minnctapersm and .maxntid / .reqntid exceed maximum number of threads supported by an SM then directive .minnctapersm will be ignored. In PTX ISA version 2.1 or higher, a warning is generated if .minnctapersm is specified without specifying either .maxntid or .reqntid.
- PTX ISA 版本：Introduced in PTX ISA version 2.0 as a replacement for .maxnctapersm.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.entry foo .maxntid 256 .minnctapersm 4 { ... }
```

### 11.4.5 `.maxnctapersm (deprecated)`

- 用途：已棄用，改用 .minnctapersm
- 官方摘要：Maximum number of CTAs per SM.
- 語法：

```ptx
.maxnctapersm ncta
```
- 說明（官方節錄）：Declare the maximum number of CTAs from the kernel’s grid that may be mapped to a single multiprocessor (SM).
- 備註（官方節錄）：Optimizations based on .maxnctapersm generally need .maxntid to be specified as well. The optimizing backend compiler uses .maxntid and .maxnctapersm to compute an upper-bound on per-thread register usage so that the specified number of CTAs can be mapped to a single multiprocessor. However, if the number of registers used by the backend is sufficiently lower than this bound, additional CTAs may be mapped to a single multiprocessor. For this reason, .maxnctapersm has been renamed to .minnctapersm in PTX ISA version 2.0.
- PTX ISA 版本：Introduced in PTX ISA version 1.3. Deprecated in PTX ISA version 2.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.entry foo .maxntid 256 .maxnctapersm 4 { ... }
```

### 11.4.6 `.noreturn`

- 用途：標示函式不會返回
- 官方摘要：Indicate that the function does not return to its caller function.
- 語法：

```ptx
.noreturn
```
- 說明（官方節錄）：Indicate that the function does not return to its caller function.
- 語意（官方節錄）：An optional .noreturn directive indicates that the function does not return to caller function. .noreturn directive can only be specified on device functions and must appear between a .func directive and its body. The directive cannot be specified on functions which have return parameters. If a function with .noreturn directive returns to the caller function at runtime, then the behavior is undefined.
- PTX ISA 版本：Introduced in PTX ISA version 6.4.
- 目標架構：Requires sm_30 or higher.
- 範例：

```ptx
.func foo .noreturn { ... }
```

### 11.4.7 `.pragma`

- 用途：傳遞給 ptxas 的提示字串
- 官方摘要：Pass directives to PTX backend compiler.
- 語法：

```ptx
.pragma list-of-strings ;
```
- 說明（官方節錄）：Pass module-scoped, entry-scoped, or statement-level directives to the PTX backend compiler. The .pragma directive may occur at module-scope, at entry-scope, or at statement-level.
- 語意（官方節錄）：The interpretation of .pragma directive strings is implementation-specific and has no impact on PTX semantics. See Descriptions of .pragma Strings for descriptions of the pragma strings defined in ptxas.
- PTX ISA 版本：Introduced in PTX ISA version 2.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.pragma "nounroll";    // disable unrolling in backend

// disable unrolling for current kernel
.entry foo .pragma "nounroll"; { ... }
```

## 11.5 Debugging Directives

> 概念說明（官方節錄）：DWARF-format debug information is passed through PTX modules using the following directives: @@DWARF

### 11.5.1 `@@dwarf`

- 用途：舊式 DWARF 偵錯資料語法（已由 .section 取代）
- 官方摘要：DWARF-format information.
- 語法：

```ptx
@@DWARF dwarf-string

dwarf-string may have one of the
.byte   byte-list   // comma-separated hexadecimal byte values
.4byte  int32-list  // comma-separated hexadecimal integers in range [0..2^32-1]
.quad   int64-list  // comma-separated hexadecimal integers in range [0..2^64-1]
.4byte  label
.quad   label
```
- PTX ISA 版本：Introduced in PTX ISA version 1.2. Deprecated as of PTX ISA version 2.0, replaced by .section directive.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
@@DWARF .section .debug_pubnames, "", @progbits
@@DWARF .byte   0x2b, 0x00, 0x00, 0x00, 0x02, 0x00
@@DWARF .4byte  .debug_info
@@DWARF .4byte  0x000006b5, 0x00000364, 0x61395a5f, 0x5f736f63
@@DWARF .4byte  0x6e69616d, 0x63613031, 0x6150736f, 0x736d6172
@@DWARF .byte   0x00, 0x00, 0x00, 0x00, 0x00
```

### 11.5.2 `.section`

- 用途：定義偵錯資訊區段
- 官方摘要：PTX section definition.
- 語法：

```ptx
.section section_name { dwarf-lines }

dwarf-lines have the following formats:
  .b8    byte-list       // comma-separated list of integers
                         // in range [-128..255]
  .b16   int16-list      // comma-separated list of integers
                         // in range [-2^15..2^16-1]
  .b32   int32-list      // comma-separated list of integers
                         // in range [-2^31..2^32-1]
  label:                 // Define label inside the debug section
  .b64   int64-list      // comma-separated list of integers
                         // in range [-2^63..2^64-1]
  .b32   label
  .b64   label
  .b32   label+imm       // a sum of label address plus a constant integer byte
                         // offset(signed, 32bit)
  .b64   label+imm       // a sum of label address plus a constant integer byte
                         // offset(signed, 64bit)
  .b32   label1-label2   // a difference in label addresses between labels in
                         // the same dwarf section (32bit)
  .b64   label3-label4   // a difference in label addresses between labels in
                         // the same dwarf section (64bit)
```
- PTX ISA 版本：Introduced in PTX ISA version 2.0, replaces @@DWARF syntax. label+imm expression introduced in PTX ISA version 3.2. Support for .b16 integers in dwarf-lines introduced in PTX ISA version 6.0. Support for defining label inside the DWARF section is introduced in PTX ISA version 7.2. label1-label2 expression introduced in PTX ISA version 7.5. Negative numbers in dwarf lines introduced in PTX ISA vers…
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.section .debug_pubnames
{
    .b32    LpubNames_end0-LpubNames_begin0
  LpubNames_begin0:
    .b8     0x2b, 0x00, 0x00, 0x00, 0x02, 0x00
    .b32    .debug_info
  info_label1:
    .b32    0x000006b5, 0x00000364, 0x61395a5f, 0x5f736f63
    .b32    0x6e69616d, 0x63613031, 0x6150736f, 0x736d6172
    .b8     0x00, 0x00, 0x00, 0x00, 0x00
  LpubNames_end0:
}

.section .debug_info
...
```

### 11.5.3 `.file`

- 用途：偵錯：宣告原始檔
- 官方摘要：Source file name.
- 語法：

```ptx
.file file_index "filename" {, timestamp, file_size}
```
- 說明（官方節錄）：Associates a source filename with an integer index. .loc directives reference source files by index. .file directive allows optionally specifying an unsigned number representing time of last modification and an unsigned integer representing size in bytes of source file. timestamp and file_size value can be 0 to indicate this information is not available. timestamp value is in format of C and C++ data type time_t. file_size is an unsigned 64-bit integer. The .file directive is allowed only in the outermost scope, i.e., at the same level as kernel and device function declarations.
- 語意（官方節錄）：If timestamp and file size are not specified, they default to 0.
- PTX ISA 版本：Introduced in PTX ISA version 1.0. Timestamp and file size introduced in PTX ISA version 3.2.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.file 1 "example.cu"
.file 2 "kernel.cu"
.file 1 “kernel.cu”, 1339013327, 64118
```

### 11.5.4 `.loc`

- 用途：偵錯：標示原始碼行號
- 官方摘要：Source file location.
- 語法：

```ptx
.loc file_index line_number column_position
.loc file_index line_number column_position,function_name label {+ immediate }, inlined_at file_index2 line_number2 column_position2
```
- 說明（官方節錄）：Declares the source file location (source file, line number, and column position) to be associated with lexically subsequent PTX instructions. .loc refers to file_index which is defined by a .file directive. To indicate PTX instructions that are generated from a function that got inlined, additional attribute .inlined_at can be specified as part of the .loc directive. .inlined_at attribute specifies source location at which the specified function is inlined. file_index2, line_number2, and column_position2 specify the location at which function is inlined. Source location specified as part of .…
- PTX ISA 版本：Introduced in PTX ISA version 1.0. function_name and inlined_at attributes are introduced in PTX ISA version 7.2.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.loc 2 4237 0
L1:                        // line 4237, col 0 of file #2,
                           // inherited from mov
    mov.u32  %r1,%r2;      // line 4237, col 0 of file #2
    add.u32  %r2,%r1,%r3;  // line 4237, col 0 of file #2
...
L2:                        // line 4239, col 5 of file #2,
                           // inherited from sub
    .loc 2 4239 5
    sub.u32  %r2,%r1,%r3;  // line 4239, col 5 of file #2
    .loc 1 21 3
    .loc 1 9 3, function_name info_string0, inlined_at 1 21 3
    ld.global.u32   %r1, [gg]; // Function at line 9
    setp.lt.s32 %p1, %r1, 8;   // inlined at line 21
...
```

## 11.6 Linking Directives

> 概念說明（官方節錄）：.extern .visible

### 11.6.1 `.extern`

- 用途：宣告外部符號
- 官方摘要：External symbol declaration.
- 語法：

```ptx
.extern identifier
```
- 說明（官方節錄）：Declares identifier to be defined external to the current module. The module defining such identifier must define it as .weak or .visible only once in a single object file. Extern declaration of symbol may appear multiple times and references to that get resolved against the single definition of that symbol.
- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.extern .global .b32 foo;  // foo is defined in another module
```

### 11.6.2 `.visible`

- 用途：讓符號可被外部連結
- 官方摘要：Visible (externally) symbol declaration.
- 語法：

```ptx
.visible identifier
```
- 說明（官方節錄）：Declares identifier to be globally visible. Unlike C, where identifiers are globally visible unless declared static, PTX identifiers are visible only within the current module unless declared .visible outside the current.
- PTX ISA 版本：Introduced in PTX ISA version 1.0.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.visible .global .b32 foo;  // foo will be externally visible
```

### 11.6.3 `.weak`

- 用途：弱符號（可被覆蓋）
- 官方摘要：Visible (externally) symbol declaration.
- 語法：

```ptx
.weak identifier
```
- 說明（官方節錄）：Declares identifier to be globally visible but weak. Weak symbols are similar to globally visible symbols, except during linking, weak symbols are only chosen after globally visible symbols during symbol resolution. Unlike globally visible symbols, multiple object files may declare the same weak symbol, and references to a symbol get resolved against a weak symbol only if no global symbols have the same name.
- PTX ISA 版本：Introduced in PTX ISA version 3.1.
- 目標架構：Supported on all target architectures.
- 範例：

```ptx
.weak .func (.reg .b32 val) foo;  // foo will be externally visible
```

### 11.6.4 `.common`

- 用途：common 符號（未初始化的共用定義）
- 官方摘要：Visible (externally) symbol declaration.
- 語法：

```ptx
.common identifier
```
- 說明（官方節錄）：Declares identifier to be globally visible but “common”. Common symbols are similar to globally visible symbols. However multiple object files may declare the same common symbol and they may have different types and sizes and references to a symbol get resolved against a common symbol with the largest size. Only one object file can initialize a common symbol and that must have the largest size among all other definitions of that common symbol from different object files. .common linking directive can be used only on variables with .global storage. It cannot be used on function symbols or on sy…
- PTX ISA 版本：Introduced in PTX ISA version 5.0.
- 目標架構：.common directive requires sm_20 or higher.
- 範例：

```ptx
.common .global .u32 gbl;
```

## 11.7 Cluster Dimension Directives

> 概念說明（官方節錄）：The following directives specify information about clusters: .reqnctapercluster

### 11.7.1 `.reqnctapercluster`

- 用途：要求 cluster 的 CTA 維度（sm_90）
- 官方摘要：Declare the number of CTAs in the cluster.
- 語法：

```ptx
.reqnctapercluster nx
.reqnctapercluster nx, ny
.reqnctapercluster nx, ny, nz
```
- 說明（官方節錄）：Set the number of thread blocks (CTAs) in the cluster by specifying the extent of each dimension of the 1D, 2D, or 3D cluster. The total number of CTAs is the product of the number of CTAs in each dimension. For kernels with .reqnctapercluster directive specified, runtime will use the specified values for configuring the launch if the same are not specified at launch time.
- 語意（官方節錄）：If cluster dimension is explicitly specified at launch time, it should be equal to the values specified in this directive. Specifying a different cluster dimension at launch will result in a runtime error or kernel launch failure.
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.entry foo .reqnctapercluster 2         { . . . }
.entry bar .reqnctapercluster 2, 2, 1   { . . . }
.entry ker .reqnctapercluster 3, 2      { . . . }
```

### 11.7.2 `.explicitcluster`

- 用途：標示 kernel 必須以明確 cluster 啟動
- 官方摘要：Declare that Kernel must be launched with cluster dimensions explicitly specified.
- 語法：

```ptx
.explicitcluster
```
- 說明（官方節錄）：Declares that this Kernel should be launched with cluster dimension explicitly specified.
- 語意（官方節錄）：Kernels with .explicitcluster directive must be launched with cluster dimension explicitly specified (either at launch time or via .reqnctapercluster), otherwise program will fail with runtime error or kernel launch failure.
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.entry foo .explicitcluster         { . . . }
```

### 11.7.3 `.maxclusterrank`

- 用途：限制 cluster 的最大 rank 數
- 官方摘要：Declare the maximum number of CTAs that can be part of the cluster.
- 語法：

```ptx
.maxclusterrank n
```
- 說明（官方節錄）：Declare the maximum number of thread blocks (CTAs) allowed to be part of the cluster.
- 語意（官方節錄）：Product of the number of CTAs in each cluster dimension specified in any invocation of the kernel is required to be less or equal to that specified in this directive. Otherwise invocation will result in a runtime error or kernel launch failure. The .maxclusterrank directive cannot be used in conjunction with the .reqnctapercluster directive.
- PTX ISA 版本：Introduced in PTX ISA version 7.8.
- 目標架構：Requires sm_90 or higher.
- 範例：

```ptx
.entry foo ..maxclusterrank 8         { . . . }
```

---
上一章：[[CUDA-PTX-Ch10-SpecialRegisters]]｜索引：[[PTX/_index|PTX ISA 索引]]｜下一章：[[CUDA-PTX-Ch12-ReleaseNotes]]
