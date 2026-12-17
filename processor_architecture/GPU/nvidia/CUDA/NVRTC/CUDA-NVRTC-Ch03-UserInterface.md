---
title: CUDA NVRTC Ch03 - User Interface (API)
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#user-interface
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: NVRTC 完整 API 查閱：錯誤碼、版本／架構查詢、編譯函式（PTX/CUBIN/LTOIR/OptiX IR）、全部編譯選項與 Host Helper
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - api-reference
  - compile-options
  - nvidia
---

# 第 3 章 User Interface

> 官方章節：3. User Interface（3.1 Error Handling、3.2 General Information Query、3.3 Compilation、3.4 Supported Compile Options、3.5 Host Helper）
> 索引：[[NVRTC/_index|NVRTC 索引]]
> 基本用法見 [[CUDA-NVRTC-Ch05-BasicUsage]]；選項語意與 nvcc 對照見 [[CUDA-NVCC-Ch04-CommandOptions]]。

## 3.1 Error Handling

### 3.1.1 Enumerations — `nvrtcResult`
所有 NVRTC 函式回傳 `nvrtcResult`：

| 值 | 一般意義（依名稱）|
|----|-------------------|
| `NVRTC_SUCCESS` | 成功 |
| `NVRTC_ERROR_OUT_OF_MEMORY` | 記憶體不足 |
| `NVRTC_ERROR_PROGRAM_CREATION_FAILURE` | 建立 program 失敗 |
| `NVRTC_ERROR_INVALID_INPUT` | 輸入（參數）無效 |
| `NVRTC_ERROR_INVALID_PROGRAM` | program handle 無效 |
| `NVRTC_ERROR_INVALID_OPTION` | 編譯選項無效 |
| `NVRTC_ERROR_COMPILATION` | 編譯失敗（看 program log）|
| `NVRTC_ERROR_BUILTIN_OPERATION_FAILURE` | builtins 操作失敗 |
| `NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION` | 編譯後才加 name expression |
| `NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION` | 編譯前就取 lowered name |
| `NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID` | name expression 無效 |
| `NVRTC_ERROR_INTERNAL_ERROR` | 內部錯誤 |
| `NVRTC_ERROR_TIME_FILE_WRITE_FAILED` | `--time` 檔案寫入失敗 |

> 官方文件對各值只列名稱、無說明文字；「一般意義」欄是依名稱做的註解，非官方原文。

### 3.1.2 Functions
- `const char *nvrtcGetErrorString(nvrtcResult result)`：回傳錯誤碼對應字串（如 `"NVRTC_SUCCESS"`）；無法辨識的值回傳 `"NVRTC_ERROR unknown"`。

```cpp
#define NVRTC_SAFE_CALL(x) do { nvrtcResult r = (x);               \
    if (r != NVRTC_SUCCESS) {                                        \
        fprintf(stderr, "%s failed: %s\n", #x, nvrtcGetErrorString(r)); \
        exit(1); } } while (0)
```

## 3.2 General Information Query

| 函式 | 說明 |
|------|------|
| `nvrtcGetNumSupportedArchs(int *numArchs)` | 取得 NVRTC 支援的架構數量 |
| `nvrtcGetSupportedArchs(int *supportedArchs)` | 取得支援架構陣列（**遞增排序**；大小先由上一個函式決定）|
| `nvrtcVersion(int *major, int *minor)` | 取得 NVRTC 版本號 |

三者可能回傳 `NVRTC_SUCCESS`／`NVRTC_ERROR_INVALID_INPUT`。

## 3.3 Compilation

### 3.3.2 Typedef
- `nvrtcProgram`（`struct _nvrtcProgram *`）：**編譯單位**，不透明 handle。先 `nvrtcCreateProgram`，再 `nvrtcCompileProgram`。

### 3.3.1 Functions

**建立／銷毀／編譯**

| 函式 | 重點 |
|------|------|
| `nvrtcCreateProgram(&prog, src, name, numHeaders, headers, includeNames)` | `name` 為 NULL 或 `""` 時用 `"default_program"`；`numHeaders` ≥ 0，為 0 時 `headers`／`includeNames` 可為 NULL；header 必須以 `includeNames` 指定的**確切名稱** include |
| `nvrtcCompileProgram(prog, numOptions, options)` | 選項為 C 字串陣列；`numOptions == 0` 時 `options` 可為 NULL |
| `nvrtcDestroyProgram(&prog)` | 銷毀 program |

**取得輸出（皆為「Size → 配置緩衝 → Get」兩段式）**

| 函式組 | 重點 |
|--------|------|
| `nvrtcGetPTXSize`／`nvrtcGetPTX` | PTX；Size **含結尾 NULL** |
| `nvrtcGetCUBINSize`／`nvrtcGetCUBIN` | 當 `-arch` 是**虛擬架構**時沒有 cubin，Size 為 0 |
| `nvrtcGetLTOIRSize`／`nvrtcGetLTOIR` | 沒有 `-dlto` 時沒有 LTO IR，Size 為 0 |
| `nvrtcGetOptiXIRSize`／`nvrtcGetOptiXIR` | 選項與 OptiX IR 產生不相容時沒有，Size 為 0 |
| `nvrtcGetProgramLogSize`／`nvrtcGetProgramLog` | 編譯 log（含結尾 NULL）；**編譯成功時也可能有警告與資訊訊息** |
| `nvrtcGetNVVMSize`／`nvrtcGetNVVM` | **已棄用**，請改用 `nvrtcGetLTOIR`（`nvrtcGetLTOIRSize`）|

**Lowered name（詳見 [[CUDA-NVRTC-Ch06-AccessingLoweredNames]]）**

| 函式 | 重點 |
|------|------|
| `nvrtcAddNameExpression(prog, name_expression)` | 註記「指向 `__global__` 函式或 `__device__`／`__constant__` 變數位址的常數運算式」；之後 `nvrtcGetLoweredName` 必須用**完全相同**的字串。編譯後呼叫會回 `NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION` |
| `nvrtcGetLoweredName(prog, name_expression, &lowered_name)` | 取得 mangled 名稱；記憶體在 `nvrtcDestroyProgram` 時釋放；未先 add 回 `NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID`；編譯前呼叫回 `NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION` |

**典型流程**

```
nvrtcCreateProgram → [nvrtcAddNameExpression]* → nvrtcCompileProgram
   → nvrtcGetProgramLog* → nvrtcGetPTX*/CUBIN*/LTOIR* → [nvrtcGetLoweredName]*
   → nvrtcDestroyProgram
```

## 3.4 Supported Compile Options

### 語法規則
- 長名稱用 `--`、短名稱用 `-`，可互換。
- 有參數的選項以 `=` 分隔（`"--gpu-architecture=compute_60"`），或拆成兩個字串（`"--gpu-architecture"`, `"compute_60"`）。
- 單字元短選項（`-D`、`-U`、`-I`）不需 `=`：`"-D=<def>"`、`"-D<def>"`、`"-D <def>"` 都可。

### 編譯目標
| 選項 | 說明 |
|------|------|
| `--gpu-architecture=<arch>` (`-arch`) | 目標 GPU 架構類別。合法值：`compute_50/52/53/60/61/62/70/72/75/80/87/89/90/90a` 與 `sm_50/52/53/60/61/62/70/72/75/80/87/89/90/90a`；**預設 `compute_52`**（用 `sm_XX` 才會產生 cubin）|

### Separate／whole-program compilation
| 選項 | 說明 |
|------|------|
| `--device-c` (`-dc`) | 產生可與其他 relocatable device code 連結的碼，等同 `-rdc=true` |
| `--device-w` (`-dw`) | 產生非 relocatable 碼，等同 `-rdc=false` |
| `--relocatable-device-code={true\|false}` (`-rdc`) | 預設 false |
| `--extensible-whole-program` (`-ewp`) | extensible whole program 編譯；預設 false |

### 除錯
| 選項 | 說明 |
|------|------|
| `--device-debug` (`-G`) | 產生除錯資訊；未指定 `--dopt` 時關閉所有最佳化 |
| `--generate-line-info` (`-lineinfo`) | 產生行號資訊 |

### 程式碼產生
| 選項 | 說明 |
|------|------|
| `--dopt on` (`-dopt`) | 啟用 device 碼最佳化；與 `-G` 並用時產生有限除錯資訊（僅行號）；未指定 `-G` 時隱含 `on` |
| `--ptxas-options <options>` (`-Xptxas`) | 直接傳給 ptxas |
| `--maxrregcount=<N>` | 每個 GPU 函式最大暫存器數；取捨同 [[CUDA-NVCC-Ch04-CommandOptions]] §4.2.7.6；未指定則不設上限；低於 ABI 最小值會被調高 |
| `--ftz={true\|false}` | 單精度 denormal 清零；預設 false |
| `--prec-sqrt={true\|false}` | 單精度 sqrt IEEE 就近捨入；預設 true |
| `--prec-div={true\|false}` | 單精度除法／倒數；預設 true |
| `--fmad={true\|false}` | 乘加合併；預設 true |
| `--use_fast_math` | 隱含 `--ftz=true --prec-div=false --prec-sqrt=false --fmad=true` |
| `--extra-device-vectorization` | NVVM 最佳化器中更積極的向量化 |
| `--modify-stack-limit={true\|false}` | Linux 下編譯時用 `setrlimit()` 把 stack 調到上限，結束後還原（**影響整個 process**）；預設 true |
| `--dlink-time-opt` (`-dlto`) | 產生供日後 LTO 的中介碼，隱含 `-rdc=true`；此時**不產生 PTX／cubin**，要用 `nvrtcGetLTOIR` |
| `--gen-opt-lto` | 產生 LTO IR 之前先跑最佳化 pass |
| `--optix-ir` (`-optix-ir`) | 產生 OptiX IR（僅供 OptiX API）；**不支援 `-dlto`**；不產生 PTX／cubin，要用 OptiX IR 的取得函式（官方文字寫 `nvrtcGetOptiX`，實際函式為 `nvrtcGetOptiXIR`）|
| `--jump-table-density=[0-101]` (`-jtd`) | switch 產生 jump table 的最小 case 密度；預設 101（不產生）|
| `--device-stack-protector={true\|false}` | device 碼 stack canary；預設 false |

### 前處理
| 選項 | 說明 |
|------|------|
| `--define-macro=<def>` (`-D`) | `<name>`＝定義為 1；`<name>=<definition>` 如同 `#define`，遇換行截斷 |
| `--undefine-macro=<def>` (`-U`) | 取消巨集定義 |
| `--include-path=<dir>` (`-I`) | 加入 header 搜尋目錄；搜尋順序在 `nvrtcCreateProgram` 給的 headers **之後** |
| `--pre-include=<header>` (`-include`) | 預先 include 標頭 |
| `--no-source-include` | 前處理器預設會把每個輸入來源所在目錄加進 include 路徑；此選項關閉該行為 |

### 語言方言
| 選項 | 說明 |
|------|------|
| `--std={c++03\|c++11\|c++14\|c++17\|c++20}` (`-std`) | 選 C++ 方言；**預設 c++17** |
| `--builtin-move-forward={true\|false}` | C++11 以上提供內建 `std::move`／`std::forward`；預設 true |
| `--builtin-initializer-list={true\|false}` | C++11 以上提供內建 `std::initializer_list`；預設 true |

### 其他
| 選項 | 說明 |
|------|------|
| `--disable-warnings` (`-w`) | 關閉所有警告 |
| `--restrict` (`-restrict`) | 宣告所有 kernel 指標參數為 restrict |
| `--device-as-default-execution-space` (`-default-device`) | 沒有 execution space 標註的實體視為 `__device__`（見 [[CUDA-NVRTC-Ch04-Language]] §4.1）|
| `--device-int128` (`-device-int128`) | 允許 device 碼使用 `__int128`，並定義 `__CUDACC_RTC_INT128__` |
| `--optimization-info=<kind>` (`-opt-info`) | 最佳化報告；支援 `inline`（函式被內聯時發出備註）|
| `--display-error-number` / `--no-display-error-number` | 顯示／不顯示警告的診斷編號（預設顯示）|
| `--diag-error=<n>,…` / `--diag-suppress=<n>,…` / `--diag-warn=<n>,…` | 把指定診斷升為錯誤／抑制／降為警告 |
| `--brief-diagnostics={true\|false}` (`-brief-diag`) | 診斷訊息不顯示原始碼行列；預設 false |
| `--time=<file-name>` (`-time`) | 各編譯階段耗時以 CSV 附加到檔案（檔案不存在時先寫標題列）；檔名為 `-` 時寫入編譯 log |
| `--split-compile=<N>` (`-split-compile`) | 最佳化 pass 並行；`0` = 用滿系統執行緒；`1` = 忽略 |
| `--fdevice-syntax-only` | device 編譯在前端語法檢查後結束（**不產生有效 device 碼**）|
| `--minimal` (`-minimal`) | 省略部分語言功能以縮短小程式編譯時間：texture／surface 函式與型別（如 `cudaTextureObject_t`）、由 cudadevrt 提供的 `cuda*` runtime 函式（如 `cudaMalloc`）、device 端 kernel 啟動、`driver_types.h` 提供的 `cuda*` 型別與巨集（如 `cudaError_t`）|

```cpp
const char *opts[] = {
    "--gpu-architecture=sm_80",   // 直接產生 cubin（sm_ 開頭）
    "--std=c++17",
    "--fmad=true",
    "-DBLOCK=256",                // 把執行期才知道的常數編進 kernel
    "--include-path=/usr/local/cuda/include"
};
nvrtcCompileProgram(prog, 5, opts);
```

## 3.5 Host Helper

### 3.5.1 Functions — `nvrtcGetTypeName`
| 形式 | 說明 |
|------|------|
| `nvrtcGetTypeName(const std::type_info &tinfo, std::string *result)` | 把某型別的「原始碼層級名稱」存進 `std::string` |
| `template<typename T> nvrtcGetTypeName(std::string *result)` | 同上，直接用模板型別 `T` |

- **僅在定義 `NVRTC_GET_TYPE_NAME` 為非 0 時提供**；用 `abi::__cxa_demangle`（gcc/clang）或 `UnDecorateSymbolName`（cl.exe）取名，失敗回 `NVRTC_ERROR_INTERNAL_ERROR`。
- Windows：`nvrtcGetTypeName()` **非執行緒安全**（`UnDecorateSymbolName` 不是）；回傳字串可能含 `__ptr64`、`__cdecl` 等 Microsoft 專屬關鍵字。
- 用法見 [[CUDA-NVRTC-Ch07-TemplateHostCode]]。

上一章：[[CUDA-NVRTC-Ch02-GettingStarted]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch04-Language]]
