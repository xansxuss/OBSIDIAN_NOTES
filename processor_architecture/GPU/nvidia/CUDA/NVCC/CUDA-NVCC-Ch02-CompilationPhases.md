---
title: CUDA NVCC Ch02 - Compilation Phases
source: https://docs.nvidia.com/cuda/archive/12.6.0/cuda-compiler-driver-nvcc/index.html#compilation-phases
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: nvcc 預先定義巨集、可辨識的輸入副檔名，以及各編譯階段選項與預設輸出檔名對照
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvcc
  - compilation-phases
  - macros
  - nvidia
---

# 第 2 章 Compilation Phases

> 官方章節：2. Compilation Phases（2.1 Identification Macro、2.2 Phases、2.3 Input File Suffixes、2.4 Supported Phases）
> 索引：[[NVCC/_index|NVCC 索引]]

## 2.1 NVCC Identification Macro

nvcc 預先定義的巨集：

| 巨集 | 何時定義 |
|------|----------|
| `__NVCC__` | 編譯 C/C++/CUDA 原始檔 |
| `__CUDACC__` | 編譯 CUDA 原始檔 |
| `__CUDACC_RDC__` | 以 relocatable device code 模式編譯（`-rdc=true`）|
| `__CUDACC_EWP__` | 以 extensible whole program 模式編譯（`-ewp`）|
| `__CUDACC_DEBUG__` | device-debug 模式（`-G`）|
| `__CUDACC_RELAXED_CONSTEXPR__` | 指定 `--expt-relaxed-constexpr` |
| `__CUDACC_EXTENDED_LAMBDA__` | 指定 `--expt-extended-lambda` 或 `--extended-lambda` |
| `__CUDACC_VER_MAJOR__` / `_MINOR__` / `_BUILD__` | nvcc 的主／次／build 版本號 |
| `__NVCC_DIAG_PRAGMA_SUPPORT__` | 前端編譯器支援 `nv_diag_suppress`、`nv_diag_error`、`nv_diag_warning`、`nv_diag_default`、`nv_diag_once`、`nv_diagnostic` pragma |

用途範例（用巨集區分 device／host 路徑與 nvcc 版本）：

```cpp
// 只有 nvcc 編譯 .cu 時才會看到 CUDA 擴充語法
#ifdef __CUDACC__
  #define HD __host__ __device__   // 讓同一個函式能同時給 host 與 device 使用
#else
  #define HD                        // 一般 C++ 編譯器：不加任何標註
#endif

// 依 nvcc 版本做分支：版本號為整數，可直接比較
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
  // CUDA 12 以上才有的寫法
#endif
```

> 與架構相關的 `__CUDA_ARCH__`、`__CUDA_ARCH_LIST__` 見 [[CUDA-NVCC-Ch05-GPUCompilation]] §5.7.4。

## 2.2 NVCC Phases

- **編譯階段（phase）**是可由命令列選項選擇的邏輯轉換步驟；一個階段內部可能被 nvcc 拆成更小的實作步驟，而這些內部步驟**會隨 CUDA 版本改變**。
- 因此只有「階段」跨版本穩定；`--dryrun`／`--verbose` 印出的子命令**僅供除錯，不要複製到建置腳本**。
- 階段選擇規則：**輸入副檔名決定階段輸入，命令列選項決定階段輸出**。

## 2.3 Supported Input File Suffixes

| 副檔名 | 說明 |
|--------|------|
| `.cu` | CUDA 原始檔（host 程式碼 + device 函式）|
| `.c` | C 原始檔 |
| `.cc`、`.cxx`、`.cpp` | C++ 原始檔 |
| `.ptx` | PTX 中介組合語言 |
| `.cubin` | 單一 GPU 架構的 device 二進位（CUBIN）|
| `.fatbin` | 可含多個 PTX／CUBIN 的 fat binary |
| `.o`、`.obj` | 目的檔 |
| `.a`、`.lib` | 函式庫 |
| `.res` | 資源檔 |
| `.so` | 共享物件 |

注意：nvcc **不區分** 目的檔／函式庫／資源檔，連結階段一律原封不動交給 linker。

## 2.4 Supported Phases

| 階段 | 長選項 | 短選項 | 預設輸出 |
|------|--------|--------|----------|
| CUDA 編譯成 C/C++ 原始檔 | `--cuda` | `-cuda` | `x.cu.cpp.ii`（可再由 host compiler 編譯）|
| C/C++ 前處理 | `--preprocess` | `-E` | stdout |
| C/C++ 編譯成目的檔 | `--compile` | `-c` | `.o`（Linux）／`.obj`（Windows）|
| 由 CUDA 原始檔產生 cubin | `--cubin` | `-cubin` | `.cubin` |
| 由 PTX 產生 cubin | `--cubin` | `-cubin` | `.cubin` |
| 由 CUDA 原始檔產生 PTX | `--ptx` | `-ptx` | `.ptx` |
| 由原始檔／PTX／cubin 產生 fatbinary | `--fatbin` | `-fatbin` | `.fatbin` |
| 連結 relocatable device code | `--device-link` | `-dlink` | `a_dlink.o`／`a_dlink.obj` |
| 連結後產生 cubin | `--device-link --cubin` | `-dlink-cubin` | `a_dlink.cubin` |
| 連結後產生 fatbinary | `--device-link --fatbin` | `-dlink-fatbin` | `a_dlink.fatbin` |
| 連結成可執行檔 | （無階段選項）| — | `a.out`／`a.exe` |
| 建立靜態函式庫 | `--lib` | `-lib` | `a.a`／`a.lib` |
| make 相依性產生 | `--generate-dependencies` | `-M` | stdout |
| 同上但略過系統路徑標頭 | `--generate-nonsystem-dependencies` | `-MM` | stdout |
| 編譯成 OptiX IR | `--optix-ir` | `-optix-ir` | `.optixir` |
| 執行可執行檔 | `--run` | `-run` | — |

備註：
- `--run` 是便利階段：不必自己設定 CUDA 動態函式庫路徑就能直接執行。
- **未指定階段選項時，nvcc 會編譯並連結所有輸入檔。**
- `--output-file`（`-o`）可覆寫預設輸出檔名。

快速範例：

```bash
nvcc -ptx   x.cu          # 只看 PTX → x.ptx
nvcc -cubin x.cu -arch=sm_80   # 產生 SASS 二進位 → x.cubin
nvcc -c     x.cu          # 只編到 host 目的檔 → x.o
nvcc -E     x.cu          # 前處理結果輸出到 stdout
```

上一章：[[CUDA-NVCC-Ch01-Introduction]]｜索引：[[NVCC/_index|NVCC 索引]]｜下一章：[[CUDA-NVCC-Ch03-CompilationTrajectory]]
