---
title: CUDA Samples 12.5 範例解析 - 7_libNVVM/simple + cuda-c-linking + ptxgen + cuda-shared-memory + syscalls + device-side-launch + uvmlite（7_libNVVM 分類全7篇，220篇CUDA Samples最後一個分類）
source: cuda-samples-12.5/Samples/7_libNVVM/simple/, cuda-c-linking/, ptxgen/, cuda-shared-memory/, syscalls/, device-side-launch/, uvmlite/
author: NVIDIA
published:
created: 2026-12-11
description: libNVVM——NVRTC底層使用的LLVM-based NVVM IR編譯器函式庫，面向編譯器開發者而非一般CUDA C++程式設計者，涵蓋IR轉PTX、與既有CUDA C函式庫連結、共享記憶體/系統呼叫/動態平行化/UVM-lite在IR層級的表示法
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/7_libNVVM
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - libNVVM
  - NVVMIR
  - LLVM
  - CompilerDevelopment
  - PTX
---

# 7_libNVVM 分類範例解析（simple + cuda-c-linking + ptxgen + cuda-shared-memory + syscalls + device-side-launch + uvmlite，全 7 篇——220 篇 CUDA Samples 的最後一個分類）

> 這個分類與前面六個分類的性質截然不同——前面的範例都是面向「使用 CUDA C/C++ 撰寫 GPU 程式的應用開發者」，而 **libNVVM** 分類是面向**編譯器開發者**：如果有人想替一門新的程式語言（不是 CUDA C++）開發能產生 GPU 機器碼的編譯器後端，libNVVM 就是這個後端可以依賴的底層函式庫。libNVVM 是一個基於 **LLVM** 的編譯器函式庫，接受符合 **NVVM IR**（NVVM 中介表示法，是 LLVM IR 的一個特定子集與擴充規範）格式的輸入，編譯產生 PTX——事實上，[[CUDA125-SMP-0Intro-12-NVRTC]] 介紹的 NVRTC（執行期編譯 CUDA C++）內部正是用 libNVVM 作為其編譯後端的一部分：NVRTC 負責把 CUDA C++ 原始碼轉成 NVVM IR，libNVVM 再把 NVVM IR 轉成 PTX。

## 一、simple——libNVVM API 最基本的使用流程

```c
nvvmProgram program;
nvvmCreateProgram(&program);                                    // 建立一個libNVVM編譯工作階段
nvvmAddModuleToProgram(program, ir, size, filename);              // 把一段NVVM IR(本範例讀入simple-gpu64.ll檔案)加入這個編譯工作階段
nvvmCompileProgram(program, 1, options);                          // 執行編譯：NVVM IR → PTX
nvvmGetCompiledResultSize(program, &ptxSize);
nvvmGetCompiledResult(program, ptx);                              // 取得編譯完成的PTX字串
// ...之後把這段PTX交給CUDA Driver API（cuModuleLoadDataEx等，可對照[[CUDA125-SMP-3Features-06-ptxjit_memMapIPCDrv]]）載入並執行...
```
這是整個 libNVVM 分類最核心、最基礎的範例：展示把一個已經寫好的 NVVM IR 檔案（`.ll` 副檔名，這是 LLVM IR 的文字格式）餵給 libNVVM 編譯成 PTX，再透過一般的 CUDA Driver API 載入執行的完整流程。這個「`.ll` 檔案 → libNVVM 編譯 → PTX → CUDA Driver API 執行」的流程，正是任何打算支援 CUDA 平台的新語言編譯器，理論上需要走過的底層管線——只是一般 CUDA C++ 開發者透過 `nvcc` 或 NVRTC 時，這整個流程是被封裝隱藏起來的。

## 二、cuda-c-linking——libNVVM產生的模組與既有CUDA C函式庫連結

```cpp
// cuda-c-linking.cpp：用LLVM C++ API產生一個NVVM IR模組，其中包含一個呼叫外部定義函式的指令
// math-funcs.cu：另外用一般nvcc編譯成一個獨立的CUDA C函式庫，提供那個外部函式的實際定義
// 兩者透過JIT Linker（cuLink系列API，可對照[[CUDA125-SMP-3Features-06-ptxjit_memMapIPCDrv]]）連結成一個完整可執行的CUBIN
```
本範例進一步示範一個更實際的使用情境：用新語言編譯出來的程式，往往需要呼叫一些**既有的、用傳統 CUDA C 寫成的函式庫**（例如數學函式庫）——而不是每種新語言都要重新實作一整套數學函式。本範例展示如何讓 libNVVM 產生的 NVVM IR 模組，透過宣告一個「外部定義（externally-defined）」的函式呼叫，在編譯成 PTX 之後，再用 **JIT Linker**（CUDA Driver API 的 `cuLink` 系列函式）把這個 PTX 與另一個獨立用 `nvcc` 編譯好的 CUDA C 函式庫連結在一起，組合成一個完整可執行的 CUBIN 映像檔——這讓新語言編譯器的開發者不需要重新造輪子，能直接重用既有的 CUDA C 生態系函式庫。

## 三、ptxgen——命令列IR編譯工具

`ptxgen` 是一個簡單的命令列工具：接受一個或多個 NVVM IR 檔案作為輸入，輸出編譯產生的 PTX 到標準輸出（警告與錯誤訊息則輸出到標準錯誤）。當輸入有多個檔案時，`ptxgen` 會先把它們連結成單一模組後才編譯——這提供了一個獨立於任何特定程式語言前端、純粹用來測試與除錯「手寫或由其他工具產生的 NVVM IR 是否正確、能否成功編譯」的實用工具，對開發 NVVM IR 產生邏輯的編譯器工程師來說是日常除錯的基本配備。`ptxgen` 也會自動連結 **libDevice**（NVVM IR 格式的標準數學函式庫），確保產生的 IR 程式中呼叫的標準數學函式都能被正確解析。

## 四、cuda-shared-memory——共享記憶體在NVVM IR層級的表示法

```llvm
; 對應CUDA C的: __shared__ int a; __shared__ int b[10];
@a = internal addrspace(3) global i32 undef, align 4
@b = internal addrspace(3) global [10 x i32] undef, align 4
store i32 1, i32 addrspace(3)* @a, align 4
```
本範例用一個簡短的 `.ll` 檔案，直接展示 CUDA C++ 的 `__shared__` 變數宣告（可對照 [[CUDA125-SMP-2Concepts-09-histogram]] 等大量使用共享記憶體的範例），在 NVVM IR 層級究竟是如何表示的——關鍵在於 LLVM 的 **`addrspace(3)`（位址空間 3）**標記，這是 NVVM IR 規範中用來標示「這個變數位於共享記憶體」的約定（不同的位址空間編號對應不同的 CUDA 記憶體層級：全域、共享、常數等）。這份文件對打算讓自己的語言編譯器支援 CUDA 共享記憶體功能的開發者來說，是必須理解的底層映射規則參考。

## 五、syscalls——NVVM IR中呼叫CUDA runtime內建函式的方式

本範例展示的 `.ll` 檔案（如 `malloc-free.ll`、`vprintf.ll`）示範如何在 NVVM IR 層級，正確地宣告並呼叫 CUDA 裝置端 runtime 提供的一些特殊「系統呼叫」等級函式——例如裝置端的 `malloc`／`free`（對照 [[CUDA125-SMP-3Features-05-cudaCompressibleMemory_newdelete]] 中介紹的裝置端動態記憶體配置）、以及 kernel 內呼叫 `printf` 背後實際仰賴的 `vprintf` 機制。這些函式在 CUDA C++ 中是直接可用的內建函式，但在 NVVM IR 層級，編譯器前端開發者需要知道該用什麼樣的函式宣告與呼叫慣例，才能正確銜接到 CUDA runtime 提供的底層實作。

## 六、device-side-launch + uvmlite——進階CUDA特性在IR層級的規範文件

這兩篇主要是**規範性文件**（而非著重於展示可執行程式碼），分別說明「如果一門新語言想要支援 [[CUDA125-SMP-3Features-03-cdpSimplePrint_cdpSimpleQuicksort]] 介紹的 CUDA Dynamic Parallelism（裝置端啟動子 kernel）」以及「如果想支援 Unified Virtual Memory Lite（UVM-lite，一種較早期、功能較受限的 Unified Memory 形式）」這兩項進階 CUDA 特性，編譯器在 NVVM IR 層級需要產生什麼樣的特定呼叫序列與資料結構——這類文件對 libNVVM 分類的目標讀者（語言/編譯器實作者）而言，是支援這些進階特性時不可或缺的底層規格參考。

## libNVVM 分類的獨特定位

這個分類與整個 220 篇 CUDA Samples 庫中其他所有範例的性質都不同——其他範例回答的是「如何用 CUDA C/C++ 寫出某種功能或達到某種效能」，而 libNVVM 分類回答的是「CUDA 平台的編譯工具鏈，在比 CUDA C++ 原始碼更底層一層的中介表示法上，實際長什麼樣子」。對絕大多數使用 CUDA 開發應用程式的工程師而言，這整個分類屬於「不需要知道，但好奇底層原理時很有價值」的範疇；但對任何考慮讓自己的程式語言支援 NVIDIA GPU 平台的編譯器開發者來說，這是不可或缺的第一手技術文件與參考實作。

## 相關筆記

- [[CUDA125-SMP-0Intro-12-NVRTC]]（NVRTC執行期編譯CUDA C++的基礎，其內部編譯管線正是建構在本分類介紹的libNVVM之上）
- [[CUDA125-SMP-3Features-06-ptxjit_memMapIPCDrv]]（cuLink系列JIT連結API基礎，cuda-c-linking範例展示其與libNVVM產生模組的實際整合應用）
- [[CUDA125-SMP-3Features-03-cdpSimplePrint_cdpSimpleQuicksort]]（CUDA Dynamic Parallelism的應用層介紹，device-side-launch文件是其IR層級的規範對照）

---

## 220 篇 CUDA Samples 全系列整理完成總結

本次任務（Task #56）歷經多個工作階段，依序完成了 NVIDIA 官方 `cuda-samples` 12.5 版本全部 **8 大分類、220 個範例**的 Obsidian 筆記整理：0_Introduction（53篇基礎概念）、1_Utilities（4篇裝置查詢與頻寬測試）、2_Concepts_and_Techniques（34篇進階技巧與演算法）、3_CUDA_Features（24篇新世代硬體特性）、4_CUDA_Libraries（41篇官方函式庫應用）、5_Domain_Specific（50篇領域應用）、6_Performance（5篇效能基準測試）、7_libNVVM（7篇編譯器底層工具）。全系列筆記總計建立了完整的 `[[wikilink]]` 交叉引用網絡，串連起貫穿各分類反覆出現的核心主題：共享記憶體最佳化、warp 層級原語、可分離性演算法設計、串流壓縮、函式庫優先於手寫實作、以及 CUDA 平台跨世代的技術演進脈絡。
