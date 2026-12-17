---
title: CUDA NVRTC Ch09 - Miscellaneous Notes
source: https://docs.nvidia.com/cuda/archive/12.6.0/nvrtc/index.html#miscellaneous-notes
author: NVIDIA Corporation
published: 2024-09-01
created: 2026-11-12
description: NVRTC 執行緒安全規則、Linux 下 stack 大小調整，以及靜態庫的相依
categorization: processor_architecture/GPU/nvidia/CUDA
tags:
  - CUDA
  - nvrtc
  - thread-safety
  - static-library
  - nvidia
---

# 第 9 章 Miscellaneous Notes

> 官方章節：9. Miscellaneous Notes（9.1 Thread Safety、9.2 Stack Size、9.3 NVRTC Static Library）
> 索引：[[NVRTC/_index|NVRTC 索引]]

## 9.1 Thread Safety
- 多執行緒可同時呼叫 NVRTC API，**只要沒有 race condition**。
- 此處 race condition 的定義：多個執行緒以**同一個 `nvrtcProgram`** 並行呼叫 NVRTC API，且其中至少一個執行緒呼叫的是 `nvrtcCompileProgram` 或 `nvrtcAddNameExpression`（這兩個函式會修改 `nvrtcProgram` 的狀態）。
- 自 **CUDA 12.3** 起，並行的 `nvrtcCompileProgram` 呼叫可能同時進入內嵌 **NVVM 最佳化／codegen 階段**。設定環境變數 `NVRTC_DISABLE_CONCURRENT_NVVM` 可關閉此行為（NVVM 階段改為序列化）。

```cpp
// 安全：每個執行緒各自擁有獨立的 nvrtcProgram
void worker(const char *src) {
    nvrtcProgram prog;                               // 不與其他執行緒共用
    nvrtcCreateProgram(&prog, src, "k.cu", 0, NULL, NULL);
    nvrtcCompileProgram(prog, 0, NULL);
    // ... 取得 PTX ...
    nvrtcDestroyProgram(&prog);
}
```

## 9.2 Stack Size
- Linux 上，NVRTC 在編譯期間用 `setrlimit()` 把 stack 調到**最大允許值**，降低處理複雜輸入時 stack 耗盡的機率；編譯完成後還原。
- `setrlimit()` 改變的是**整個 process** 的 stack 大小，可能影響同時執行的其他執行緒。
- 以編譯選項 `-modify-stack-limit=false` 可阻止 NVRTC 修改 stack 上限。

## 9.3 NVRTC Static Library
- NVRTC 靜態庫會參考 **NVRTC-builtins 靜態庫**與 **PTX compiler 靜態庫**中定義的函式。
- 連結時需要的函式庫組合（`nvrtc_static`、`nvrtc-builtins_static`、`nvptxcompiler_static`，LTO 範例再加 `nvJitLink_static`）見 [[CUDA-NVRTC-Ch10-ExampleSAXPY]] §10.2 與 [[CUDA-NVRTC-Ch14-ExampleDeviceLTO]] §14.3。

上一章：[[CUDA-NVRTC-Ch08-VersioningScheme]]｜索引：[[NVRTC/_index|NVRTC 索引]]｜下一章：[[CUDA-NVRTC-Ch10-ExampleSAXPY]]
