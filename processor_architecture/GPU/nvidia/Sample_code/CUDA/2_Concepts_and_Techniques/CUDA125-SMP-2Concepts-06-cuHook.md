---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/cuHook
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/cuHook/libcuhook.cpp, cuHook.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 用LD_PRELOAD+dlsym攔截技術攔截CUDA Driver API符號，在不修改應用程式原始碼的前提下，於API呼叫前後插入自訂邏輯
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - LD_PRELOAD
  - APIInterception
  - DriverAPI
---

# 2_Concepts_and_Techniques/cuHook 原始碼解析

> 檔案：`libcuhook.cpp`（攔截函式庫本體，編譯成 `libcuhook.so`）＋ `cuHook.cpp`（示範被攔截的一般 CUDA 應用程式）。這篇範例脫離了一般「寫 kernel、做運算」的範疇，示範的是 **Linux 動態連結層級的 API 攔截（interposition）技術**——不需要修改應用程式原始碼、不需要重新編譯，就能在既有的 CUDA 程式呼叫 Driver API（如 `cuMemAlloc`）前後，插入自己的監控/除錯/統計邏輯。這項技巧在除錯記憶體洩漏、側錄 API 呼叫順序、或在既有黑盒應用程式外層加裝監控層時非常實用。

## 一、LD_PRELOAD——讓自己的函式庫比 CUDA 驅動程式本身先被連結器找到

```bash
LD_PRELOAD=<full_path>/libcuhook.so.1 ./cuHook
```
Linux 的動態連結器在解析符號時，會優先搜尋 `LD_PRELOAD` 環境變數指定的函式庫——這表示只要 `libcuhook.so` 裡定義了與 `libcuda.so` 相同名稱的函式（如 `cuMemAlloc`），應用程式呼叫 `cuMemAlloc()` 時，實際執行的會是 `libcuhook.so` 裡攔截版本的實作，而非真正的 CUDA 驅動程式函式——這整套機制完全不需要應用程式原始碼或執行檔的任何改動。

## 二、CU_HOOK_GENERATE_INTERCEPT 巨集——攔截函式的通用骨架

```cpp
#define CU_HOOK_GENERATE_INTERCEPT(hooksymbol, funcname, params, ...)        \
  CUresult CUDAAPI funcname params {                                         \
    static void* real_func =                                                 \
        (void*)real_dlsym(RTLD_NEXT, CUDA_SYMBOL_STRING(funcname));          \
    if (cuhl.preHooks[hooksymbol]) { /* 呼叫前置回呼 */ }                      \
    result = ((CUresult CUDAAPI(*) params)real_func)(__VA_ARGS__);  /* 呼叫真正的CUDA函式 */  \
    if (cuhl.postHooks[hooksymbol] && result == CUDA_SUCCESS) { /* 呼叫後置回呼 */ }  \
    return (result);                                                         \
  }

CU_HOOK_GENERATE_INTERCEPT(CU_HOOK_MEM_ALLOC, cuMemAlloc, (CUdeviceptr * dptr, size_t bytesize), dptr, bytesize)
CU_HOOK_GENERATE_INTERCEPT(CU_HOOK_MEM_FREE, cuMemFree, (CUdeviceptr dptr), dptr)
```
這個巨集是整篇範例的核心：對每一個要攔截的 CUDA 函式（`cuMemAlloc`/`cuMemFree`/`cuCtxGetCurrent`/`cuCtxSetCurrent`/`cuCtxDestroy`），展開成一個**同名**的函式實作，內部依序做三件事：(1) 呼叫使用者透過 `cuHookRegisterCallback()` 註冊的「前置回呼（pre-hook）」；(2) 用 `real_dlsym(RTLD_NEXT, ...)` 找到並呼叫**真正**的 CUDA 驅動程式函式；(3) 呼叫「後置回呼（post-hook）」。`RTLD_NEXT` 是關鍵旗標——它告訴動態連結器「跳過目前這個函式庫本身，從下一個載入的函式庫開始找這個符號」，確保攔截函式呼叫的是**真正的驅動程式實作**而不是遞迴呼叫自己。

## 三、連 dlsym() 本身都要攔截——繞過攔截機制的漏洞

```cpp
void* dlsym(void* handle, const char* symbol) {
  if (strncmp(symbol, "cu", 2) != 0) { return (real_dlsym(handle, symbol)); }
  if (strcmp(symbol, CUDA_SYMBOL_STRING(cuMemAlloc)) == 0) { return (void*)(&cuMemAlloc); }
  // ...其餘比對
  return (real_dlsym(handle, symbol));
}
```
這是本範例最細膩的一步：如果應用程式（或 CUDA Runtime 函式庫本身）不是直接呼叫 `cuMemAlloc()`，而是先呼叫 `dlopen()`/`dlsym()` 動態取得函式指標再呼叫，那麼前面 `CU_HOOK_GENERATE_INTERCEPT` 展開的同名函式攔截就會被繞過（因為對方根本沒有透過一般的符號解析路徑）。解法是連 `dlsym()` 自己都攔截：當有人呼叫 `dlsym()` 查詢一個 `cu` 開頭的符號時，直接回傳攔截版本函式的位址，而非真正驅動程式函式的位址——這確保不論應用程式是用一般靜態連結呼叫，還是動態 `dlopen`/`dlsym` 呼叫，都無法繞過攔截層。而要攔截 `dlsym()` 自己，又會遇到「如何找到真正的 `dlsym()`」這個雞生蛋問題，範例用 glibc 內部的 `__libc_dlsym`/`__libc_dlopen_mode` 這組私有介面解決。

## 四、與本分類其他「執行期決定」主題的對照

cuHook 示範的這種「不修改原始碼、在連結層級插入自訂邏輯」的手法，與 [[CUDA125-SMP-0Intro-40-matrixMulDynlinkJIT]] 的「執行期 `dlopen`/`dlsym` 動態載入 CUDA 驅動函式庫」技巧形成有趣的對照——matrixMulDynlinkJIT 展示**應用程式自己**選擇何時、如何動態載入函式庫；cuHook 則展示**第三方工具**如何在完全不被應用程式察覺的情況下，攔截並監控它與 CUDA 驅動程式之間的每一次互動，是除錯與效能分析工具（如 Nsight Systems 的部分攔截機制）背後常見的實作原理。

## 相關筆記

- [[CUDA125-SMP-0Intro-40-matrixMulDynlinkJIT]]（應用程式自身動態載入CUDA驅動函式庫的技巧，與本篇互為對照）
