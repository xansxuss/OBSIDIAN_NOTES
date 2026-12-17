---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/matrixMulDynlinkJIT
source: cuda-samples-12.5/Samples/0_Introduction/matrixMulDynlinkJIT/matrixMulDynlinkJIT.cpp, cuda_drvapi_dynlink.c
author: NVIDIA
published:
created: 2026-12-11
description: 示範兩項進階技巧：執行期用dlopen/dlsym動態載入CUDA Driver函式庫(不在建置期連結libcuda)，以及用cuModuleLoadDataEx搭配CU_JIT選項JIT編譯內嵌的PTX
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DynamicLinking
  - JITCompilation
  - PTX
---

# 0_Introduction/matrixMulDynlinkJIT 原始碼解析

> 檔案：`matrixMulDynlinkJIT.cpp`（主程式）＋ `cuda_drvapi_dynlink.c`（動態連結輔助層）。範例名稱點出兩個主題：**Dynlink**（動態連結 CUDA Driver 函式庫本身）與 **JIT**（Just-In-Time 編譯內嵌的 PTX 中介碼）——兩者都是「把原本在建置期就該固定下來的東西，延後到執行期才決定」的進階手法，但針對的對象不同：前者是「要不要連結、連結哪個版本的 CUDA 函式庫」，後者是「把 PTX 編譯成實際機器碼」。

## 一、動態連結 CUDA Driver 函式庫本身

```c
// Windows版本：
*pInstance = LoadLibrary(__CudaLibName);
alias = (t##name *)GetProcAddress(CudaDrvLib, #name);   // 查找函式符號，賦值給函式指標

// Linux/macOS版本：
*pInstance = dlopen(__CudaLibName, RTLD_NOW);
alias = (t##name *)dlsym(CudaDrvLib, #name);             // 同樣是查找符號、賦值給函式指標
```
一般 CUDA 程式在**建置期**就把 `libcuda.so`／`nvcuda.dll`（CUDA Driver 函式庫本體）連結進執行檔——執行檔的相依性清單中會明確記錄需要這個函式庫，若使用者的機器上沒有安裝對應的 NVIDIA 驅動程式，執行檔甚至**無法啟動**（連結器在載入期就會失敗）。本範例改用作業系統原生的動態載入機制（Windows 的 `LoadLibrary`/`GetProcAddress`，Linux/macOS 的 `dlopen`/`dlsym`）在**程式執行期**才去嘗試載入這個函式庫、查找所需的每一個函式符號——這代表程式可以先正常啟動，執行期才判斷「這台機器有沒有裝 NVIDIA 驅動程式／CUDA」，沒有的話可以優雅地降級或給出清楚的錯誤訊息，而不是讓整個程式連啟動都做不到。這種手法常見於需要同時支援「有 GPU」與「沒有 GPU」兩種執行環境、但只想發布一份執行檔的軟體（如選擇性啟用 GPU 加速的應用程式）。

## 二、JIT 編譯內嵌的 PTX——cuModuleLoadDataEx 與 CU_JIT 選項

```cpp
const unsigned int jitNumOptions = 3;
CUjit_option *jitOptions = new CUjit_option[jitNumOptions];
void **jitOptVals = new void *[jitNumOptions];

jitOptions[0] = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;   // 編譯日誌緩衝區大小
jitOptVals[0] = (void *)(size_t)1024;

jitOptions[1] = CU_JIT_INFO_LOG_BUFFER;              // 編譯日誌緩衝區指標(編譯完成後填入訊息)
jitOptVals[1] = jitLogBuffer;

jitOptions[2] = CU_JIT_MAX_REGISTERS;                // 限制這個kernel每個執行緒最多用幾個暫存器
jitOptVals[2] = (void *)(size_t)32;

status = cuModuleLoadDataEx(&cuModule, matrixMul_kernel_64_ptxdump,
                            jitNumOptions, jitOptions, (void **)jitOptVals);
printf("> PTX JIT log:\n%s\n", jitLogBuffer);          // 印出編譯日誌
```
`matrixMul_kernel_64_ptxdump` 是一份**預先產生好、以 C 陣列字面值內嵌在原始碼中的 PTX 文字**（PTX 是架構無關的中介表示，見 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] 介紹的 NVRTC 編譯輸出之一）——`cuModuleLoadDataEx()` 是 [[CUDA125-SMP-0Intro-02-vectorAddDrv]] 介紹過的 `cuModuleLoadData()` 的進階版本，多了可以傳入 **JIT 編譯選項** 的能力：`CU_JIT_MAX_REGISTERS` 讓程式明確限制編譯出的機器碼每個執行緒最多使用幾個暫存器（暫存器用量直接影響每個 SM 能同時容納多少執行緒/區塊，見 [[CUDA125-SMP-0Intro-17-simpleOccupancy]] 的佔用率概念——限制暫存器數量有時能換取更高的佔用率，但也可能因暫存器不足而迫使部分變數溢位到較慢的 local memory，是一種效能權衡）；`CU_JIT_INFO_LOG_BUFFER`／`_SIZE_BYTES` 則讓程式取得 JIT 編譯過程產生的詳細日誌（例如暫存器配置結果、警告訊息），方便除錯與效能調校。

## 三、PTX JIT 編譯與 NVRTC 編譯的關係

本範例的 PTX 是**預先產生、靜態內嵌**在原始碼中的（透過另外的工具事先把 `.cu` 編譯成 PTX、再轉成 C 陣列格式寫入標頭檔），`cuModuleLoadDataEx()` 在執行期把這份**已經是 PTX 格式**的中介碼，JIT 編譯成當前裝置實際能執行的機器碼——與 [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]] 的差異在於：NVRTC 處理的是「從 CUDA C++ 原始碼字串」開始編譯，而本範例處理的是「已經是 PTX 格式的中介碼」；但兩者最終都殊途同歸地走向 `cuModuleLoadData`/`cuModuleLoadDataEx` 這個 Driver API 載入與 JIT 編譯機制。PTX 中介碼的好處是**架構無關**——同一份 PTX 可以在執行期被 JIT 編譯成任何世代 GPU 的對應機器碼，讓單一份發布的程式/資料具備跨世代硬體的向前相容性。

## 相關筆記

- [[CUDA125-SMP-0Intro-02-vectorAddDrv]]（cuModuleLoadData 基礎版本，不帶 JIT 選項）
- [[CUDA125-SMP-0Intro-32-simpleAssert_nvrtc]]（NVRTC 從原始碼字串編譯出 PTX/CUBIN 的另一種執行期編譯路徑）
- [[CUDA125-SMP-0Intro-17-simpleOccupancy]]（暫存器用量與佔用率的權衡關係）
