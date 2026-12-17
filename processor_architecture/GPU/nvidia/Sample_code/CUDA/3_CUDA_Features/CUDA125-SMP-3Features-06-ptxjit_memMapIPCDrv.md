---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/ptxjit + memMapIPCDrv
source: cuda-samples-12.5/Samples/3_CUDA_Features/ptxjit/, memMapIPCDrv/
author: NVIDIA
published:
created: 2026-12-11
description: cuLinkCreate/cuLinkAddData+cuLinkComplete在執行期JIT連結編譯PTX原始碼為可執行模組，以及cuMemExportToShareableHandle做Driver API層級跨行程記憶體池分享(每GPU一個行程)
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - PTX
  - JITCompilation
  - DriverAPI
  - IPC
  - MultiProcess
---

# 3_CUDA_Features/ptxjit + memMapIPCDrv 原始碼解析

## 一、ptxjit——執行期把PTX原始碼JIT連結編譯成可執行模組

```cpp
CUjit_option options[6];
void *optionVals[6];
options[0] = CU_JIT_WALL_TIME;        optionVals[0] = (void *)&walltime;        // 回報編譯耗時
options[1] = CU_JIT_INFO_LOG_BUFFER;  optionVals[1] = (void *)info_log;         // 接收編譯資訊訊息
options[2] = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;  optionVals[2] = (void *)(long)logSize;
options[3] = CU_JIT_ERROR_LOG_BUFFER; optionVals[3] = (void *)error_log;        // 接收編譯錯誤訊息
options[4] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES; optionVals[4] = (void *)(long)logSize;
options[5] = CU_JIT_LOG_VERBOSE;      optionVals[5] = (void *)1;

CUlinkState lState;
cuLinkCreate(6, options, optionVals, &lState);               // 建立一個「連結工作階段」
cuLinkAddData(lState, CU_JIT_INPUT_PTX, (void *)ptx_source.c_str(), ...);  // 把PTX原始碼（文字字串）加入連結
cuLinkComplete(lState, &cuOut, &outSize);                      // 完成連結，產出可直接載入執行的cubin二進位
```
PTX 是 CUDA 的中介組合語言（類似虛擬機器的位元組碼），而非直接可執行的機器碼——`nvcc` 編譯 CUDA 原始碼時通常會產生 PTX，再由驅動程式在載入時「即時編譯（JIT，Just-In-Time）」成目標 GPU 架構實際能執行的機器碼。`cuLinkCreate()`／`cuLinkAddData()`／`cuLinkComplete()` 這組 **cuLink 系列 API** 讓程式能在執行期動態地把一段 PTX 原始碼（甚至可以是程式自己產生、或從外部讀入的字串，而非編譯期就固定寫死在執行檔內的內容）連結編譯成可執行模組並載入使用——這跟 [[CUDA125-SMP-0Intro-12-NVRTC]]（NVRTC 執行期編譯 CUDA C++ 原始碼成 PTX）是互補的兩個階段：NVRTC 負責「C++ 原始碼 → PTX」，而 cuLink 系列負責「PTX → 可執行機器碼」，兩者串起來就是一套完整的執行期動態產生並執行 GPU 程式碼的機制，能用於需要依使用者輸入動態組裝/特化計算核心邏輯的應用場景（如著色器編譯器、動態運算圖執行引擎）。`CU_JIT_WALL_TIME`／`CU_JIT_INFO_LOG_BUFFER`／`CU_JIT_ERROR_LOG_BUFFER` 等選項讓呼叫端能取得編譯耗時與詳細的編譯訊息/錯誤診斷，這在除錯動態產生的 PTX 原始碼時很重要。

## 二、memMapIPCDrv——用Driver API虛擬記憶體機制做跨行程、跨GPU記憶體共享

```cpp
CUmemGenericAllocationHandle allocationHandles[N];
cuMemCreate(&allocationHandles[i], allocSize, &prop, 0);    // 每個GPU各自配置一塊記憶體
cuMemExportToShareableHandle((void *)&shareableHandles[i], allocationHandles[i], ...);  // 匯出成可跨行程傳遞的控制代碼

// ...透過作業系統IPC機制把shareableHandles傳給子行程...

cuMemImportFromShareableHandle(&importedHandle, shareableHandles[i], ...);   // 子行程匯入控制代碼
cuMemMap(d_ptr + (i * mapSize), mapSize, 0, allocationHandles[i], 0);        // 把匯入的實體記憶體映射到自己的虛擬位址空間
cuMemSetAccess(d_ptr, shareableHandles.size() * mapSize, &accessDescArray, ...);  // 設定存取權限
```
本範例把 [[CUDA125-SMP-0Intro-39-vectorAddMMAP]] 介紹的 Driver API 虛擬記憶體管理（`cuMemCreate`/`cuMemMap`/`cuMemSetAccess`）延伸到**多行程架構**：採用「每個 GPU 對應一個獨立作業系統行程（one process per GPU）」的設計——父行程（`parentProcess`）負責產生並管理多個子行程（`spawnProcess`，各自對應不同的 GPU 裝置），每個子行程獨立配置自己那塊 GPU 上的記憶體，再用 `cuMemExportToShareableHandle()`／`cuMemImportFromShareableHandle()` 把這塊實體記憶體的控制代碼，透過作業系統層級的 IPC 機制（如檔案描述符傳遞）分享給其他行程匯入使用。這與 [[CUDA125-SMP-2Concepts-18-streamOrderedAllocation]] 中 `streamOrderedAllocationIPC` 用 `cudaMemPool` 家族高階 API 做的 IPC 記憶體池分享是同一個底層需求（跨行程共享 GPU 記憶體）的**兩種不同抽象層級實作**：`cudaMemPool` 系列是 Runtime API 提供的、較易用的高階封裝，而本篇 `memMapIPCDrv` 直接使用 Driver API 的底層虛擬記憶體管理原語，提供更細緻的控制（例如本篇是針對單一記憶體區塊匯出/匯入，而非整個記憶體池），也示範了 Driver API 這一層 IPC 機制的運作細節。

## 相關筆記

- [[CUDA125-SMP-0Intro-12-NVRTC]]（NVRTC執行期編譯C++原始碼成PTX，與本篇cuLink系列API銜接成完整的執行期動態編譯鏈：C++→PTX→機器碼）
- [[CUDA125-SMP-0Intro-39-vectorAddMMAP]]（Driver API虛擬記憶體管理的基礎API，本篇memMapIPCDrv是其跨行程延伸）
- [[CUDA125-SMP-2Concepts-18-streamOrderedAllocation]]（Runtime API層級的cudaMemPool IPC分享，與本篇Driver API層級的cuMemExportToShareableHandle對照，同一需求的兩種抽象層級）
