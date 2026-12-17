---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/threadMigration（2_Concepts_and_Techniques 分類最後一篇）
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/threadMigration/threadMigration.cpp
author: NVIDIA
published:
created: 2026-12-11
description: CUDA Context與OS執行緒解耦，context可脫離建立它的執行緒獨立存在，用cuCtxPushCurrent/PopCurrent在不同pthread之間遷移同一個context
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ContextManagement
  - DriverAPI
  - pthread
---

# 2_Concepts_and_Techniques/threadMigration 原始碼解析（2_Concepts_and_Techniques 分類最後一篇）

> 檔案：`threadMigration.cpp`。本範例示範一個容易被誤解的 CUDA 概念：**CUDA Context 與建立它的 OS 執行緒（thread）是兩個獨立的東西**，一個 context 可以先在某個執行緒建立，之後「遷移」到另一個完全不同的執行緒繼續使用——這在設計多執行緒 CUDA 應用程式（例如一個執行緒池處理多個 GPU 任務）時是重要的架構彈性。

## 一、建立一個「浮動」的 context——cuCtxCreate 後立刻 Pop 出來

```cpp
static CUresult InitCUDAContext(CUDAContext *pContext, CUdevice hcuDevice, int deviceID, char **argv) {
  CUcontext hcuContext = 0;
  cuCtxCreate(&hcuContext, 0, hcuDevice);     // 建立context（此時自動成為目前呼叫執行緒的current context）
  // ...載入CUBIN module、取得kernel函式...
  cuCtxPopCurrent(NULL);                       // 主動把這個context從目前執行緒「彈出」，使其變成不依附任何執行緒的「浮動」context
}
```
`cuCtxCreate()` 建立 context 後，該 context 預設會自動「附著」在呼叫它的那個執行緒上（成為該執行緒的 current context）。範例刻意在初始化完成後呼叫 `cuCtxPopCurrent(NULL)`，把這個 context 從目前執行緒分離出來——此時這個 context 仍然存在（持有先前配置的裝置記憶體、已載入的 module 等資源），但不再附著在任何特定的 OS 執行緒上，成為一個可以被**任何**執行緒之後認領使用的「浮動」資源。

## 二、工作執行緒認領 context——cuCtxPushCurrent

```cpp
void *ThreadProc(CUDAContext *pParams) {
  printf("<CUDA Device=%d, Context=%p, Thread=%d> - ThreadProc() Launched...\n", ...);
  CUresult status = cuCtxPushCurrent(pParams->hcuContext);   // 把這個（可能在其他執行緒建立的）context附著到「目前這個」執行緒
  cuMemAlloc(&pParams->dptr, NUM_INTS * sizeof(int));          // 之後在本執行緒內的任何CUDA呼叫，都作用在這個context上
  // ...啟動kernel...
  cuCtxPopCurrent(NULL);    // 工作完成後，再次把context彈出，交還給下一個可能的使用者
}

pthread_create(&rghThreads[ThreadIndex], NULL, (void *(*)(void *))ThreadProc, (void *)pParams);
```
每個工作執行緒（用 pthread 建立）透過 `cuCtxPushCurrent()` 把先前已經建立好、目前處於浮動狀態的 context「附著」到自己身上——從這一刻起，該執行緒內接下來呼叫的任何 Driver API 函式（`cuMemAlloc`、`cuLaunchKernel` 等）都會作用在這個 context 之上。工作完成後再呼叫 `cuCtxPopCurrent()` 把 context 放開，讓它可以（理論上）被其他執行緒接手，或在本範例中只是單純地正式結束這次的使用週期。

## 三、Context 與執行緒解耦的實務意義

這個「建立與使用分離」的機制說明了幾個重要觀念：
- 一個 CUDA Context 本質上是獨立的資源容器（持有裝置記憶體配置、已載入的 module、kernel 函式等狀態），它的生命週期不綁定任何特定的 OS 執行緒。
- 「目前執行緒的 current context」是一個透過 `cuCtxPushCurrent`/`cuCtxPopCurrent` 動態管理的**關聯關係**，而非 context 的固有屬性——這也是為何 Driver API 用「堆疊（push/pop）」的比喻：一個執行緒理論上可以依序附著多個 context（但同一時間只有一個是 current）。
- 在設計多執行緒 GPU 應用程式時（例如一個執行緒池依序處理來自不同請求的 GPU 運算任務），可以讓 context 的建立與實際使用它的執行緒分開管理，甚至讓多個不同執行緒在不同時間點輪流使用同一個 context——這與 [[CUDA125-SMP-0Intro-08-simpleMultiGPU]] 用多個執行緒各自綁定「不同」裝置的模式是互補的另一種彈性：本篇展示的是「同一個 context 可以被不同執行緒輪流使用」，而非「每個執行緒固定對應一個裝置/context」。

## 2_Concepts_and_Techniques 分類總結

本分類 34 個範例已全數整理完畢，涵蓋：EGL/OpenGL互通與跨API同步（EGLStream/EGLSync）、裝置端函式指標策略模式（FunctionPointers）、CURAND蒙地卡羅模擬與金融定價（MonteCarlo系列）、影像濾波/去噪的多種最佳化策略（convolution/boxFilter/imageDenoising）、API攔截技術（cuHook）、頻域轉換與線性代數（dct8x8/eigenvalues）、直方圖私有化（histogram）、區間算術與保證收斂演算法（interval）、內嵌PTX組語（inlinePTX）、空間資料結構加速碰撞檢測（particles）、平行歸約的七階段漸進最佳化與單kernel跨區塊同步的新舊兩種手法（reduction/threadFenceReduction）、排序/掃描的三種設計哲學（radixSortThrust/scan/sortingNetworks）、warp shuffle的進階應用（shfl_scan/scalarProd）、平行化Boruvka最小生成樹（segmentationTreeThrust）、Stream-Ordered記憶體配置與其IPC/P2P延伸（streamOrderedAllocation系列）、以及CUDA Context與執行緒解耦的機制（threadMigration）。這些主題在 0_Introduction 建立的基礎上，進一步深入到實務演算法設計、效能調校與進階記憶體/同步機制。

## 相關筆記

- [[CUDA125-SMP-0Intro-08-simpleMultiGPU]]（多執行緒各自綁定裝置的互補模式）
- [[CUDA125-SMP-0Intro-02-vectorAddDrv]]（Driver API基礎：cuCtxCreate等context管理函式的基本用法）
