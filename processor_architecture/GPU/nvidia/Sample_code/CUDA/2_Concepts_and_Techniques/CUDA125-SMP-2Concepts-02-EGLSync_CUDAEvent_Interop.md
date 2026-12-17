---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/EGLSync_CUDAEvent_Interop
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/EGLSync_CUDAEvent_Interop/EGLSync_CUDAEvent_Interop.cu
author: NVIDIA
published:
created: 2026-12-11
description: 用EGLSync把OpenGL ES的非同步操作與CUDA事件雙向串接，cuEventCreateFromEGLSync/eglCreateSync64KHR互相等待取代CPU輪詢或同步阻塞
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - EGLSync
  - OpenGLES
  - GPUSynchronization
---

# 2_Concepts_and_Techniques/EGLSync_CUDAEvent_Interop 原始碼解析

> 檔案：`EGLSync_CUDAEvent_Interop.cu`。與 [[CUDA125-SMP-2Concepts-01-EGLStream_CUDA_Interop]] 用輪詢（busy-wait）等待新影格不同，本篇示範**用 EGLSync 物件把 GPU 上兩種不同 API（OpenGL ES 與 CUDA）的非同步操作互相串接**，雙方都不需要阻塞 CPU 或忙碌輪詢，就能確保操作順序正確。

## 一、問題背景——兩個在 GPU 上非同步執行的 API 如何互相等待

```cpp
glCopyImageSubData(tex[GL_READ], ..., tex[GL_WRITE], ...);  // OpenGL ES紋理複製，呼叫立刻返回(非同步)
// ...需要CUDA kernel確保在GLES複製完成「之後」才開始處理 writeSurface...
verify_and_update_kernel<<<...>>>(writeSurface, readSurface, ...);
```
`glCopyImageSubData()` 與 CUDA kernel 啟動一樣，都是非同步呼叫——命令送進各自的 GPU 命令佇列後立刻返回。若沒有適當同步，CUDA kernel 有可能在 OpenGL ES 的紋理複製實際完成「之前」就開始讀取同一塊紋理，產生競爭條件（race condition）。傳統解法是呼叫 `glFinish()`/`cudaDeviceSynchronize()` 讓 CPU 阻塞等待，但這會讓 GPU 產生閒置氣泡（bubble），犧牲效能。

## 二、EGLSync 橋接——GL 操作完成後，CUDA 在 GPU 上等待（不經CPU）

```cpp
EGLSyncKHR eglSyncForGL = eglCreateSyncKHR(dpy, EGL_SYNC_FENCE_KHR, NULL);   // 建立一個EGL同步屏障，標記GL命令佇列目前位置
CUevent cudaEGLSyncEvent;
cuEventCreateFromEGLSync(&cudaEGLSyncEvent, eglSyncForGL, CU_EVENT_DEFAULT);  // 把這個EGL同步物件包裝成CUDA事件
cuStreamWaitEvent(stream, cudaEGLSyncEvent, 0);   // CUDA stream在GPU端等待這個事件，不阻塞CPU
```
關鍵在於 `cuEventCreateFromEGLSync()`：它把一個 **EGL 同步屏障**（代表「OpenGL ES 命令佇列執行到這個時間點」）包裝成一個標準的 `CUevent`，CUDA 這端就能用一般的 `cuStreamWaitEvent()` 讓自己的 stream 在 GPU 硬體層級等待這個事件觸發——整個等待過程完全發生在 GPU 排程器內部，CPU 端的 `cuStreamWaitEvent()` 呼叫立刻返回，不需要阻塞。

## 三、反向橋接——CUDA 完成後，GL 在 GPU 上等待

```cpp
cuEventRecord(timingDisabledEvent, stream);   // CUDA kernel完成後，記錄一個事件
EGLAttribKHR eglattrib[] = {EGL_CUDA_EVENT_HANDLE_NV, (EGLAttrib)timingDisabledEvent, EGL_NONE};
EGLSyncKHR eglSyncForCuda = eglCreateSync64KHR(dpy, EGL_SYNC_CUDA_EVENT_NV, eglattrib);  // 把CUDA事件包裝成EGL同步物件
eglWaitSyncKHR(dpy, eglSyncForCuda, 0);    // GL端在GPU上等待CUDA kernel完成，同樣不阻塞CPU
```
這是上一步的鏡像操作：`EGL_SYNC_CUDA_EVENT_NV` 這個特殊的 EGLSync 型別，讓 OpenGL ES 這端能反過來等待一個 **CUDA 事件**——`eglWaitSyncKHR()` 同樣是在 GPU 排程器層級等待，不阻塞 CPU。兩個方向的橋接合起來，形成一個完整的「GL → CUDA → GL」乒乓鏈：每一輪迴圈中，GL 複製紋理、CUDA 驗證並更新、再換下一輪 GL 複製——兩個 API 的命令佇列透過 EGLSync 緊密串接，CPU 全程不需要插手等待，是跨 API 同步的高效做法。

## 四、與其他同步機制的對照——本分類同步主題的完整圖譜

這篇與 [[CUDA125-SMP-0Intro-29-simpleAWBarrier]] 介紹的 `cuda::barrier`（同一個 API 內、裝置內的執行緒同步）、[[CUDA125-SMP-0Intro-18-simpleCallback]] 介紹的 `cudaStreamAddCallback`（GPU 完成後觸發 CPU 端回呼）性質都不同——本篇要解決的是**兩個不同的 GPU API（OpenGL ES 與 CUDA）之間、完全在 GPU 硬體排程層級的跨 API 同步**，是 0_Introduction 分類「同步機制演進光譜」在跨 API 場景下的延伸。

## 相關筆記

- [[CUDA125-SMP-2Concepts-01-EGLStream_CUDA_Interop]]（EGL Stream 的輪詢式 producer-consumer 模式，對照本篇的事件驅動同步）
- [[CUDA125-SMP-0Intro-18-simpleCallback]]（CPU 端非同步回呼機制，另一種跨層級同步手段）
- [[CUDA125-SMP-0Intro-29-simpleAWBarrier]]（裝置內同步原語 cuda::barrier）
