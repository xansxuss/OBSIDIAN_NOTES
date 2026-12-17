---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/EGLStream_CUDA_Interop + EGLStream_CUDA_CrossGPU
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/EGLStream_CUDA_Interop/, EGLStream_CUDA_CrossGPU/
author: NVIDIA
published:
created: 2026-12-11
description: CUDA與EGL Stream互通的producer/consumer模式，CrossGPU版本進一步示範跨行程/跨GPU的EGL Stream資料流
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - EGLStream
  - Jetson
  - MultiGPU
---

# 2_Concepts_and_Techniques/EGLStream_CUDA_Interop 與 EGLStream_CUDA_CrossGPU 原始碼解析

> 檔案：`cuda_producer.cpp`/`cuda_consumer.cpp`（兩篇共用相同架構）。**EGL Stream** 是 Khronos 定義的標準機制，用於在不同的圖形/運算 API 之間（CUDA、OpenGL ES、Camera 等）建立一條生產者-消費者（producer-consumer）影格串流管線，常見於 Jetson 嵌入式平台的攝影機/顯示管線。此類範例依賴 EGL 與顯示環境（Jetson 平台或具備對應驅動的 x86_64 系統），本機無對應環境下僅做原始碼層級解析。這兩篇都已在 [[hw-decode-pipeline]] 的研究範圍內，可互相參照。

## 一、Producer-Consumer 模式——EGL Stream 的核心抽象

```cpp
// Producer端：CUDA產生影像資料，present給EGL Stream
cuEGLStreamProducerPresentFrame(&cudaProducer->cudaConn, cudaEgl, &cudaProducer->prodCudaStream);

// Consumer端：從EGL Stream取得影格
cuEGLStreamConsumerAcquireFrame(&(cudaConsumer->cudaConn), &cudaResource, &cudaConsumer->consCudaStream, 16000);
cuGraphicsResourceGetMappedEglFrame(&cudaEgl, cudaResource, 0, 0);
CUdeviceptr pDevPtr = (CUdeviceptr)cudaEgl.frame.pPitch[0];   // 取得裝置指標，直接餵給CUDA kernel處理
```
EGL Stream 的角色類似一條型別安全的「影格佇列」：producer 端呼叫 `cuEGLStreamProducerPresentFrame()` 把一塊 CUDA 裝置記憶體包裝的影格（`CUeglFrame`）送進串流；consumer 端呼叫 `cuEGLStreamConsumerAcquireFrame()` 取得下一個可用影格，再透過 `cuGraphicsResourceGetMappedEglFrame()` 把它轉換回一般的 CUDA 裝置指標（`CUdeviceptr`），之後就能像操作任何普通裝置記憶體一樣，直接餵給 kernel 處理——**影格資料全程停留在 GPU 顯示記憶體內，不需要透過 CPU 中轉**，這點與 [[CUDA125-SMP-0Intro-52-simpleCUDA2GL]] 的 CUDA/OpenGL PBO 互通模式異曲同工，差別只在於 EGL Stream 是一條「可持續串流」的管線，而非單次的緩衝區註冊。

## 二、輪詢串流狀態——EGL_STREAM_STATE_KHR

```cpp
while (1) {
  eglQueryStreamKHR(cudaConsumer->eglDisplay, cudaConsumer->eglStream, EGL_STREAM_STATE_KHR, &streamState);
  if (streamState == EGL_STREAM_STATE_DISCONNECTED_KHR) { /* 串流已斷線，結束 */ }
  if (streamState == EGL_STREAM_STATE_NEW_FRAME_AVAILABLE_KHR) break;   // 有新影格，跳出輪詢
}
```
Consumer 端用 `eglQueryStreamKHR()` 輪詢串流狀態，等待 `EGL_STREAM_STATE_NEW_FRAME_AVAILABLE_KHR` 旗標出現才真正去 acquire 影格——這是一種簡單的忙碌等待（busy-wait）同步機制，實務上若對延遲/CPU使用率敏感，會改用事件驅動的方式（見 [[CUDA125-SMP-2Concepts-02-EGLSync_CUDAEvent_Interop]]）。

## 三、CrossGPU 版本——跨行程、跨 GPU 的延伸

`EGLStream_CUDA_CrossGPU` 在相同的 producer/consumer 架構上疊加兩項延伸：
- **Producer 與 Consumer 分屬不同行程**（而非 `EGLStream_CUDA_Interop` 的單一行程內兩個執行緒）
- **Producer 與 Consumer 各自綁定不同的實體 GPU**（透過各自呼叫 `cuDeviceGet()`/`cuCtxCreate()` 選定不同裝置）

```cpp
// CrossGPU版本：producer與consumer各自在自己的行程、自己選定的GPU context下運作
cuCtxCreate(&context, 0, device);   // producer行程選GPU A
// ...另一個行程...
cuCtxCreate(&context, 0, device);   // consumer行程選GPU B
```
這個延伸證實 EGL Stream 這套機制本身就內建支援「跨行程、跨裝置」的資料交換——驅動程式在底層負責把 producer GPU 上產生的影格資料，透過系統互連（NVLink/PCIe）搬運到 consumer GPU 可存取的位置，應用程式層只需要處理標準的 acquire/present 呼叫，不需要手動管理跨裝置的資料搬移細節，這與 [[CUDA125-SMP-0Intro-09-simpleIPC]] 介紹的跨行程 IPC 記憶體共享機制是互補但更高階的抽象層。

## 相關筆記

- [[CUDA125-SMP-2Concepts-02-EGLSync_CUDAEvent_Interop]]（事件驅動的同步機制，取代本篇的輪詢等待）
- [[CUDA125-SMP-0Intro-52-simpleCUDA2GL]]（CUDA/OpenGL互通的單次緩衝區註冊模式，對照EGL Stream的持續串流模式）
- [[CUDA125-SMP-0Intro-09-simpleIPC]]（跨行程記憶體共享的底層機制）
