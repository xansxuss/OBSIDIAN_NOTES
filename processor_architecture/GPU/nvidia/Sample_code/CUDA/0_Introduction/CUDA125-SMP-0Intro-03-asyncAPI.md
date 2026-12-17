---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/asyncAPI
source: cuda-samples-12.5/Samples/0_Introduction/asyncAPI/asyncAPI.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範CUDA事件(cudaEvent_t)做GPU計時與CPU/GPU重疊執行，用cudaMemcpyAsync與非同步stream讓CPU在GPU運算時繼續做事
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - AsyncExecution
  - CUDAEvent
  - CPUGPUOverlap
---

# 0_Introduction/asyncAPI 原始碼解析

> 檔案：`asyncAPI.cu`。示範 CUDA **事件（event）**的兩種用途：(1) 精確量測 GPU 執行時間；(2) 讓 CPU 與 GPU 的工作**重疊執行（overlap）**——CPU 發出一連串非同步 CUDA 呼叫後不必阻塞等待，可以繼續做自己的運算，之後再輪詢事件狀態確認 GPU 是否完成。

## 一、非同步工作發派——全部進入同一個 stream（stream 0）

```cuda
cudaEventRecord(start, 0);
cudaMemcpyAsync(d_a, a, nbytes, cudaMemcpyHostToDevice, 0);
increment_kernel<<<blocks, threads, 0, 0>>>(d_a, value);
cudaMemcpyAsync(a, d_a, nbytes, cudaMemcpyDeviceToHost, 0);
cudaEventRecord(stop, 0);
```
`cudaMemcpyAsync` 與一般 `cudaMemcpy` 不同，它**不會阻塞（block）呼叫它的 CPU 執行緒**——API 呼叫會立即回傳，實際的記憶體複製工作被排入指定的 CUDA stream（這裡傳入 `0` 代表預設 stream）中依序執行。配合 `increment_kernel<<<...,0,0>>>` 的 kernel 啟動（kernel 啟動本身永遠是非同步的，不論用哪個 stream），這五行程式碼的效果是：CPU 把「複製到裝置→執行 kernel→複製回主機」這一整串工作**一次全部排入 GPU 的工作佇列**後，立刻往下執行，不會卡住等任何一步完成。`cudaEventRecord(event, stream)` 則是在 stream 中插入一個時間戳記標記，GPU 實際執行到該標記時才會記錄時間，而不是 CPU 呼叫當下的時間——這是量測**純 GPU 執行時間**（排除 CPU 端排隊延遲）的關鍵。

## 二、CPU／GPU 重疊——輪詢而非阻塞等待

```cuda
unsigned long int counter = 0;
while (cudaEventQuery(stop) == cudaErrorNotReady) {
  counter++;
}
```
`cudaEventQuery(event)` 是**非阻塞**查詢函式：立即回傳目前狀態（`cudaSuccess` 表示已完成，`cudaErrorNotReady` 表示尚未完成），不會讓 CPU 停下來等待。本範例用一個忙碌等待（busy-wait）迴圈示範這個概念——在真實應用中，`counter` 遞增這段迴圈身體應換成 CPU 自己的有用運算（例如準備下一批資料、處理前一批的 CPU 端後處理），這正是**CPU/GPU 重疊執行**模式的核心價值：GPU 在背景跑計算的同時，CPU 沒有閒置，而是利用這段「GPU 忙碌中」的時間做其他工作，藉此隱藏（hide）GPU 延遲，提升整體系統吞吐量。若要阻塞等待（不重疊），應改用 `cudaEventSynchronize(stop)` 或 `cudaDeviceSynchronize()`。

## 三、cudaEventElapsedTime——量測純 GPU 執行時間

```cuda
cudaEventElapsedTime(&gpu_time, start, stop);
```
回傳 `start` 與 `stop` 兩個事件之間，GPU 實際執行所花費的毫秒數（內部透過 GPU 的硬體計時器實作，精度約 0.5 微秒）。範例同時用 CPU 端的 `StopWatchInterface`（`sdkStartTimer`/`sdkStopTimer`）量測「CPU 發出這些非同步呼叫總共花了多久」，兩者數字通常差異懸殊：CPU 端計時只包含把工作排入佇列的極短時間，而 GPU 端計時包含完整的記憶體複製＋kernel 執行時間——這個對比直接印證了非同步呼叫「發出去很快，但背後工作仍在跑」的特性。

## 四、cudaMallocHost——為何用 pinned memory

```cuda
cudaMallocHost((void **)&a, nbytes);  // 而非 malloc()
```
`cudaMallocHost` 配置的是**鎖頁記憶體（pinned / page-locked memory）**，作業系統保證這塊記憶體不會被置換到磁碟或搬移位址，GPU 的 DMA 引擎才能直接對其進行高速傳輸。這是 `cudaMemcpyAsync` 真正達到非同步效果的**必要條件**——若用一般 `malloc()` 分配的可分頁記憶體（pageable memory）呼叫 `cudaMemcpyAsync`，CUDA Runtime 會在背後退化成同步複製（先內部複製到暫存的 pinned buffer），非同步效果會消失。詳細的鎖頁記憶體/零拷貝概念可參照 `edge_AI/architecture/pinned_memory` 既有筆記。

## 五、cudaProfilerStart/Stop——限定剖析區間

```cuda
cudaProfilerStart();
...
cudaProfilerStop();
```
搭配 Nsight Systems/Nsight Compute 等外部剖析工具使用，讓剖析工具只收集這兩個呼叫之間的資料，避免程式初始化（裝置選擇、記憶體配置等非關鍵路徑）的雜訊混入效能分析報告。

## 相關筆記

- [[CUDA125-SMP-0Intro-01-vectorAdd]]
- `edge_AI/architecture/pinned_memory`（既有筆記）
