---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/streamOrderedAllocation + streamOrderedAllocationIPC + streamOrderedAllocationP2P
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/streamOrderedAllocation/, streamOrderedAllocationIPC/, streamOrderedAllocationP2P/
author: NVIDIA
published:
created: 2026-12-11
description: cudaMallocAsync/cudaFreeAsync搭配cudaMemPool的stream-ordered記憶體配置，延伸至跨行程IPC分享記憶體池與跨GPU P2P存取控制
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - StreamOrderedAllocation
  - MemoryPool
  - IPC
  - P2P
---

# 2_Concepts_and_Techniques/streamOrderedAllocation + streamOrderedAllocationIPC + streamOrderedAllocationP2P 原始碼解析

> 三篇範例合觀，完整呈現 CUDA 11.2 引入的 **Stream-Ordered Memory Allocator**（`cudaMallocAsync`/`cudaFreeAsync` + `cudaMemPool` 家族 API）——這是對 [[CUDA125-SMP-0Intro-39-vectorAddMMAP]] 介紹的虛擬記憶體管理 API 的進一步封裝，把記憶體配置/釋放也變成像 kernel 啟動一樣「可排入 stream、依序執行」的非同步操作。

## 一、問題背景——傳統 cudaMalloc/cudaFree 是同步且全域的

傳統 `cudaMalloc()`/`cudaFree()` 是**同步**操作：呼叫會讓 CPU 等待驅動程式完成配置／釋放，且這個操作實際上會讓驅動程式對整個裝置做一次同步（隱含等待裝置上所有 stream 的工作完成）——在需要頻繁配置/釋放暫存緩衝區的程式中（例如迭代演算法每輪都要配置暫存空間），這種同步特性會造成效能瓶頸，破壞 stream 之間原本該有的平行重疊執行。

## 二、cudaMallocAsync/cudaFreeAsync——把記憶體生命週期也排進 stream 順序

```cpp
checkCudaErrors(cudaMallocAsync(&d_a, bytes, stream));   // 配置動作「排入」stream，不阻塞CPU等待完成
// ...在同一個stream上啟動kernel，使用d_a...
checkCudaErrors(cudaFreeAsync(d_a, stream));              // 釋放動作同樣排入stream，確保在kernel使用完d_a之後才真正釋放
```
`cudaMallocAsync()`／`cudaFreeAsync()` 讓記憶體配置與釋放都變成**排入特定 stream 的非同步操作**——配置與釋放的時機依照該 stream 上的執行順序決定（這正是「stream-ordered」這個名稱的由來），不再需要驅動程式對整個裝置做同步。這讓記憶體生命週期管理能夠像 kernel 啟動、`cudaMemcpyAsync()` 一樣自然地融入 [[CUDA125-SMP-0Intro-04-simpleStreams]] 介紹的多 stream 重疊執行模式中，不會成為破壞平行性的同步點。

## 三、cudaMemPool——記憶體池，讓釋放的記憶體能快速被同一程式重用

```cpp
cudaMemPool_t memPool;
cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, (void *)&thresholdVal);
// 設定一個「釋放閾值」：池內保留的記憶體量在閾值以下時，cudaFreeAsync不會真的歸還給作業系統/驅動程式，
// 而是留在池內等待下一次cudaMallocAsync快速重複利用（省去向驅動程式重新申請的開銷）
```
搭配 **Memory Pool（記憶體池）** 機制，`cudaFreeAsync()` 釋放的記憶體不一定會立刻歸還給系統，而是可以保留在一個池子裡；下一次呼叫 `cudaMallocAsync()` 若請求相近大小的記憶體，驅動程式能直接從池內快速分配，省去向底層重新申請實體記憶體的昂貴操作——`cudaMemPoolAttrReleaseThreshold` 這個屬性正是用來控制「池內最多保留多少閒置記憶體才觸發真正釋放」，讓程式在記憶體使用量與配置效能之間取得平衡。

## 四、streamOrderedAllocationIPC——把記憶體池分享給其他行程

```cpp
// 擁有者行程：把記憶體池匯出成一個可跨行程傳遞的控制代碼
cudaMemPoolExportToShareableHandle(&shareableHandle, memPool, cudaMemHandleTypePosixFileDescriptor, 0);
// ...透過一般的IPC機制（如Unix domain socket）把這個handle傳給另一個行程...

// 另一個行程：匯入這個記憶體池控制代碼
cudaMemPoolImportFromShareableHandle(&importedMemPool, shareableHandle, cudaMemHandleTypePosixFileDescriptor, 0);
cudaMemPoolImportPointer(&importedPtr, importedMemPool, &exportData);   // 匯入特定一塊已配置記憶體的指標
```
這篇把 [[CUDA125-SMP-0Intro-09-simpleIPC]] 介紹的跨行程記憶體共享概念，延伸到 Stream-Ordered Allocator 的世界——`cudaMemPoolExportToShareableHandle()`／`cudaMemPoolImportFromShareableHandle()` 讓**整個記憶體池**（而不只是單一塊配置）能被匯出成一個跨行程可用的控制代碼，讓其他行程匯入使用；`cudaMemPoolImportPointer()` 則進一步匯入池內「某一塊特定記憶體」的實際位址。

## 五、streamOrderedAllocationP2P——跨 GPU 的存取權限控制

```cpp
cudaDeviceGetDefaultMemPool(&memPool, p2pDevices.first);   // 取得GPU 0的預設記憶體池
cudaMallocAsync(&dev0_srcVec, bytes, stream1);              // 在GPU 0上配置記憶體

cudaMemAccessDesc desc;
desc.location.type = cudaMemLocationTypeDevice;
desc.location.id = p2pDevices.second;    // 目標：GPU 1
desc.flags = cudaMemAccessFlagsProtReadWrite;
cudaMemPoolSetAccess(memPool, &desc, 1);   // 明確授權GPU 1能存取GPU 0記憶體池配置出的記憶體
```
與 [[CUDA125-SMP-0Intro-07-simpleP2P]] 介紹的傳統 `cudaDeviceEnablePeerAccess()`（授權整個裝置層級的 P2P 存取）不同，Stream-Ordered Allocator 用 `cudaMemPoolSetAccess()` 做**更細緻的記憶體池層級存取控制**——必須明確針對每一個記憶體池、每一個想要存取的對端裝置，授予存取權限（`cudaMemAccessDesc` 描述「哪個裝置」有「什麼存取權限」），這讓多 GPU 程式能更精確地控制哪些記憶體池、對哪些裝置可見，而非粗粒度地對整個裝置開放或關閉。

## 相關筆記

- [[CUDA125-SMP-0Intro-39-vectorAddMMAP]]（虛擬記憶體管理API，Stream-Ordered Allocator背後的底層機制基礎）
- [[CUDA125-SMP-0Intro-09-simpleIPC]]（傳統跨行程記憶體共享機制，streamOrderedAllocationIPC的前身對照）
- [[CUDA125-SMP-0Intro-07-simpleP2P]]（傳統裝置層級P2P存取授權，與本篇記憶體池層級的細緻存取控制對照）
- [[CUDA125-SMP-0Intro-04-simpleStreams]]（多stream重疊執行的基礎，Stream-Ordered Allocator讓記憶體生命週期管理也能融入這套模式）
