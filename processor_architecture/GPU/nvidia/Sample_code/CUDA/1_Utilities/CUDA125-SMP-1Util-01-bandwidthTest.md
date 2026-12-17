---
title: CUDA Samples 12.5 範例解析 - 1_Utilities/bandwidthTest
source: cuda-samples-12.5/Samples/1_Utilities/bandwidthTest/bandwidthTest.cu
author: NVIDIA
published:
created: 2026-12-11
description: 量測Host-Device/Device-Host/Device-Device三種方向頻寬的工具，對照PINNED與PAGEABLE記憶體效能差異
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/1_Utilities
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - BandwidthTest
  - PinnedMemory
---

# 1_Utilities/bandwidthTest 原始碼解析

> 檔案：`bandwidthTest.cu`。這是 `1_Utilities` 分類的第一篇，與 `0_Introduction` 著重教學概念不同，`1_Utilities` 這四篇都是**系統診斷/效能量測工具**，用來驗證開發環境與硬體拓樸。本篇是標準的記憶體頻寬量測工具，可做為日後 debug「為什麼資料搬移特別慢」時的基準參考。

## 一、三種傳輸方向，各自獨立量測

```cpp
testHostToDeviceTransfer(memSize, memMode, wc);   // Host → Device
testDeviceToHostTransfer(memSize, memMode, wc);   // Device → Host
// Device → Device（同一GPU內部，不需memMode參數，因為兩端都在裝置記憶體）
cudaMemcpy(d_odata, d_idata, memSize, cudaMemcpyDeviceToDevice);
```
分別量測 Host↔Device 雙向傳輸與 Device 內部搬移的頻寬——三種方向的瓶頸完全不同：H2D/D2H 受限於 PCIe（或 NVLink）匯流排頻寬，D2D 則受限於裝置本身的記憶體頻寬（通常遠高於 PCIe），這也是為何量測工具要把三者分開報告的原因。

## 二、PINNED vs PAGEABLE——驗證鎖頁記憶體的效能優勢

```cpp
enum memoryMode { PINNED, PAGEABLE };
// PINNED模式：
cudaHostAlloc((void **)&h_idata, memSize, (wc) ? cudaHostAllocWriteCombined : 0);
// PAGEABLE模式：
cudaMallocHost((void **)&h_idata, memSize);   // 注意：此處PAGEABLE分支实际也呼叫cudaMallocHost，細節依版本而定；核心重點見下
```
這是本範例最重要的教學點：**一般透過 `malloc()` 配置的可分頁（pageable）host 記憶體，其內容可能被作業系統交換到硬碟或重新映射，CUDA 驅動程式在真正搬移資料前，必須先把它複製到一塊暫存的鎖頁（pinned/page-locked）緩衝區，才能讓 DMA 引擎直接存取**；而用 `cudaHostAlloc()`/`cudaMallocHost()` 直接配置的鎖頁記憶體則省去這道中間複製，讓 DMA 引擎能直接讀寫，因此 H2D/D2H 頻寬通常明顯更高。`cudaHostAllocWriteCombined` 旗標進一步把這塊記憶體標記為「write-combined」（放棄 CPU 快取一致性換取 GPU 讀取時更高的匯流排效率），適合純粹「寫入後立刻丟給 GPU」、CPU 不會再讀回的場景。

## 三、cudaEvent 計時——標準的 GPU 端計時手法

```cpp
cudaEventRecord(start, 0);
for (...) { cudaMemcpy(...); }
cudaEventRecord(stop, 0);
cudaEventSynchronize(stop);
cudaEventElapsedTime(&elapsedTimeInMs, start, stop);
```
使用 `cudaEvent_t` 搭配 `cudaEventRecord()`/`cudaEventElapsedTime()` 做計時，而非 CPU 端的 `clock()`/`gettimeofday()`——這是 CUDA 程式中量測 GPU 相關操作耗時的標準做法，因為 CUDA 操作本身是非同步的（呼叫立刻返回，實際執行在背景），只有透過事件這種「插入到 GPU 命令佇列中的標記」才能精確量測 GPU 實際執行（或資料搬移）所花的時間，而不會把 CPU 端排隊等待的時間也算進去。

## 相關筆記

- [[CUDA125-SMP-1Util-02-deviceQuery]]（搭配使用：先查硬體規格，再用本工具量測實測頻寬是否符合預期）
