---
title: CUDA Samples 12.5 範例解析 - 1_Utilities/topologyQuery
source: cuda-samples-12.5/Samples/1_Utilities/topologyQuery/topologyQuery.cu
author: NVIDIA
published:
created: 2026-12-11
description: 用cudaDeviceGetP2PAttribute列舉多GPU間P2P連結能力(存取支援/效能等級/原子操作)與GPU-CPU原子支援的拓樸查詢工具
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/1_Utilities
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - TopologyQuery
  - P2P
  - MultiGPU
---

# 1_Utilities/topologyQuery 原始碼解析（1_Utilities 分類最後一篇）

> 檔案：`topologyQuery.cu`。是 `1_Utilities` 分類最後一篇，也是篇幅最短的一篇——核心只是兩層 for 迴圈搭配 `cudaDeviceGetP2PAttribute()` 查詢多 GPU 系統的拓樸資訊。在規劃 [[hw-decode-pipeline]] 這類跨多 GPU 架構的程式前，這類拓樸查詢正是第一步要做的事——先搞清楚系統裡的 GPU 之間實際上怎麼連接、連接品質如何。

## 一、GPU↔GPU 連結能力查詢——三個 P2P 屬性

```cuda
for (int device1 = 0; device1 < deviceCount; device1++) {
  for (int device2 = 0; device2 < deviceCount; device2++) {
    if (device1 == device2) continue;
    cudaDeviceGetP2PAttribute(&accessSupported, cudaDevP2PAttrAccessSupported, device1, device2);
    cudaDeviceGetP2PAttribute(&perfRank, cudaDevP2PAttrPerformanceRank, device1, device2);
    cudaDeviceGetP2PAttribute(&atomicSupported, cudaDevP2PAttrNativeAtomicSupported, device1, device2);
    if (accessSupported) {
      std::cout << "GPU" << device1 << " <-> GPU" << device2 << ": Atomic=" << atomicSupported
                << ", PerfRank=" << perfRank << std::endl;
    }
  }
}
```
對每一對 GPU（排除自己對自己），查詢三項 P2P（Peer-to-Peer）屬性：
- `cudaDevP2PAttrAccessSupported`：這兩顆 GPU 之間是否支援直接存取彼此記憶體（不經過 CPU 中轉）——這是能否啟用 [[CUDA125-SMP-0Intro-39-vectorAddMMAP]] 一類跨 GPU 記憶體映射/P2P 存取的前提條件。
- `cudaDevP2PAttrPerformanceRank`：連結效能等級（數值越低通常表示效能越好，實際意義依系統拓樸而定——例如同一塊主機板上透過 NVLink 直連的兩顆 GPU，效能等級會優於透過 PCIe 交換器甚至跨 NUMA node 連接的兩顆 GPU）。
- `cudaDevP2PAttrNativeAtomicSupported`：這兩顆 GPU 之間是否支援原生的跨裝置原子操作（例如一顆 GPU 的 kernel 直接對另一顆 GPU 記憶體做 `atomicAdd`）。

## 二、GPU↔CPU 原子支援查詢

```cuda
for (int device = 0; device < deviceCount; device++) {
  cudaDeviceGetAttribute(&atomicSupported, cudaDevAttrHostNativeAtomicSupported, device);
  std::cout << "GPU" << device << " <-> CPU: Atomic=" << atomicSupported << std::endl;
}
```
除了 GPU↔GPU 之間，程式也查詢每顆 GPU 與 **主機（CPU）記憶體** 之間是否支援原生原子操作（`cudaDevAttrHostNativeAtomicSupported`）——這項資訊與系統是否支援 Address Translation Services（ATS）或類似的統一記憶體一致性機制相關，決定了 kernel 能否直接對 pinned host memory 做原子操作，而不需要先把資料搬到裝置記憶體。

## 三、拓樸查詢在實務上的定位

這篇範例篇幅雖短，但功能上是許多多 GPU 應用程式**啟動時第一步要做的健檢**：在真正配置 P2P 記憶體存取（`cudaDeviceEnablePeerAccess()`）或規劃跨 GPU 的資料分割策略之前，先用這類查詢確認系統拓樸——哪些 GPU 彼此直連、哪些需要經過較慢的路徑——避免在不支援或效能不佳的連結上貿然啟用 P2P 存取導致效能不升反降，或甚至執行期錯誤。

## 1_Utilities 分類總結

`1_Utilities` 的四篇範例（bandwidthTest、deviceQuery、deviceQueryDrv、topologyQuery）合觀，構成一套完整的**環境健檢工具箱**：先用 deviceQuery/deviceQueryDrv 確認硬體規格與驅動版本，再用 bandwidthTest 驗證實測頻寬是否符合預期，最後（若為多 GPU 系統）用 topologyQuery 確認 GPU 之間的連接拓樸——這四篇範例本身雖然簡短，卻是開發任何上層 CUDA 應用程式前，值得保留在工具箱中隨時可以拿出來跑一次的診斷腳本。

## 相關筆記

- [[CUDA125-SMP-1Util-01-bandwidthTest]]（頻寬量測，環境健檢三部曲之一）
- [[CUDA125-SMP-1Util-02-deviceQuery]]（硬體規格查詢，環境健檢三部曲之一）
- [[CUDA125-SMP-0Intro-39-vectorAddMMAP]]（P2P/跨GPU記憶體映射的實際應用，本篇查詢結果是其前提條件）
