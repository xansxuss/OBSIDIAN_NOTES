---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleP2P
source: cuda-samples-12.5/Samples/0_Introduction/simpleP2P/simpleP2P.cu
author: NVIDIA
published:
created: 2026-12-11
description: 多GPU Peer-to-Peer範例，用cudaDeviceCanAccessPeer偵測/cudaDeviceEnablePeerAccess啟用GPU間直接存取，kernel跨卡讀寫無需經過host
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - PeerToPeer
  - MultiGPU
  - UVA
---

# 0_Introduction/simpleP2P 原始碼解析

> 檔案：`simpleP2P.cu`。示範多 GPU 之間的 **Peer-to-Peer（P2P）直接記憶體存取**——兩張 GPU 卡若實體連線支援（例如同一 PCIe root complex 下，或透過 NVLink），kernel 可以直接讀寫**另一張卡**的裝置記憶體，資料不需要先繞經 CPU 端主機記憶體中轉，也能讓 GPU 間的記憶體複製（`cudaMemcpy`）直接走 GPU-to-GPU 路徑，而非 GPU→Host→GPU 的雙倍傳輸。

## 一、偵測 P2P 能力——cudaDeviceCanAccessPeer

```cuda
int can_access_peer;
for (int i = 0; i < gpu_n; i++) {
  for (int j = 0; j < gpu_n; j++) {
    if (i == j) continue;
    cudaDeviceCanAccessPeer(&can_access_peer, i, j);
    printf("> Peer access from GPU%d -> GPU%d : %s\n", i, j, can_access_peer ? "Yes" : "No");
    if (can_access_peer && p2pCapableGPUs[0] == -1) {
      p2pCapableGPUs[0] = i;
      p2pCapableGPUs[1] = j;
    }
  }
}
```
`cudaDeviceCanAccessPeer(&result, device, peerDevice)` 查詢「`device` 是否能直接存取 `peerDevice` 的記憶體」，並非所有 GPU 配對都支援——取決於實體連線拓樸（是否共用 PCIe root、是否有 NVLink 橋接）與驅動程式能力。範例對系統中所有 GPU 兩兩配對窮舉檢查，取第一組支援的配對使用；若系統中沒有任何一組支援 P2P 的 GPU，程式會直接 `exit(EXIT_WAIVED)`（跳過測試而非視為失敗，因為這是硬體拓樸限制，非程式錯誤）。

## 二、啟用 P2P——cudaDeviceEnablePeerAccess

```cuda
cudaSetDevice(gpuid[0]);
cudaDeviceEnablePeerAccess(gpuid[1], 0);   // 允許「目前裝置(0)」存取 gpuid[1]
cudaSetDevice(gpuid[1]);
cudaDeviceEnablePeerAccess(gpuid[0], 0);   // 允許「目前裝置(1)」存取 gpuid[0]
```
`cudaDeviceEnablePeerAccess(peerDevice, flags)` 作用在**目前用 `cudaSetDevice()` 選定的裝置**上（flags 參數目前保留必須傳 0），且必須**雙向個別啟用**——啟用「GPU0 能存取 GPU1」並不會自動啟用「GPU1 能存取 GPU0」，兩個方向需要各自呼叫一次（本範例正是如此，先切到裝置 0 啟用存取裝置 1，再切到裝置 1 啟用存取裝置 0）。結束後對稱地用 `cudaDeviceDisablePeerAccess()` 關閉。

## 三、UVA（Unified Virtual Address Space）簡化 cudaMemcpy

```cuda
cudaMallocHost(&h0, buf_size);  // 註解：Automatically portable with UVA
...
cudaMemcpy(g0, g1, buf_size, cudaMemcpyDefault);  // 不需指定方向！
```
在支援 UVA 的系統上（64 位元作業系統＋Compute Capability ≥ 2.0 的裝置皆支援），所有主機記憶體與所有裝置記憶體共用**同一個虛擬位址空間**，指標本身就能唯一識別出它指向主機還是哪一張裝置——因此 `cudaMemcpy` 可以傳入 `cudaMemcpyDefault`，讓 Runtime 自動從**指標本身**推斷應該走 Host→Device、Device→Host 還是 Device→Device（P2P）路徑，不需要像傳統寫法那樣由程式設計者手動指定 `cudaMemcpyHostToDevice`／`cudaMemcpyDeviceToDevice` 等方向。這讓程式碼在單 GPU/多 GPU、有 P2P/無 P2P 之間都能保持一致寫法。

## 四、Kernel 跨卡讀寫——真正的 P2P 存取

```cuda
cudaSetDevice(gpuid[1]);
SimpleKernel<<<blocks, threads>>>(g0, g1);  // kernel跑在GPU1上，但讀取的g0指向GPU0的記憶體！
```
啟用 P2P 後，即使目前選定的裝置是 `gpuid[1]`，kernel 仍能直接把 `g0`（實際配置在 `gpuid[0]` 上的裝置指標）當作一般指標傳入並讀取其內容——這是 P2P 與單純「P2P `cudaMemcpy`」的差異所在：不僅是記憶體複製可以跳過 host，**kernel 內的運算本身**也能直接跨卡存取，讓多 GPU 協同演算法（例如把一個大矩陣切成多塊分別放在不同 GPU 上處理，邊界元素需要跨卡讀取相鄰卡的資料）得以用近似單一記憶體空間的方式撰寫。

## 相關筆記

- [[CUDA125-SMP-0Intro-06-simpleZeroCopy]]（另一種繞過傳統 `cudaMemcpy` 的機制，但方向是 Host↔Device 而非 Device↔Device）
