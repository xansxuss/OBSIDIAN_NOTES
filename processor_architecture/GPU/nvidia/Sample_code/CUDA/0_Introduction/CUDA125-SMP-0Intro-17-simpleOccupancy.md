---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleOccupancy
source: cuda-samples-12.5/Samples/0_Introduction/simpleOccupancy/simpleOccupancy.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範cudaOccupancyMaxPotentialBlockSize自動計算最佳block size，以及cudaOccupancyMaxActiveBlocksPerMultiprocessor量化occupancy指標
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - Occupancy
  - LaunchConfigurator
  - BlockSize
---

# 0_Introduction/simpleOccupancy 原始碼解析

> 檔案：`simpleOccupancy.cu`。示範 CUDA 內建的 **Occupancy（佔用率）計算與自動啟動配置 API**——與其讓程式設計者憑經驗或試誤法猜測 kernel 啟動時該用多大的 block size，CUDA Runtime 提供工具函式，根據 kernel 本身的暫存器/shared memory 使用量與目標裝置的硬體限制，**自動**算出能達到理論最高佔用率的 block size 建議值。

## 一、Occupancy（佔用率）的定義

> `activeWarps = numBlocks * blockSize / prop.warpSize;`
> `maxWarps = prop.maxThreadsPerMultiProcessor / prop.warpSize;`
> `occupancy = (double)activeWarps / maxWarps;`

Occupancy 定義為「一個 SM（Streaming Multiprocessor）上，實際能同時常駐（resident）的 warp 數」除以「這個 SM 硬體上限允許的最大 warp 數」。佔用率愈高，代表 SM 有愈多活躍的 warp 可供排程器在某個 warp 卡在記憶體等待時切換過去執行，愈能隱藏記憶體延遲；但佔用率並非唯一的效能指標——100% 佔用率的 kernel 不一定比 50% 佔用率的 kernel快，因為實際效能還受到記憶體存取模式、指令層級並行度等其他因素影響，程式碼註解中也明確指出：「這個 launch configurator 純粹基於佔用率計算，不直接等同效能，但通常是後續效能調校的良好起點」。

## 二、cudaOccupancyMaxActiveBlocksPerMultiprocessor——反向查詢

```cuda
static double reportPotentialOccupancy(void *kernel, int blockSize, size_t dynamicSMem) {
  int numBlocks;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, kernel, blockSize, dynamicSMem);
  int activeWarps = numBlocks * blockSize / prop.warpSize;
  int maxWarps = prop.maxThreadsPerMultiProcessor / prop.warpSize;
  return (double)activeWarps / maxWarps;
}
```
這個函式回答的問題是：「**給定**一個 kernel 與一組特定的 `blockSize`（執行緒配置）、`dynamicSMem`（動態 shared memory 用量），每個 SM 上最多能同時塞進幾個 block？」——`cudaOccupancyMaxActiveBlocksPerMultiprocessor()` 這個 API 內部會考慮 kernel 編譯後實際消耗的暫存器數量、靜態＋動態 shared memory 總量、以及目標裝置每個 SM 的暫存器檔案大小／shared memory 容量／最大執行緒數等硬體限制，自動算出 `numBlocks`（每個SM能塞的block數），再換算成佔用率百分比回報——用途是**驗證**某個已經選定的 block size 配置下，實際佔用率有多高。

## 三、cudaOccupancyMaxPotentialBlockSize——正向建議

```cuda
int blockSize, minGridSize;
cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, (void *)square, dynamicSMemUsage, arrayCount);
std::cout << "Suggested block size: " << blockSize << std::endl
          << "Minimum grid size for maximum occupancy: " << minGridSize << std::endl;

int gridSize = (arrayCount + blockSize - 1) / blockSize;  // 無條件進位，見vectorAdd筆記
square<<<gridSize, blockSize>>>(array, arrayCount);
```
這個 API 反過來回答：「這個 kernel，在這張裝置上，**什麼樣的** block size 能達到最高理論佔用率？」——不需要程式設計者自己嘗試一串候選值（128/256/512...）逐一測試，`cudaOccupancyMaxPotentialBlockSize()` 會直接計算並建議一個 `blockSize`，以及達到裝置滿載所需的最少 `minGridSize`（grid 中至少要有這麼多 block，才能讓所有 SM 都忙碌）。範例把這個建議值直接拿去算 `gridSize` 並啟動 kernel，形成一套**無需硬編碼執行配置、自動適應不同世代硬體**的啟動模式——這對需要在不同 GPU 型號（不同 SM 數量、不同暫存器/shared memory 容量）上都要有不錯表現的通用函式庫程式碼特別有價值。

## 四、對照組——刻意選用過小的 block size

```cuda
// This block size is too small. Given limited number of active blocks per
// multiprocessor, the number of active threads will be limited...
blockSize = manualBlockSize;  // 一個刻意偏小的手動指定值
```
範例同時提供 `automatic = false` 的對照路徑，刻意使用一個偏小的手動 block size，讓使用者能實際比較「自動建議值」與「不佳的手動選擇」之間佔用率與實測執行時間的差異，直觀感受 occupancy 對效能的影響方向（雖然如前述，佔用率並非效能的唯一決定因素）。

## 相關筆記

- [[CUDA125-SMP-0Intro-01-vectorAdd]]（grid/block 維度計算的無條件進位寫法對照）
