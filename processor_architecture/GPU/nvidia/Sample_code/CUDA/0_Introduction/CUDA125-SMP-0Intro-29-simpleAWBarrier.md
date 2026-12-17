---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleAWBarrier
source: cuda-samples-12.5/Samples/0_Introduction/simpleAWBarrier/simpleAWBarrier.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範Volta起的cuda::barrier硬體加速屏障與grid-wide同步(cooperative groups grid.sync())，需搭配cudaLaunchCooperativeKernel合作式啟動
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CudaBarrier
  - CooperativeGroups
  - GridSync
  - CooperativeLaunch
---

# 0_Introduction/simpleAWBarrier 原始碼解析

> 檔案：`simpleAWBarrier.cu`。範例名稱中的 AW 代表 **Arrive/Wait**——示範 Volta 架構（Compute Capability 7.0+）起引入的 `cuda::barrier`（C++ 標準庫風格的硬體加速屏障）與 Cooperative Groups 的**整個 grid 層級同步**（`grid.sync()`），並展示啟動這類 kernel 所必需的**合作式核心啟動（cooperative launch）**機制。整體任務是計算兩個向量的內積、取平方根，再用結果正規化（normalize）這兩個向量——一個天然需要「先算出全域總和，才能讓所有執行緒讀取並繼續運算」的跨區塊同步場景。

## 一、為什麼需要 grid 層級同步——不只是區塊內同步

```cuda
cg::grid_group grid = cg::this_grid();
...
reduceBlockData<false>(barrier, tile32, threadSum, &partialResults[blockIdx.x]);  // 各區塊各自算出局部內積和
cg::sync(grid);                                                                   // 等「所有區塊」都寫完才能繼續
if (blockIdx.x == 0) {
  // 只有第0個區塊，把所有區塊的局部結果加總成最終值
  ...
}
cg::sync(grid);          // 再次全grid同步，確保finalValue已寫好
const double finalValue = partialResults[0];
// 所有執行緒讀取finalValue，對向量做正規化
```
`__syncthreads()`（見 [[CUDA125-SMP-0Intro-05-matrixMul]]）只能同步**同一個區塊內**的執行緒；但本範例需要「所有區塊都算完各自的局部和」之後，才能讓某個區塊彙總出最終答案，再讓**所有區塊**都讀到這個最終答案繼續運算——這是跨越整個 grid 的同步需求。Cooperative Groups 的 `cg::this_grid()`／`cg::sync(grid)`（grid-wide sync）正是為了這種場景設計：讓一個 kernel 內部能安全地分成多個「階段」，階段之間用 grid 層級的屏障隔開，確保前一階段的所有區塊都真正執行完畢才進入下一階段。

## 二、cuda::barrier——硬體加速的 Arrive/Wait 屏障

```cuda
__shared__ cuda::barrier<cuda::thread_scope_block> barrier;
if (threadIdx.x == 0) {
  init(&barrier, blockDim.x);     // 只由一個執行緒初始化，參與者數量=區塊大小
}
cg::sync(cta);                    // 確保barrier初始化完成後，其他執行緒才看得到

...
auto token = barrier.arrive();    // 「我已到達」，不阻塞，立刻拿到一個token繼續做其他事
...
barrier.wait(std::move(token));   // 真正需要等待的地方才呼叫wait，阻塞到所有參與者都arrive
```
`cuda::barrier` 是 C++ 標準庫 `<barrier>`（C++20引入的概念）的 CUDA 版本，由 Volta 架構開始在硬體層級加速。與傳統 `__syncthreads()`「一到那行程式碼就立刻阻塞等待」不同，`arrive()`／`wait()` 拆成兩個獨立步驟：**到達（arrive）不代表立刻阻塞**，執行緒可以先去做一些與同步無關的其他工作，稍後才呼叫 `wait()` 真正等待所有參與者到齊——這種「到達」與「等待」解耦的設計，讓程式有機會在等待同步完成的期間插入計算，掩蓋（overlap）同步的延遲，是比單純 `__syncthreads()` 更細緻的同步原語。本範例中搭配 `cg::thread_block_tile<32>` warp 內部用 `shfl_down` 做 warp 層級的歸約（reduction），再用 `cuda::barrier` 確保所有 warp 的局部結果都寫入 shared memory `tmp[]` 後，才由 0 號 warp 讀出做最後一輪歸約——這個模式與 [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]] 的二元樹歸約手法互補，但換成了更靈活的屏障原語。

## 三、合作式核心啟動——grid 同步的先決條件

```cpp
int numBlocksPerSm = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &numBlocksPerSm, normVecByDotProductAWBarrier, blockSize, smemSize);
int minGridSize = multiProcessorCount * numBlocksPerSm;
...
cudaLaunchCooperativeKernel((void *)normVecByDotProductAWBarrier, dimGrid, dimBlock,
                            kernelArgs, smemSize, NULL);
```
`cg::sync(grid)`（grid-wide 同步）**只有在用 `cudaLaunchCooperativeKernel()` 啟動的 kernel 中才合法**，不能用一般的 `<<<...>>>` 執行配置語法啟動——原因是：一般啟動方式不保證所有區塊會被同時排程到 SM 上執行（硬體資源不足時可能分批輪流跑），若某些區塊還沒被排上就要求全體同步，會造成死結（deadlock）。因此合作式啟動要求 host 端**事先用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor()` 查詢「每個 SM 實際能同時塞進幾個區塊」**（見 [[CUDA125-SMP-0Intro-17-simpleOccupancy]] 的佔用率計算 API），乘上 SM 數量算出整個裝置真正能**同時**容納的總區塊數上限（`minGridSize`），確保啟動的區塊數不超過這個硬體同時駐留上限，才能保證所有區塊真的會被同時排程、grid 同步才不會死結。`__CUDA_ARCH__ >= 700` 的前置條件編譯判斷也呼應了這是 Volta 起才支援的硬體特性。

## 相關筆記

- [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]]（Cooperative Groups 基礎：thread_block/tiled_partition/二元樹歸約）
- [[CUDA125-SMP-0Intro-17-simpleOccupancy]]（cudaOccupancyMaxActiveBlocksPerMultiprocessor 佔用率查詢 API）
- [[CUDA125-SMP-0Intro-05-matrixMul]]（區塊內 __syncthreads() 同步對照）
