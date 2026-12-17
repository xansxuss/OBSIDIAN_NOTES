---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/reduction + reductionMultiBlockCG
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/reduction/reduction_kernel.cu, reductionMultiBlockCG/reductionMultiBlockCG.cu
author: NVIDIA
published:
created: 2026-12-11
description: 經典的平行歸約七階段漸進最佳化(reduce0~reduce7)，從除法/模數運算到warp shuffle，MultiBlockCG用grid.sync()單一kernel完成全部歸約
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ParallelReduction
  - WarpShuffle
  - CooperativeGroups
  - PerformanceOptimization
---

# 2_Concepts_and_Techniques/reduction 與 reductionMultiBlockCG 原始碼解析

> 檔案：`reduction_kernel.cu`（`reduce0`~`reduce7` 共七個漸進最佳化版本）＋ `reductionMultiBlockCG.cu`。這是 NVIDIA 官方技術部落格《Optimizing Parallel Reduction in CUDA》一文的範例原始碼，堪稱 CUDA 效能最佳化教學的經典範例——同一個「把陣列所有元素加總」的簡單問題，透過七個版本層層遞進的最佳化，具體展示 GPU 程式效能調校的思路演進。本篇依序記錄每個版本解決的問題。

## 一、reduce0——最直覺寫法，但modulo運算與warp分歧嚴重拖慢速度

```cuda
for (unsigned int s = 1; s < blockDim.x; s *= 2) {
  if ((tid % (2 * s)) == 0) {       // modulo運算慢，且造成同一個warp內部分執行緒做、部分不做(warp divergence)
    sdata[tid] += sdata[tid + s];
  }
  cg::sync(cta);
}
```
最樸素的樹狀歸約：每一輪只有 `tid % (2*s) == 0` 的執行緒做加法。問題有二：(1) 整數取模（`%`）是相對昂貴的運算；(2) 隨著 `s` 增大，同一個 warp 內「符合條件」與「不符合條件」的執行緒交錯混雜，造成嚴重的 **warp 分歧（warp divergence）**——同一個 warp 內的執行緒必須硬體層級地分兩批序列執行，浪費一半以上的平行運算資源。

## 二、reduce1——改用連續執行緒定址，消除warp分歧，但引入shared memory bank conflict

```cuda
for (unsigned int s = 1; s < blockDim.x; s *= 2) {
  int index = 2 * s * tid;
  if (index < blockDim.x) { sdata[index] += sdata[index + s]; }   // 改用連續的tid做條件判斷，同一warp內執行緒要嘛全做要嘛全不做
}
```
把條件判斷從「對 `tid` 取模」改成「用連續遞增的 `index`」，讓同一個 warp 內的執行緒要嘛全部滿足條件、要嘛全部不滿足，消除 warp 分歧。但這個寫法的記憶體存取模式（`index` 以 `2*s` 為間隔跳躍存取）容易造成 shared memory 的 **bank conflict**（多個執行緒同時存取同一個 memory bank，需要序列化處理）。

## 三、reduce2——序列定址（sequential addressing），同時消除分歧與bank conflict

```cuda
for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
  if (tid < s) { sdata[tid] += sdata[tid + s]; }   // s從一半開始遞減，每個進行運算的執行緒存取位置彼此連續不跳躍
}
```
把迴圈方向反過來（`s` 從 `blockDim.x/2` 開始遞減），讓每一輪參與運算的執行緒（`tid < s`）在記憶體中的存取位置是**連續**的，同時解決了 warp 分歧與 bank conflict 兩個問題——這是處理 shared memory 歸約時最常見的標準寫法。

## 四、reduce3——減少一半的啟動執行緒數，在載入階段就先做一次加法

```cuda
unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;   // 每個執行緒負責處理2個元素，而非1個
T mySum = (i < n) ? g_idata[i] : 0;
if (i + blockDim.x < n) mySum += g_idata[i + blockDim.x];        // 載入的同時就做第一次加法，而非之後才歸約
sdata[tid] = mySum;
```
前三個版本都是「啟動 n 個執行緒，各自載入 1 個元素」，但事實上第一輪歸約永遠會讓一半的執行緒閒置——`reduce3` 乾脆只啟動 `n/2` 個執行緒，讓每個執行緒一開始就處理 2 個元素並做一次加法（相當於省去了第一輪歸約迴圈），減少了總執行緒數與對應的排程負擔。

## 五、reduce4/reduce5——warp shuffle 取代最後幾輪的 shared memory 同步

```cuda
// 當s收斂到≤32（一個warp大小）時，改用warp shuffle，不需要__syncthreads()
cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);
if (cta.thread_rank() < 32) {
  if (blockSize >= 64) mySum += sdata[tid + 32];
  for (int offset = tile32.size() / 2; offset > 0; offset /= 2) {
    mySum += tile32.shfl_down(mySum, offset);    // warp內執行緒直接透過暫存器交換資料，無需經過shared memory
  }
}
```
當歸約進行到剩下 32 個（一個 warp 大小）或更少的元素時，由於同一個 warp 內的執行緒天生就是鎖步（lockstep）執行（Volta 之前），不需要 `__syncthreads()` 就能安全地互相讀寫資料——`reduce4`/`reduce5` 利用 **Cooperative Groups 的 `tile32.shfl_down()`**，讓 warp 內執行緒直接透過暫存器層級的資料交換完成最後幾輪歸約，完全省去 shared memory 存取與同步的開銷。`reduce5` 進一步用模板參數 `blockSize` 讓編譯器能把整個迴圈展開成固定次數的程式碼（搭配 host 端的 `switch` 陳述式依實際 block size 選擇對應模板實例，詳見 [[CUDA125-SMP-0Intro-05-matrixMul]] 筆記提到的模板編譯期最佳化思路）。

## 六、reduce6/reduce7——grid-stride loop，讓單一 kernel 彈性處理任意大小的輸入

```cuda
unsigned int gridSize = blockSize * gridDim.x;
while (i < n) {
  mySum += g_idata[i];
  if ((i + blockSize) < n) mySum += g_idata[i + blockSize];
  i += gridSize;    // grid-stride loop：執行緒數不受輸入大小n限制，各自負責多個元素
}
```
`reduce7` 用 **grid-stride loop**（執行緒處理完自己的元素後，直接跳到下一個「跨網格」位置繼續處理，而非啟動恰好 `n` 個執行緒），讓同一份 kernel 程式碼能有效處理遠大於目前 grid 大小的輸入資料，也讓啟動的區塊數可以依照裝置實際 SM 數量做調校（而非依照資料量決定），充分利用硬體資源。

## 七、reductionMultiBlockCG——用 Cooperative Groups 的 grid.sync() 單一 kernel 完成全部歸約

```cuda
extern "C" __global__ void reduceSinglePassMultiBlockCG(const float *g_idata, float *g_odata, unsigned int n) {
  cg::grid_group grid = cg::this_grid();
  // 第一階段：各區塊各自算出部分和，寫進shared memory/global memory
  // grid.sync()：等待「全部」區塊都完成第一階段
  // 第二階段：第一個區塊的執行緒再做一次跨區塊的最終歸約
}
// host端：必須用cudaLaunchCooperativeKernel()啟動，一般<<<>>>語法不支援grid-wide同步
```
前面所有版本都需要**兩個獨立的 kernel 呼叫**：第一個 kernel 算出每個區塊的部分和，第二個 kernel（或遞迴呼叫同一個 kernel）再把這些部分和加總成最終結果——因為一般 kernel 內無法做到「跨區塊」等待同步。`reductionMultiBlockCG` 利用 [[CUDA125-SMP-0Intro-29-simpleAWBarrier]] 介紹過的 `cg::grid_group`／`cg::sync(grid)` 機制，讓**單一次 kernel 呼叫**（搭配 `cudaLaunchCooperativeKernel()`）就能完成「各區塊局部歸約 → grid-wide同步 → 最終跨區塊歸約」的完整流程，省去第二次 kernel 啟動的額外負擔（kernel 啟動本身有固定的排程開銷）。

## 相關筆記

- [[CUDA125-SMP-0Intro-29-simpleAWBarrier]]（cg::grid_group與cg::sync(grid)的基礎語法，以及cudaLaunchCooperativeKernel啟動方式）
- [[CUDA125-SMP-0Intro-31-simpleVoteIntrinsics]]（warp層級操作的另一個例子，本系列shfl_down與vote intrinsics同屬warp-level primitive工具箱）
- [[CUDA125-SMP-0Intro-05-matrixMul]]（模板參數在編譯期產生最佳化程式碼的思路，本系列reduce5沿用）
