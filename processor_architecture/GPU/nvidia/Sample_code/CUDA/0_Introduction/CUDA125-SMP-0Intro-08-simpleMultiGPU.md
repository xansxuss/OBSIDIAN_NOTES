---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleMultiGPU
source: cuda-samples-12.5/Samples/0_Introduction/simpleMultiGPU/simpleMultiGPU.cu
author: NVIDIA
published:
created: 2026-12-11
description: 多GPU資料平行範例，用cudaSetDevice切換裝置搭配每裝置獨立stream，將reduce運算切分到多張卡非同步平行執行
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - MultiGPU
  - cudaSetDevice
  - DataParallelism
---

# 0_Introduction/simpleMultiGPU 原始碼解析

> 檔案：`simpleMultiGPU.cu`。示範**多 GPU 資料平行（data-parallel）**模式最基本的骨架——把一份大型資料切成多份，每一份指派給一張 GPU 卡各自獨立處理，與 [[CUDA125-SMP-0Intro-07-simpleP2P]] 的「兩卡協同存取同一份資料」不同，本範例是**資料切分**模式（每張卡處理自己那一份，互不存取對方記憶體），更接近多卡訓練/推論時常見的資料平行（data parallelism）概念雛型。

## 一、一個裝置、一個 Stream、一份獨立資料的慣例

```cuda
typedef struct {
  float *h_Data, *h_Sum, *h_Sum_from_device;
  float *d_Data, *d_Sum;
  cudaStream_t stream;
  int dataN;
} TGPUplan;

TGPUplan plan[MAX_GPU_COUNT];
for (i = 0; i < GPU_N; i++) {
  cudaSetDevice(i);                              // 切換「目前作用中」的裝置
  cudaStreamCreate(&plan[i].stream);              // 每個裝置各自的 stream
  cudaMalloc((void **)&plan[i].d_Data, ...);       // 每個裝置各自的裝置記憶體
  cudaMallocHost((void **)&plan[i].h_Data, ...);   // 每個裝置各自的 pinned host 記憶體
}
```
`TGPUplan` 結構體把「屬於某一張 GPU 的全部資源」打包成一個單位（資料指標、裝置記憶體指標、專屬 stream），`plan[MAX_GPU_COUNT]` 陣列則讓每張卡各自擁有一份完全獨立的資源——這是撰寫多 GPU 程式最基本也最重要的慣例：**CUDA context 綁定在呼叫執行緒 × 裝置的組合上**，`cudaSetDevice(i)` 切換的是「目前這個 CPU 執行緒接下來呼叫的 CUDA API 要作用在哪張裝置上」，之後所有 `cudaMalloc`／`cudaStreamCreate` 等呼叫都會作用在剛剛選定的裝置 `i` 上——因此每次要操作不同裝置前都必須先呼叫 `cudaSetDevice()` 切換。

## 二、資料平均切分（含餘數處理）

```cuda
for (i = 0; i < GPU_N; i++) {
  plan[i].dataN = DATA_N / GPU_N;
}
for (i = 0; i < DATA_N % GPU_N; i++) {
  plan[i].dataN++;   // 把除不盡的餘數依序分給前幾張卡，每卡多一筆
}
```
`DATA_N / GPU_N` 是整數除法，若 `DATA_N` 不是 `GPU_N` 的整數倍會有餘數——範例用第二個迴圈把這些「多出來」的資料，依序一筆一筆分配給編號較前面的 GPU（最多相差 1 筆），確保所有資料都被涵蓋且各卡負載盡量平均。

## 三、單一迴圈發派所有裝置的非同步工作——與 simpleStreams 相同的「先全發派再收集」模式

```cuda
for (i = 0; i < GPU_N; i++) {
  cudaSetDevice(i);
  cudaMemcpyAsync(plan[i].d_Data, plan[i].h_Data, ..., plan[i].stream);
  reduceKernel<<<BLOCK_N, THREAD_N, 0, plan[i].stream>>>(plan[i].d_Sum, plan[i].d_Data, plan[i].dataN);
  cudaMemcpyAsync(plan[i].h_Sum_from_device, plan[i].d_Sum, ..., plan[i].stream);
}
// 之後才用另一個迴圈逐一 cudaStreamSynchronize 收集結果
for (i = 0; i < GPU_N; i++) {
  cudaSetDevice(i);
  cudaStreamSynchronize(plan[i].stream);   // 等這張卡的工作做完
  ...彙總這張卡的 reduce 部分和...
}
```
這與 [[CUDA125-SMP-0Intro-04-simpleStreams]] 中「先把所有 kernel 發派完，再統一收集」的設計邏輯完全一致，只是把「同一張卡的多個 stream」換成「多張卡各自的 stream」：第一個迴圈用 `cudaMemcpyAsync`／kernel launch 把每張卡的工作**全部**以非阻塞方式發派出去（CPU 不等任何一張卡做完就繼續發派下一張），所有裝置因此能真正並行運算；第二個迴圈才逐一用 `cudaStreamSynchronize()` 等待各裝置完成並收集結果——這個「發派與收集分離」的模式，才能讓多張卡的運算時間重疊，而不是變成「卡1做完→卡2做完→卡3做完」的序列執行。

## 四、兩段式 Reduce——GPU 算部分和、CPU 做最終加總

```cuda
__global__ static void reduceKernel(float *d_Result, float *d_Input, int N) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int threadN = gridDim.x * blockDim.x;
  float sum = 0;
  for (int pos = tid; pos < N; pos += threadN) sum += d_Input[pos];
  d_Result[tid] = sum;
}
```
每個執行緒以**跨步（grid-stride loop）**的方式走訪自己負責的那些元素（`pos += threadN` 跳過其他執行緒負責的部分），把自己經手的所有元素加總成一個部分和寫回 `d_Result[tid]`——本範例kernel本身只做到「把 `N` 筆資料縮減成 `ACCUM_N`（= `BLOCK_N * THREAD_N`）筆部分和」這一層，程式碼註解明確指出：完整的平行 reduction 最佳化技巧另見官方 `reduction` 範例（屬於 `2_Concepts_and_Techniques` 分類，將於後續批次整理）。最終的「把 `ACCUM_N` 筆部分和加總成單一總和」這一步，本範例選擇交回 CPU 端用簡單迴圈完成（`sum += plan[i].h_Sum_from_device[j]`）——因為這個規模已經小到不值得再發一次 kernel。

## 相關筆記

- [[CUDA125-SMP-0Intro-04-simpleStreams]]
- [[CUDA125-SMP-0Intro-07-simpleP2P]]
