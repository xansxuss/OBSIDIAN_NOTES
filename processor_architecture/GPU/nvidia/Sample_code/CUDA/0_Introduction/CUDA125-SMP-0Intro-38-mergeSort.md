---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/mergeSort
source: cuda-samples-12.5/Samples/0_Introduction/mergeSort/mergeSort.cu, bitonic.cu, mergeSort_host.cpp
author: NVIDIA
published:
created: 2026-12-11
description: 示範GPU平行合併排序，分三階段：shared memory內bitonic sort排好基本區塊、取樣排名(sample rank)平行切分合併區間、再用bitonic merge網路平行合併
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - MergeSort
  - BitonicSort
  - ParallelAlgorithm
---

# 0_Introduction/mergeSort 原始碼解析

> 檔案：`mergeSort.cu`（取樣排名與合併調度）＋ `bitonic.cu`（排序與合併核心）＋ `mergeSort_host.cpp`（CPU端對照與流程協調）。示範如何把「合併排序」這個天生帶有強烈**序列相依性**（傳統合併排序要求兩個已排序子陣列依序合併）的演算法改寫成高度平行的 GPU 版本——關鍵手法是避免真正的序列合併，改用**取樣排名（sample ranking）**技巧，把合併工作切分成許多可以完全獨立平行處理的小區間。

## 一、第一階段——Bitonic Sort 排好底層小區塊

```cuda
__global__ void bitonicSortSharedKernel(uint *d_DstKey, uint *d_DstVal, ...) {
  __shared__ uint s_key[SHARED_SIZE_LIMIT];   // SHARED_SIZE_LIMIT = 1024
  ...
  // 標準bitonic sort網路：雙層迴圈，每一輪比較特定間距的元素對並視需要交換
}
```
Bitonic sort（雙調排序）是一種**比較次數固定、且可以完全平行比較**的排序網路：不論輸入資料長什麼樣子，排序 N 個元素永遠執行相同、預先決定好的一系列「比較-交換」操作序列，每一輪內的所有比較都互不相依，可以讓大量執行緒同時平行進行——這正是它特別適合 GPU 的原因（相對地，一般快速排序之類演算法依賴資料決定的分支路徑，難以平行化）。本範例先用這個 kernel，把輸入資料切成每塊 `SHARED_SIZE_LIMIT`（1024）個元素的小區塊，每個區塊完全在 **shared memory** 內用 bitonic sort 排好，得到許多各自獨立、內部已排序的小區塊。

## 二、第二階段——取樣排名：平行化合併的關鍵技巧

```cuda
__global__ void generateSampleRanksKernel(uint *d_RanksA, uint *d_RanksB, uint *d_SrcKey,
                                          uint stride, uint N, uint sortDir) {
  // 每隔SAMPLE_STRIDE(128)個元素取一個樣本，在對方已排序的子陣列中用二分搜尋找出它該插入的位置(rank)
  ...
}
```
一般合併排序把兩個已排序子陣列 A、B 合併成一個大陣列，標準做法是用兩個指標依序掃描比較——這個掃描動作**本質上是序列的**，無法直接平行化。本範例的解法：先從 A、B 兩邊各每隔 `SAMPLE_STRIDE` 個元素取出一個「樣本」，用二分搜尋法算出每個樣本在對方陣列中的插入位置（即「排名」，rank）——這些排名計算彼此完全獨立，可以平行進行。有了這些樣本的排名之後，整個合併後的大陣列就能被**切分成許多更小的區間**（elementary interval，每區間大小不超過 `SAMPLE_STRIDE`），而且已知每個小區間在最終結果中對應的確切位置與來源範圍。

## 三、第三階段——平行合併每個基本區間

```cuda
template <uint sortDir>
__global__ void bitonicMergeElementaryIntervalsKernel(uint *d_DstKey, uint *d_DstVal, ...) {
  __shared__ uint s_key[2 * SAMPLE_STRIDE];
  __shared__ uint s_val[2 * SAMPLE_STRIDE];
  __shared__ uint s_inf[2 * SAMPLE_STRIDE];   // 標記哪些位置是「填充用的哨兵值」
  ...
  // 反轉其中一半的順序，構造出一個雙調序列，再用bitonic merge排序
}
```
既然第二階段已經把合併任務切成許多邊界明確、彼此獨立的小區間，第三階段就能讓**每個區塊處理一個小區間**，各區塊完全平行、互不相依地完成自己負責的那一小段合併——做法是把兩個來源小區間（可能長度不同）用哨兵值（`s_inf` 標記）補齊成固定大小、刻意反轉其中一段順序構造出一個「雙調序列（bitonic sequence：先遞增後遞減，或反之）」，就能直接套用高效率的 bitonic merge 網路完成排序，而不需要寫一般合併排序那種帶有分支、難以平行化的雙指標掃描邏輯。

## 四、整體流程總覽

```
bitonicSortShared（排好每個1024元素的底層小區塊）
    ↓
迭代重複以下兩步，stride每輪倍增（2048、4096...），直到stride達整個陣列長度：
  generateSampleRanks（取樣+二分搜尋，平行算出切分點）
    ↓
  mergeRanksAndIndices（CPU/輔助：合併排名資料，算出每個基本區間的確切邊界）
    ↓
  bitonicMergeElementaryIntervals（平行合併每個基本區間）
```
整個演算法是「先局部排序、再逐層合併」的經典合併排序框架，但每一層合併都透過取樣排名技巧**拆解成大量獨立的小任務**交給 GPU 平行處理——這個「用取樣/二分搜尋找切分點，把序列相依的大任務拆成平行子任務」的思路，是許多平行排序/合併演算法（包括平行歸併排序、平行字串排序等）的通用核心手法，值得與單純的 bitonic sort（本篇第一階段，資料量不大時可直接整個用 bitonic sort 排序，不需要取樣切分）對照理解：**取樣排名技巧正是為了讓 bitonic sort 這類「只適合小範圍」的平行排序原語，能夠擴展到處理遠大於單一區塊 shared memory 容量的大型資料集**。

## 相關筆記

- [[CUDA125-SMP-0Intro-05-matrixMul]]（shared memory 作為高速暫存空間的另一種應用場景）
- [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]]（另一種平行歸約的分治設計對照）
