---
title: CUDA Samples 12.5 範例解析 - 3_CUDA_Features/StreamPriorities + binaryPartitionCG
source: cuda-samples-12.5/Samples/3_CUDA_Features/StreamPriorities/, binaryPartitionCG/
author: NVIDIA
published:
created: 2026-12-11
description: cudaStreamCreateWithPriority設定stream排程優先權，以及Cooperative Groups的binary_partition依條件動態拆分warp成兩個子群組各自歸約
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/3_CUDA_Features
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - StreamPriority
  - CooperativeGroups
  - WarpDivergence
---

# 3_CUDA_Features/StreamPriorities + binaryPartitionCG 原始碼解析

## 一、StreamPriorities——為stream設定排程優先權

```cuda
int priority_low, priority_hi;
cudaDeviceGetStreamPriorityRange(&priority_low, &priority_hi);   // 查詢此裝置支援的優先權範圍
cudaStream_t st_hi, st_low;
cudaStreamCreateWithPriority(&st_hi, cudaStreamNonBlocking, priority_hi);   // 建立高優先權stream
cudaStreamCreateWithPriority(&st_low, cudaStreamNonBlocking, priority_low); // 建立低優先權stream
```
多個 stream 的 kernel 若同時有可執行的工作在 GPU 排程佇列中等待，預設情況下 GPU 會依照一般的輪替或先進先出順序排程。`cudaStreamCreateWithPriority()` 讓程式能明確指定某個 stream 的優先權——高優先權 stream 中已就緒的工作會被優先排入 SM 執行，這在需要「某些延遲敏感的運算（如即時訊號處理、互動式應用）不能被其他背景大量運算的 stream 排擠」的場景中很實用。要注意：優先權只影響「已經可以執行的工作如何被排程」，並不能讓一個尚未滿足相依性的工作提前執行，也不保證搶佔正在執行中的 kernel。

## 二、binaryPartitionCG——依條件動態拆分warp為兩個子群組

```cuda
cg::thread_block cta = cg::this_thread_block();
cg::thread_block_tile<32> tile32 = cg::tiled_partition<32>(cta);   // 先把block切成32執行緒的warp大小群組

auto subTile = cg::binary_partition(tile32, elem & 1);   // 依elem是奇數還是偶數，把warp動態拆成兩個子群組
if (elem & 1) {
  int oddGroupSum = cg::reduce(subTile, elem, cg::plus<int>());   // 奇數成員各自在自己的子群組內做歸約
} else {
  int evenGroupSum = cg::reduce(subTile, elem, cg::plus<int>());  // 偶數成員在另一個子群組內做歸約
}
cg::sync(tile32);
```
延續 [[CUDA125-SMP-0Intro-simpleCooperativeGroups]] 介紹的 Cooperative Groups 概念，`cg::binary_partition()` 是專門處理 **warp 內條件分支（divergence）**的工具：當同一個 warp 內的執行緒因為條件判斷（本例中 `elem & 1`，奇偶數）而走上不同的執行路徑時，`binary_partition()` 能把這個 32 執行緒的群組，依照條件結果動態拆分成兩個互斥的子群組（tile）——讓每個分支各自的執行緒能在自己專屬的子群組內，正確地使用 `cg::reduce()` 等群組集體運算（group collective）來做歸約，而不會因為整個 warp 內同時存在走不同分支的執行緒而得到錯誤結果。這是 warp 分歧本就無法避免時（例如依資料值分類處理），仍能安全使用群組集體運算的標準手法。

## 相關筆記

- 與 0_Introduction 分類中的 Cooperative Groups 相關範例（simpleCooperativeGroups 系列）同屬一組 API 家族的進階應用
- [[CUDA125-SMP-2Concepts-14-reduction]]（warp層級歸約的基礎技巧，本篇binary_partition是在warp發生分歧時仍能正確歸約的延伸手法）
