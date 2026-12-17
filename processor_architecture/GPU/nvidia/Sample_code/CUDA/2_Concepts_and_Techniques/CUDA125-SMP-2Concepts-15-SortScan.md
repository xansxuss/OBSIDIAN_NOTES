---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/radixSortThrust + scan + sortingNetworks
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/radixSortThrust/, scan/, sortingNetworks/
author: NVIDIA
published:
created: 2026-12-11
description: Thrust排序一行呼叫對照、Hillis-Steele平行前綴和兩階段分治、資料無關的比特尼排序網路，三種排序/掃描基礎建構區塊合觀
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - Sorting
  - PrefixSum
  - BitonicSort
  - Thrust
---

# 2_Concepts_and_Techniques/radixSortThrust + scan + sortingNetworks 原始碼解析

> 這三篇範例合觀，呈現平行運算中「排序（sort）」與「掃描/前綴和（scan）」這兩類最基礎建構區塊（building block）的三種不同實作取徑：借助現成函式庫、手刻經典演算法、以及資料無關的排序網路。

## 一、radixSortThrust——借助 Thrust 一行呼叫完成基數排序

```cpp
thrust::device_vector<T> d_keys;
thrust::sort(d_keys.begin(), d_keys.end());                           // 只排序鍵
thrust::sort_by_key(d_keys.begin(), d_keys.end(), d_values.begin());  // 鍵值配對排序，值跟著鍵一起重排
```
`radixSortThrust` 本身幾乎不含自訂 kernel，而是直接呼叫 Thrust 函式庫的 `sort()`/`sort_by_key()` 完成排序（Thrust 內部依資料型別自動選擇基數排序 radix sort 等高效演算法），範例的重點在於示範**如何正確使用 Thrust 的 host_vector/device_vector 容器與排序介面**，以及用 `thrust::is_sorted()` 驗證排序結果正確性——這與 [[CUDA125-SMP-2Concepts-13-particles]] 筆記中 `sortParticles()` 呼叫 `thrust::sort_by_key()` 是完全相同的函式庫使用模式，差別只在於這裡排序的是一般數值陣列，而非粒子的空間雜湊值。

## 二、scan——Hillis-Steele 平行前綴和，兩階段處理超過單一區塊大小的陣列

```cuda
// 每個執行緒負責的基本步驟(scan1Inclusive)：
for (uint offset = 1; offset < size; offset <<= 1) {
  cg::sync(cta);
  uint t = s_Data[pos] + s_Data[pos - offset];   // 累加「offset距離外」的值，offset每輪倍增
  cg::sync(cta);
  s_Data[pos] = t;
}
```
掃描（scan，又稱前綴和）的平行演算法核心是 **Hillis-Steele 演算法**：第一輪每個元素與距離 1 的元素相加，第二輪與距離 2 的元素相加，第三輪距離 4……依此類推，`log2(n)` 輪後每個位置就累積了它左側所有元素的和。這是一個 `O(n log n)` 總工作量、但只需要 `O(log n)` 輪次（深度）的演算法，特別適合大量執行緒平行處理的場景（犧牲總工作量換取平行深度）。

```cpp
// 處理超過單一區塊大小的陣列，分兩層：
scanExclusiveShared<<<...>>>(...);    // 第一層：每個區塊各自對自己負責的那段資料做掃描
scanExclusiveShared2<<<...>>>(...);   // 第二層：對「各區塊局部和」再做一次掃描，取得跨區塊的偏移量
uniformUpdate<<<...>>>(...);           // 第三層：把跨區塊偏移量加回每個區塊的局部掃描結果，得到最終正確的全域掃描
```
當陣列大小超過單一區塊能處理的範圍時，演算法拆成三個 kernel：區塊內掃描 → 對區塊局部和做掃描（取得每個區塊「前面所有區塊的總和」作為偏移量）→ 把偏移量加回每個區塊內的結果——這與 [[CUDA125-SMP-2Concepts-14-reduction]] 介紹的「區塊局部歸約 → 合併」兩階段模式高度相似，只是掃描需要保留每個中間位置的累積值（而非只要最終總和），因此多了最後一個「廣播偏移量」的步驟。

## 三、sortingNetworks——比特尼排序：資料無關的固定比較序列

```cuda
for (uint size = 2; size < arrayLength; size <<= 1) {
  uint ddd = dir ^ ((threadIdx.x & (size / 2)) != 0);
  for (uint stride = size / 2; stride > 0; stride >>= 1) {
    cg::sync(cta);
    uint pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
    Comparator(s_key[pos + 0], s_val[pos + 0], s_key[pos + stride], s_val[pos + stride], ddd);  // 固定位置的比較-交換
  }
}
```
**比特尼排序（Bitonic Sort）** 與 [[CUDA125-SMP-0Intro-38-mergeSort]] 介紹的合併排序有一個關鍵差異：合併排序的取樣排名（sample rank）步驟需要**依據實際資料內容**動態決定切分點；比特尼排序則完全不看資料內容，每一輪該比較哪兩個位置、比較後該不該交換，全部由位置索引（`pos`、`stride`）與固定的規則（`Comparator` 內部依 `ddd` 決定升冪或降冪）事先決定——這種「比較網路結構與輸入資料完全無關」的特性，稱為**資料無關（data-oblivious）演算法**，特別適合 GPU 這種 SIMD 架構：因為不會因為資料不同而走不同的分支路徑，所有執行緒永遠做完全一致的比較-交換操作序列，沒有任何 warp 分歧的風險。代價是比特尼排序的總比較次數（`O(n log²n)`）比最優排序演算法（`O(n log n)`）要多，用「多做一些固定、可預測的工作」換取「完全沒有分支分歧、高度規律的記憶體存取模式」。

## 四、三篇合觀——排序/掃描的設計哲學光譜

| 範例 | 設計哲學 | 資料相依性 |
|---|---|---|
| radixSortThrust | 善用現成高度最佳化函式庫 | （由Thrust內部決定） |
| scan | 手刻經典平行演算法，分層處理任意大小輸入 | 演算法步驟固定，但掃描結果依資料累積 |
| sortingNetworks | 資料無關的固定比較網路 | 完全不依賴資料內容，SIMD友善 |

## 相關筆記

- [[CUDA125-SMP-2Concepts-13-particles]]（thrust::sort_by_key的另一個實際應用場景）
- [[CUDA125-SMP-2Concepts-14-reduction]]（scan的多階段處理模式與reduction的區塊局部歸約+合併高度相似）
- [[CUDA125-SMP-0Intro-38-mergeSort]]（合併排序的取樣排名技巧，與本篇比特尼排序形成資料相依vs資料無關的對照）
