---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/eigenvalues
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/eigenvalues/bisect_util.cu, bisect_small.cu, bisect_large.cu
author: NVIDIA
published:
created: 2026-12-11
description: 對稱三對角矩陣特徵值的平行二分搜尋法，用Sturm序列(優化版高斯消去)計數小於x的特徵值個數，每個區間獨立收斂
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - LinearAlgebra
  - Eigenvalues
  - BisectionMethod
---

# 2_Concepts_and_Techniques/eigenvalues 原始碼解析

> 檔案：`bisect_util.cu`（核心演算法）＋ `bisect_small.cu`/`bisect_large.cu`（依矩陣大小切換的兩種策略）。本範例計算**對稱三對角矩陣（symmetric tridiagonal matrix）**的全部特徵值——這類矩陣在很多線性代數問題中是中間產物（一般對稱矩陣可先用 Householder 轉換化為三對角形式，再求其特徵值），本範例示範如何用**二分搜尋法（bisection）** 搭配 **Sturm 序列計數**在 GPU 上平行求解。

## 一、Sturm 序列計數——用優化版高斯消去數出「小於x的特徵值個數」

```cuda
__device__ inline unsigned int computeNumSmallerEigenvals(
    float *g_d, float *g_s, const unsigned int n, const float x, ...) {
  float delta = 1.0f;
  unsigned int count = 0;
  for (unsigned int k = 0; k < n; ++k) {
    delta = s_d[k] - x - (s_s[k] * s_s[k]) / delta;   // 遞迴計算Sturm序列
    count += (delta < 0) ? 1 : 0;                        // 符號變化次數 = 小於x的特徵值個數
  }
  return count;
}
```
這是整個演算法的數學核心：給定一個數值 `x`，這個函式能在 `O(n)` 時間內算出矩陣中**有幾個特徵值小於 `x`**，而不需要真的把這些特徵值算出來。原理是三對角矩陣 `(A - xI)` 做 LDLᵀ 分解時產生的這個遞迴式（`delta`），其序列中負值的個數恰好等於矩陣小於 `x` 的特徵值個數（Sturm 序列定理）——這個性質正是二分搜尋法可行的關鍵：只要能快速數出「小於某個猜測值的特徵值個數」，就能像一般二分搜尋一樣，不斷縮小每個特徵值所在的區間。

## 二、每個特徵值對應一個獨立收斂的搜尋區間——天生適合平行化

```cuda
void storeInterval(unsigned int addr, float *s_left, float *s_right, ..., float left, float right, ...) {
  float t0 = abs(right - left);
  float t1 = max(abs(left), abs(right)) * precision;
  if (t0 <= max(MIN_ABS_INTERVAL, t1)) {
    // 區間已收斂到足夠精確：取中點作為該特徵值的最終答案
    float lambda = computeMidpoint(left, right);
    s_left[addr] = lambda; s_right[addr] = lambda;
  } else {
    // 尚未收斂：保留目前的[left, right]邊界，下一輪繼續二分
    s_left[addr] = left; s_right[addr] = right;
  }
}
```
演算法先用 Gerschgorin 定理（`gerschgorin.cpp`）估計出涵蓋所有特徵值的初始大區間，再利用 Sturm 序列計數把大區間切分出「每個特徵值各自獨立的小區間」——這一步切分完成後，**每個特徵值的二分搜尋過程彼此完全獨立**：第 i 個特徵值只在自己的 `[left_i, right_i]` 區間內反覆二分收斂，不需要與其他特徵值的搜尋互相協調。這種「天生可分解成大量獨立子問題」的問題結構，正是本演算法能有效平行化的根本原因——每個執行緒（或執行緒群組）負責一個特徵值區間，各自獨立反覆呼叫 `computeNumSmallerEigenvals()` 收斂，彼此互不干擾。

## 三、小矩陣 vs 大矩陣的策略切換——bisect_small vs bisect_large

```cpp
// bisect_small.cu：矩陣夠小，一個區塊內的shared memory就能放下整個矩陣與全部中間區間
bisectKernel<<<blocks, threads>>>(input.g_a, input.g_b, mat_size, ...);

// bisect_large.cu：矩陣較大，拆成多階段kernel，依「目前有多少區間尚未收斂」動態切換不同kernel
bisectKernelLarge<<<blocks, threads>>>(...);               // 第一階段：粗略切分區間
bisectKernelLarge_OneIntervals<<<grid_onei, threads_onei>>>(...);   // 每個區塊剛好對應一個待收斂區間
bisectKernelLarge_MultIntervals<<<grid_mult, threads_mult>>>(...);  // 一個區塊內仍有多個區間需要繼續切分
```
矩陣較小時，整個三對角矩陣與所有中間搜尋區間都能一次放進單一區塊的 shared memory，用單一 kernel 搞定；矩陣較大時，則依「目前每個區塊內還剩幾個未收斷的區間」動態切換不同的 kernel——當某個區塊內的工作量已經收斂到只剩一個區間時，改用 `bisectKernelLarge_OneIntervals`（讓該區塊內的所有執行緒合作加速這單一區間的收斂），仍有多個區間待處理則用 `bisectKernelLarge_MultIntervals`（一個區塊同時處理多個獨立區間）——這是一種依工作負載動態調整平行策略的實用設計，確保在演算法執行末期（大多數區間已收斂、剩下少數「難搞」的區間）仍能有效利用 GPU 資源，而非讓大部分執行緒閒置。

## 相關筆記

- [[CUDA125-SMP-0Intro-38-mergeSort]]（另一種「先切分出獨立子問題再平行處理」的演算法設計思路，與本篇的區間切分策略精神一致）
- [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]]（本篇computeNumSmallerEigenvals內部使用cg::thread_block與cg::sync做區塊內同步）
