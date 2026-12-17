---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/MC_EstimatePi(Inline)P/Q + MC_SingleAsianOptionP
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/MC_EstimatePiP/, MC_EstimatePiQ/, MC_EstimatePiInlineP/, MC_EstimatePiInlineQ/, MC_SingleAsianOptionP/
author: NVIDIA
published:
created: 2026-12-11
description: 五個CURAND函式庫Monte Carlo範例合觀，P/Q(偽隨機vs準隨機)與Batch/Inline(批次產生vs裝置端即時產生)兩個正交維度，以及金融選擇權定價的延伸應用
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CURAND
  - MonteCarlo
  - RandomNumberGeneration
---

# 2_Concepts_and_Techniques/MC_EstimatePiP + MC_EstimatePiQ + MC_EstimatePiInlineP + MC_EstimatePiInlineQ + MC_SingleAsianOptionP 原始碼解析

> 這五篇範例全部使用 **CURAND**（NVIDIA 官方隨機數產生函式庫）進行蒙地卡羅模擬，核心演算法相同（用亂數點估算圓周率 π，或估算選擇權價格），差異在於隨機數的「類型」與「產生方式」。合併整理，呈現 CURAND 使用方式的完整矩陣。

## 一、核心演算法——用亂數點落在單位圓內的比例估算 π

```cuda
__global__ void computeValue(unsigned int *const results, curandState *const rngStates, const unsigned int numSims) {
  unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
  curandState localState = rngStates[tid];
  unsigned int pointsInside = 0;
  for (unsigned int i = tid; i < numSims; i += step) {
    Real x, y;
    getPoint(x, y, localState);           // 產生一對[0,1)均勻分布亂數座標
    if (x*x + y*y < 1) pointsInside++;    // 判斟是否落在單位四分之一圓內
  }
  pointsInside = reduce_sum(pointsInside, cta);   // 區塊內歸約加總
  if (threadIdx.x == 0) results[bid] = pointsInside;
}
```
數學原理：單位正方形內隨機灑點，落在四分之一圓內的點數比例，期望值收斂於 `π/4`——模擬的點數越多，估算越精確。這個 kernel 本身與隨機數的「產生方式」完全解耦，只依賴 `getPoint()` 這個介面取得下一組亂數座標，這正是本系列能把「演算法」與「隨機數來源」拆成兩個正交維度分別變化的關鍵設計。

## 二、第一個正交維度：P（偽隨機）vs Q（準隨機）

```cpp
// P系列（MC_EstimatePiP）：偽隨機數產生器(Pseudo-Random Number Generator)
curandCreateGenerator(&prng, CURAND_RNG_PSEUDO_DEFAULT);

// Q系列（MC_EstimatePiQ）：準隨機數產生器(Quasi-Random Number Generator, Sobol序列)
curandCreateGenerator(&qrng, CURAND_RNG_QUASI_SOBOL32);   // 或SOBOL64(雙精度)
curandSetQuasiRandomGeneratorDimensions(qrng, 2);          // 設定Sobol序列維度數(本例為2維：x,y)
```
**偽隨機數（PRNG）** 是一般印象中的「亂數」——數值序列統計上接近均勻分布但彼此獨立，適合大多數通用模擬。**準隨機數（QRNG，本例用 Sobol 序列）** 則刻意讓點在空間中分布得更「均勻填滿」（低差異序列，low-discrepancy sequence），避免偽隨機數可能出現的局部聚集或空隙——對於像本例這種「填滿空間、估算面積比例」的蒙地卡羅積分問題，Sobol 序列通常能用更少的取樣點就達到相同精度，這是準隨機數在數值積分領域的經典優勢。

## 三、第二個正交維度：Batch（批次產生）vs Inline（裝置端即時產生）

```cpp
// Batch系列（MC_EstimatePiP/Q）：host端呼叫CURAND Host API，先一次性產生全部亂數到裝置記憶體緩衝區
curandGenerateUniform(prng, (float *)d_points, 2 * m_numSims);   // 一次產生全部亂數
// ...之後才啟動獨立的歸約kernel，讀取這塊緩衝區統計圓內點數

// Inline系列（MC_EstimatePiInlineP/Q）：裝置端直接用CURAND Device API即時產生
__global__ void initRNG(curandState *const rngStates, const unsigned int seed) {
  curand_init(seed, tid, 0, &rngStates[tid]);    // 每個執行緒各自初始化一份亂數產生器狀態
}
// computeValue kernel內部：
curand_uniform(&state);    // 直接在kernel內呼叫，當場產生下一個亂數並立即使用，不需要額外的大緩衝區
```
**Batch 模式** 使用 CURAND 的 **Host API**（`curandCreateGenerator`/`curandGenerateUniform`）：由 CPU 呼叫，驅動 GPU 一次產生一整批亂數到裝置記憶體，產生與消耗（統計點數）是兩個分開的步驟/kernel。**Inline 模式** 則使用 CURAND 的 **Device API**（`curand_init`/`curand_uniform`，定義在 `<curand_kernel.h>`）：每個執行緒持有自己的一份 `curandState`，在同一個 kernel 內部「隨用隨生」，產生與消耗合併在同一次 kernel 呼叫中完成，省去了儲存整批亂數所需的大型中間緩衝區——當模擬點數非常龐大時，Inline 模式能大幅降低記憶體用量與頻寬需求。

## 四、完整 2×2 矩陣——四篇範例的定位

| | Batch（Host API） | Inline（Device API） |
|---|---|---|
| **P（偽隨機）** | MC_EstimatePiP | MC_EstimatePiInlineP |
| **Q（準隨機/Sobol）** | MC_EstimatePiQ | MC_EstimatePiInlineQ |

四篇範例完整覆蓋了 CURAND 函式庫「隨機數類型」與「產生方式」兩個正交維度的所有組合——選擇哪一種組合，取決於應用場景對統計性質（PRNG通用性 vs QRNG低差異填滿）與記憶體/效能取捨（Batch簡單直觀 vs Inline省記憶體）的不同需求。

## 五、延伸應用：MC_SingleAsianOptionP——蒙地卡羅方法的金融定價實戰

```cuda
__device__ inline float getPathStep(float &drift, float &diffusion, curandState &state) {
  return expf(drift + diffusion * curand_normal(&state));   // 注意：用curand_normal()產生常態分布亂數，而非均勻分布
}

__global__ void generatePaths(Real *const paths, curandState *const rngStates, ...) {
  // 模擬股價隨機游走路徑(幾何布朗運動)，逐步演化
}

__global__ void computeValue(Real *const values, const Real *const paths, ...) {
  Real payoff = avg - option->strike;                        // Asian Option的payoff基於路徑平均價，而非單一到期價
  if (option->type == AsianOption<Real>::Put) payoff = -payoff;
  payoff = max(static_cast<Real>(0), payoff);                 // 選擇權的payoff不會是負值
  sumPayoffs += payoff;
}
```
這篇把同一套「Inline Device API 產生亂數」的技巧，從估算 π 換成實際的金融應用——**亞式選擇權（Asian Option）定價**：模擬股價依幾何布朗運動（Geometric Brownian Motion）隨機游走的多條完整路徑（而非估算π只需要單一亂數點），每條路徑用 `curand_normal()`（注意是**常態分布**，而非均勻分布 `curand_uniform()`）逐步演化價格，最後取路徑平均價計算選擇權的 payoff（收益），大量路徑模擬後取平均即為選擇權的蒙地卡羅估計價格。這證實了 CURAND 的 Inline Device API 技巧具有通用性——不論是簡單的點估算還是複雜的多步驟路徑模擬，核心「每執行緒持有一份 RNG 狀態、在 kernel 內部即時產生亂數」的模式完全相同。

## 相關筆記

- [[CUDA125-SMP-0Intro-11-simpleCooperativeGroups]]（本系列reduce_sum使用的Cooperative Groups區塊內歸約技巧）
- [[CUDA125-SMP-0Intro-17-simpleOccupancy]]（cudaFuncGetAttributes查詢kernel資源用量，本系列也用來動態決定block size上限）
