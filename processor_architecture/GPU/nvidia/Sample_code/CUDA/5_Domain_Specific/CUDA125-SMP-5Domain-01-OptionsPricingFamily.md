---
title: CUDA Samples 12.5 範例解析 - 5_Domain_Specific/BlackScholes + binomialOptions + quasirandomGenerator + SobolQRNG + MonteCarloMultiGPU（含各自nvrtc變體）
source: cuda-samples-12.5/Samples/5_Domain_Specific/BlackScholes/, binomialOptions/, quasirandomGenerator/, SobolQRNG/, MonteCarloMultiGPU/（及nvrtc變體）
author: NVIDIA
published:
created: 2026-12-11
description: 金融選擇權定價三種方法——Black-Scholes解析公式、二項式模型樹狀遞推、蒙地卡羅多GPU模擬，搭配Niederreiter/Sobol準隨機序列生成器
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/5_Domain_Specific
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - OptionsPricing
  - BlackScholes
  - BinomialModel
  - MonteCarlo
  - QuasirandomNumbers
---

# 5_Domain_Specific/選擇權定價與準隨機數生成 系列範例解析

> 這組範例圍繞金融領域中「歐式選擇權定價」這個經典問題，展示三種不同數學方法（解析公式、樹狀模型、蒙地卡羅模擬）各自的 GPU 平行化實作，以及支撐蒙地卡羅法的準隨機數生成器。多個範例都有對應的 `_nvrtc` 版本，示範同樣的計算改用 [[CUDA125-SMP-0Intro-12-NVRTC]] 執行期編譯完成。

## 一、BlackScholes——解析公式，每個選擇權一個獨立執行緒

```cuda
__device__ inline float cndGPU(float d) {
  // 計算累積常態分佈函數（CND），Black-Scholes公式的核心組成部分
}
__launch_bounds__(128) __global__ void BlackScholesGPU(float2 *d_CallResult, ...) {
  // 每個執行緒獨立計算一個選擇權的買權/賣權價格，直接代入Black-Scholes解析公式
  CNDD1 = cndGPU(d1);
  CNDD2 = cndGPU(d2);
}
```
Black-Scholes 模型提供了歐式選擇權價格的**封閉解析公式**——不需要疊代或樹狀展開，直接代入標的物價格、履約價、到期時間、無風險利率、波動率等參數，透過公式（內含累積常態分佈函數 `cndGPU`）就能算出理論公平價格。由於每個選擇權的定價計算完全獨立、不需要任何執行緒間溝通，是「尷尬並行（embarrassingly parallel）」問題的典型代表——每個執行緒處理一個獨立的選擇權，整個 kernel 幾乎沒有同步或資料交換開銷，GPU 平行化效益極為直接。

## 二、binomialOptions——二項式樹狀模型，每個選擇權一個區塊內部遞推

```cuda
__global__ void binomialOptionsKernel() {
  // 每個區塊負責一個選擇權，在區塊內部用shared memory建構並反向遞推整棵二項式價格樹
  __syncthreads();   // 每一層樹的計算都需要與上一層同步，因為下一層的值依賴上一層相鄰節點
}
```
二項式模型把選擇權到期前的時間切成許多小區間，每個區間假設標的物價格只會「上漲」或「下跌」兩種可能，建構出一棵price樹；選擇權價格則透過從樹的末端（到期時的payoff）向樹根**反向遞推**求得。與 Black-Scholes 不同，這個演算法本質上帶有**序列相依性**（每一層的計算依賴上一層的結果）——但不同選擇權之間彼此獨立，因此平行化策略是：**每個 GPU 區塊負責一個獨立的選擇權**，在區塊內部用共享記憶體儲存樹的當前層，用 `__syncthreads()` 確保整層都算完才能進到下一層的反向遞推——這是「區塊間完全平行、區塊內部序列遞推」的典型平行化模式，與本系列許多「每個區塊處理一個獨立子問題」的範例（如 [[CUDA125-SMP-2Concepts-08-eigenvalues]] 的區間二分搜尋）一脈相承。

## 三、quasirandomGenerator + SobolQRNG——支撐蒙地卡羅法的準隨機序列生成器

```cuda
// quasirandomGenerator: Niederreiter序列
static __global__ void quasirandomGeneratorKernel(float *d_Output, unsigned int *d_Input, unsigned int N);
__device__ inline float MoroInvCNDgpu(unsigned int x) { /* 把均勻分布的準隨機數，透過反函數轉換成常態分布 */ }

// SobolQRNG: Sobol序列
__global__ void sobolGPU_kernel(unsigned n_vectors, unsigned n_dimensions, unsigned *d_directions, float *d_output) {
  __shared__ unsigned int v[n_directions];   // 把該維度的「方向數」(用來遞推Sobol序列的常數表)快取到共享記憶體
  cg::sync(cta);
  // 每個執行緒依序計算屬於自己的一段Sobol序列
}
```
這兩篇延續 [[CUDA125-SMP-2Concepts-04-MonteCarlo]]／[[CUDA125-SMP-4Libraries-06-nvJPEG_RandomNumbers_Misc]] 中介紹的「準隨機數（quasirandom）」概念，各自實作一種具體的低差異序列生成演算法：**Niederreiter 序列**與 **Sobol 序列**是兩種歷史上常見的準隨機序列建構方法，各自有不同的數學建構方式（Niederreiter 基於有限體上的多項式理論，Sobol 基於一組稱為「方向數（direction numbers）」的預先計算常數搭配位元運算遞推）。`quasirandomGenerator` 進一步示範 `MoroInvCNDgpu()`——反常態分佈函數（Inverse Cumulative Normal Distribution），把原本均勻分佈在 `[0,1)` 的準隨機數，轉換成常態分佈的隨機數，這是蒙地卡羅法模擬金融資產價格路徑（通常假設對數常態分佈）時的必要前處理步驟。`SobolQRNG` 用共享記憶體快取每個維度專屬的「方向數」表，讓同一個 block 內的所有執行緒都能快速存取這組常數來遞推屬於自己的序列片段。

## 四、MonteCarloMultiGPU——蒙地卡羅法的多GPU平行與單CPU執行緒管理多卡

```cpp
cudaSetDevice(plan[i].device);   // 單一CPU執行緒依序切換要操作的GPU裝置
// ...在每張GPU上個別啟動蒙地卡羅模擬kernel，各自計算一部分的選擇權模擬路徑...
```
蒙地卡羅法透過模擬大量隨機的標的物價格路徑，統計這些路徑下選擇權的平均 payoff（折現後）來估計選擇權價格——這種方法不需要像二項式模型那樣假設簡化的價格變動模式，能處理更複雜的選擇權結構，但需要模擬的路徑數量通常很龐大，計算量遠大於前兩種方法，因此是最需要多 GPU 平行擴展的場景。本範例示範 CUDA 4.0 引入的能力：單一 CPU 執行緒能透過反覆呼叫 `cudaSetDevice()` 依序切換操作目標，依序對系統中**所有可用的 GPU**各自分派一部分模擬工作——不需要像傳統多 GPU 程式設計那樣，為每張卡各自建立一個獨立的 CPU 執行緒來管理，大幅簡化多 GPU 應用程式的程式碼結構。

## 相關筆記

- [[CUDA125-SMP-2Concepts-04-MonteCarlo]]（CURAND Host/Device API與P/Q兩種隨機數生成器的基礎介紹，本篇的quasirandomGenerator/SobolQRNG是具體演算法的獨立手寫實作，MonteCarloMultiGPU則是其多GPU擴展）
- [[CUDA125-SMP-2Concepts-08-eigenvalues]]（區間切分、每個區塊處理獨立子問題的平行化模式，binomialOptions的每區塊一棵樹遞推是同一模式在金融領域的應用）
