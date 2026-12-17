---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/dct8x8
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/dct8x8/dct8x8_kernel1.cuh, dct8x8_kernel2.cuh
author: NVIDIA
published:
created: 2026-12-11
description: JPEG標準8x8區塊離散餘弦轉換(DCT)的兩種GPU實作對照，矩陣乘法定義法vs分離式快速蝴蝶演算法
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - DCT
  - JPEG
  - ImageProcessing
---

# 2_Concepts_and_Techniques/dct8x8 原始碼解析

> 檔案：`dct8x8_kernel1.cuh`（定義法：矩陣乘法）＋ `dct8x8_kernel2.cuh`（分離式快速演算法）。離散餘弦轉換（DCT, Discrete Cosine Transform）是 **JPEG 影像壓縮標準**的核心數學運算——把一塊 8×8 像素區塊從空間域轉換到頻率域，讓後續的量化/壓縮能針對人眼不敏感的高頻成分做更粗略的量化。本範例示範同一個數學運算的兩種 GPU 實作策略，呈現「依定義直接實作」與「利用數學結構簡化運算」的經典取捨。

## 一、kernel1——依照數學定義：D · A · Dᵀ 兩次矩陣乘法

```cuda
__constant__ float DCTv8matrix[] = { /* 8x8的DCT基底矩陣係數，預先算好存進常數記憶體 */ };

__global__ void CUDAkernel1DCT(float *Dst, int ImgWidth, ...) {
  // 第一步：計算 DCTv8matrixT * A（A為輸入的8x8像素區塊）
  for (...) {
    CurBlockLocal2[...] += DCTv8matrix[DCTv8matrixIndex] * CurBlockLocal1[CurBlockLocal1Index];
  }
  // 第二步：計算 (DCTv8matrixT * A) * DCTv8matrix
  for (...) {
    CurBlockLocal1[...] += CurBlockLocal2[CurBlockLocal2Index] * DCTv8matrix[DCTv8matrixIndex];
  }
}
```
2D DCT 的數學定義就是一個 8×8 矩陣乘法三明治：`輸出 = DCT基底矩陣的轉置 × 輸入區塊 × DCT基底矩陣`。`kernel1` 完全照著這個定義實作——先做一次 8×8 矩陣乘法得到中間結果，再做第二次矩陣乘法得到最終輸出。每個執行緒負責輸出區塊中的一個元素，計算量與矩陣乘法的複雜度一致（每個輸出元素需要 8 次乘加）。這個版本程式碼直觀、容易理解與驗證正確性，是學習 DCT 演算法時最直接的切入點。

## 二、kernel2——利用 DCT 的可分離結構：一維蝴蝶演算法

```cuda
__device__ void CUDAsubroutineInplaceDCTvector(float *Vect0, int Step) {
  // 利用DCT係數的對稱性，把8點DCT用加減法(蝴蝶運算)拆解成更少的乘法次數，
  // 類似FFT的蝴蝶演算法結構，而非直接矩陣乘法
}

__global__ void CUDAkernel2DCT(float *dst, float *src, int ImgStride) {
  // 先對每一列做一維DCT(呼叫CUDAsubroutineInplaceDCTvector)
  // 再對每一行做一維DCT
  // 兩次一維轉換的組合，數學上等價於kernel1的二維矩陣乘法，但運算量更低
}
```
`kernel2` 利用了 DCT 係數矩陣本身具備的對稱性（與快速傅立葉轉換 FFT 的蝴蝶演算法同源的數學結構），把原本需要矩陣乘法的運算，改寫成一系列加減法與較少次數乘法組成的「蝴蝶（butterfly）」運算序列——這與 [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] 筆記介紹的「可分離卷積（separable convolution）」是完全相同的數學思路：把一個二維運算拆解成兩次一維運算（先對每一列做一維DCT，再對每一行做一維DCT），而這裡更進一步利用 DCT 本身的對稱性，讓單次一維 DCT 本身的計算量也降到最低。

## 三、兩種版本的取捨——正確性驗證基準 vs 效能最佳化版本

範例程式刻意保留了兩種實作，而非只留下效能較好的版本，這背後有教學上的用意：`kernel1`（矩陣乘法版）的程式邏輯直接對應 DCT 的數學定義，容易驗證正確性，也容易讓讀者理解「DCT 本質上在做什麼」；`kernel2`（蝴蝶演算法版）則是效能導向的工程最佳化，程式碼複雜度較高，但實際生產環境中（如視訊編碼器）正是採用這類經過大量代數化簡的快速演算法。這組對照與 [[CUDA125-SMP-0Intro-38-mergeSort]] 中「先理解樸素/序列演算法，再看平行/最佳化演算法如何利用問題結構簡化運算」的教學脈絡一致。

## 相關筆記

- [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]]（convolutionSeparable 筆記介紹的「可分離性」簡化思路，與本篇kernel2的蝴蝶演算法同源）
- [[CUDA125-SMP-0Intro-05-matrixMul]]（kernel1矩陣乘法實作所依賴的基礎矩陣乘法概念）
