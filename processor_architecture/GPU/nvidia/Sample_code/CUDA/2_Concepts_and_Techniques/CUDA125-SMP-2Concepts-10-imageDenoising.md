---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/imageDenoising
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/imageDenoising/imageDenoising_knn_kernel.cuh, imageDenoising_nlm_kernel.cuh, imageDenoising_nlm2_kernel.cuh
author: NVIDIA
published:
created: 2026-12-11
description: KNN與NLM兩種適應性影像去噪演算法對照，NLM2進一步用shared memory快取重疊的鄰域區塊大幅加速NLM
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ImageDenoising
  - NLM
  - SharedMemory
---

# 2_Concepts_and_Techniques/imageDenoising 原始碼解析

> 檔案：`imageDenoising_knn_kernel.cuh`（KNN演算法）＋ `imageDenoising_nlm_kernel.cuh`（NLM演算法）＋ `imageDenoising_nlm2_kernel.cuh`（NLM的shared memory加速版）。本範例示範兩種**適應性影像去噪（adaptive denoising）**演算法——「適應性」指的是濾波權重不是固定的，而是依據每個像素與鄰居像素之間的「色彩距離」動態計算，距離越近權重越高，這樣能在去除雜訊的同時盡量保留影像邊緣細節。

## 一、KNN（K-Nearest Neighbors）——依色彩距離加權平均

```cuda
__global__ void KNN(TColor *dst, int imageW, int imageH, float Noise, float lerpC) {
  for (float i = -KNN_WINDOW_RADIUS; i <= KNN_WINDOW_RADIUS; i++)
    for (float j = -KNN_WINDOW_RADIUS; j <= KNN_WINDOW_RADIUS; j++) {
      // distanceIJ：中心像素與視窗內(i,j)像素的色彩距離
      float weightIJ = __expf(-(distanceIJ * Noise + (i * i + j * j) * INV_KNN_WINDOW_AREA));
      clr.x += clrIJ.x * weightIJ;   // 色彩距離越近，權重越高，貢獻越大
      sumWeights += weightIJ;
    }
  // 正規化：除以權重總和
}
```
KNN 在一個固定大小的視窗內，對每個鄰居像素計算**色彩距離 + 幾何距離**的綜合權重（用高斯函式 `__expf(-距離)` 轉換，距離越近權重指數衰減得越慢），再用這些權重對鄰居像素顏色做加權平均——色彩越接近中心像素的鄰居，對去噪結果的貢獻越大，色彩差異大的鄰居（可能是邊緣或雜訊）則被自動壓低權重，達到保留邊緣的去噪效果。

## 二、NLM（Non-Local Means）——用鄰域相似度取代單點色彩距離

```cuda
__global__ void NLM(TColor *dst, int imageW, int imageH, float Noise, float lerpC) {
  for (/* 視窗內每個候選像素(i,j) */) {
    float weightIJ = 0;
    for (/* 候選像素周圍的小鄰域(m,n) */) {
      weightIJ += vecLen(tex2D<float4>(texImage, x + j + m, y + i + n), tex2D<float4>(texImage, x + m, y + n));
      // 比較的不是單一像素的色彩，而是「以候選像素為中心的一小塊鄰域」與「以中心像素為中心的一小塊鄰域」的相似度
    }
    weightIJ = __expf(-(weightIJ * Noise + (i * i + j * j) * INV_NLM_WINDOW_AREA));
  }
}
```
NLM 與 KNN 的關鍵差異：KNN 只比較單一像素對單一像素的色彩距離，NLM 則比較**兩個小塊鄰域（patch）之間的整體相似度**（兩層迴圈：外層遍歷視窗內的候選像素，內層再對每個候選像素周圍的一小塊區域做逐點比較並加總距離）。這種「用鄰域區塊的整體相似度」取代「單點色彩距離」的做法，在統計上更穩健——即使單一像素因雜訊而色彩失真，只要它周圍的整體紋理結構與目標區域相似，仍能被正確識別為相似區域，因此 NLM 通常能得到比 KNN 更乾淨的去噪結果，但代價是運算量多了一層巢狀迴圈（视窗大小的平方量級 vs KNN的視窗大小）。

## 三、NLM2——shared memory 加速，利用鄰近執行緒重疊的資料存取範圍

```cuda
__global__ void NLM2(TColor *dst, int imageW, int imageH, float Noise, float lerpC) {
  __shared__ float fWeights[BLOCKDIM_X * BLOCKDIM_Y];
  // 同一區塊內相鄰的執行緒，要比較的候選鄰域與中心鄰域有大量重疊
  // 把重疊部分的中間計算結果快取進shared memory，避免每個執行緒各自重複讀取/計算相同資料
}
```
`NLM` 的雙層迴圈結構中，**同一區塊內相鄰的執行緒**（對應影像中相鄰的像素）所需要存取與比較的鄰域範圍其實有大量重疊——`NLM2` 利用這個觀察，把部分中間計算結果（如 `fWeights`）快取進 shared memory，讓區塊內的執行緒能共享、重複利用這些已經算過的部分結果，避免大量重複的 global memory 存取與重複運算。README 中特別提到這是「大幅加速版（massively speeded up variation）」，這個最佳化思路與 [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] 中 `convolutionSeparable` 用 shared memory 搬入含 halo 暈邊的資料、讓區塊內執行緒共享鄰近資料存取是完全相同的設計哲學——都是利用「相鄰執行緒的資料存取範圍高度重疊」這個特性，把重複的 global memory 存取轉換成一次性的 shared memory 快取。

## 相關筆記

- [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]]（convolutionSeparable 的 shared memory halo 快取思路，與本篇NLM2的最佳化手法同源）
- [[CUDA125-SMP-0Intro-15-simpleTexture]]（本系列使用的 Texture Object API 與 tex2D 取樣）
