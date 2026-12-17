---
title: CUDA Samples 12.5 範例解析 - 5_Domain_Specific/dwtHaar1D + fastWalshTransform + convolutionFFT2D + dxtc + NV12toBGRandResize
source: cuda-samples-12.5/Samples/5_Domain_Specific/dwtHaar1D/, fastWalshTransform/, convolutionFFT2D/, dxtc/, NV12toBGRandResize/
author: NVIDIA
published:
created: 2026-12-11
description: Haar小波分解、快速Walsh-Hadamard變換、FFT做大核心2D卷積、DXT紋理壓縮、NV12轉BGR平面格式與縮放(TensorRT推論前處理)
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/5_Domain_Specific
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - WaveletTransform
  - WalshHadamardTransform
  - FFTConvolution
  - DXTCompression
  - NV12
  - VideoPreprocessing
---

# 5_Domain_Specific/訊號變換與編解碼 系列範例解析

## 一、dwtHaar1D——離散Haar小波分解

```cuda
__global__ void dwtHaar1D(float *id, float *od, float *approx_final, ...) {
  // 對輸入訊號的相鄰兩兩元素，計算「平均值(近似係數,approximation)」與「差值(細節係數,detail)」
  // 這一層的平均值輸出，會成為下一層遞迴分解的輸入
}
```
Haar 小波是最簡單的一種小波基底——離散小波轉換（DWT）把訊號分解成「近似（approximation，低頻，捕捉訊號的整體趨勢）」與「細節（detail，高頻，捕捉訊號的局部變化）」兩部分，Haar 小波的分解公式特別簡單：每兩個相鄰取樣點的**和（正規化後為平均）**是近似係數，**差**是細節係數。這個分解可以遞迴地對近似係數繼續再分解，形成多層級的小波樹，是訊號壓縮（去除高頻細節但保留低頻近似，達到有損壓縮）、去噪等應用的基礎工具。

## 二、fastWalshTransform——快速Walsh-Hadamard變換

```cuda
__global__ void fwtBatch1Kernel(float *d_Output, float *d_Input, int log2N) { /* 區塊內用共享記憶體完成小規模的蝶形運算 */ }
__global__ void fwtBatch2Kernel(float *d_Output, float *d_Input, int stride) { /* 跨區塊的蝶形運算，處理較大跨距的資料交換 */ }
__global__ void modulateKernel(float *d_A, float *d_B, int N);   // 逐點相乘，用於頻域卷積（類似FFT卷積定理的Walsh-Hadamard版本）
```
Walsh-Hadamard 變換是另一種正交變換，與 FFT 類似但基底函數只有 `+1`／`-1` 兩種值（而非 FFT 的複數正弦/餘弦），因此計算中完全不需要乘法運算（只需要加減法），在某些特定應用（如展頻通訊、某些影像/訊號的快速近似濾波）中比 FFT 更有效率。本範例展示的「蝶形運算（butterfly）」結構——`fwtBatch1Kernel` 處理區塊內部（跨距較小）的蝶形運算階段，`fwtBatch2Kernel` 處理需要跨區塊資料交換（跨距較大）的蝶形運算階段——這種「先處理區塊內小跨距、再處理跨區塊大跨距」的分階段策略，與 FFT 演算法本身的蝶形結構，以及 [[CUDA125-SMP-2Concepts-15-SortScan]] 中 scan 演算法處理超過一個區塊資料量時的分階段手法，屬於同一種演算法設計思路的不同應用。

## 三、convolutionFFT2D——用FFT高效處理大核心尺寸的2D卷積

```cpp
padKernel(d_PaddedKernel, d_Kernel, fftH, fftW, kernelH, kernelW, ...);          // 把卷積核心補零(zero-padding)到與FFT轉換大小一致
padDataClampToBorder(d_PaddedData, d_Data, fftH, fftW, dataH, dataW, ...);        // 同樣把輸入資料補零/延伸邊界
// ...cufftExecR2C()把補零後的資料與核心都轉到頻域，逐點複數相乘，再cufftExecC2R()轉回空間域...
```
延續 [[CUDA125-SMP-4Libraries-05-CUFFTFamily]] 介紹的「頻域卷積」核心概念，本範例專門聚焦展示這個技巧在**卷積核心尺寸非常大**時的實際價值——對照 [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] 中直接在空間域滑動視窗計算卷積的做法，當濾波核心很小（如 3×3、5×5）時空間域方法通常更快，但當核心尺寸變得很大（例如大範圍的模糊效果、某些影像修復演算法需要的大範圍濾波器），空間域方法的計算量會隨核心尺寸平方成長，而頻域方法的 `O(n log n)` 複雜度優勢就會變得非常明顯。`padKernel()`／`padDataClampToBorder()` 這類前處理函式負責把資料與核心都補零到與 FFT 轉換大小匹配的尺寸，並處理邊界情況（`ClampToBorder` 複製邊緣值延伸），這是把頻域卷積技巧應用到實際影像濾波（而非單純訊號卷積）時需要額外處理的細節。

## 四、dxtc——GPU平行化DXT紋理壓縮

```cuda
__global__ void compress(const uint *permutations, const uint *image, ...) {
  // 每個4x4像素區塊，從預先計算好的多種「候選調色盤排列組合」中，挑選出讓壓縮失真最小的一種
}
```
DXT（也稱 S3TC）是圖形學中常見的紋理壓縮格式——把每個 4×4 像素區塊壓縮編碼成極小的位元組數（透過只儲存兩個「端點顏色」加上每個像素對這兩色的插值權重索引），大幅降低紋理在顯示記憶體中的佔用空間與頻寬需求。尋找「最佳的兩個端點顏色」原本是一個計算密集的最佳化問題（需要嘗試評估多種候選組合，找出失真最小的一種）——本範例把這個原本在 CPU 上需要耗費大量時間的壓縮演算法平行化到 GPU 上，**每個 4×4 區塊交給一個獨立的執行緒（或執行緒群組）處理**，區塊之間完全獨立不需要通訊，是典型的影像壓縮類「尷尬並行」問題，範例本身也示範了比對 GPU 平行版本與 CPU 序列版本之間數量級的效能差距。

## 五、NV12toBGRandResize——視訊解碼後處理：色彩格式轉換與縮放

```cuda
__global__ static void resizeNV12BatchKernel(cudaTextureObject_t texSrcLuma, ...);         // 先縮放NV12（保持原格式），縮放完才轉BGR
__global__ static void nv12ToBGRplanarBatchKernel(const uint8_t *pNv12, float *pBgr, ...);  // 先轉BGR，再縮放到目標解析度
```
**NV12** 是 NVIDIA 硬體視訊解碼器（dGPU 與 Jetson/Tegra 皆然）的標準輸出色彩格式（Y 平面 + 交錯的 UV 平面，4:2:0 色度抽樣）；而深度學習推論框架（如 TensorRT）通常需要的輸入格式是 **BGR 平面（BGR planar）**，且解析度往往與解碼輸出不同（模型訓練時指定的輸入尺寸）。本範例提供這個「解碼輸出 → 推論輸入」轉換銜接步驟的參考實作，並比較兩種處理順序：**先轉換色彩格式再縮放** vs **先縮放再轉換色彩格式**——兩者在計算量與影像品質上各有權衡（例如「先縮放再轉換」只需要處理一次插值運算，但插值後再做色彩轉換，色度通道的精確度可能受到縮放步驟的影響），是建構影片推論前處理管線（video inference pipeline）時的典型效能/品質取捨示範，也直接呼應本系列中 DeepStream／TensorRT 相關筆記提到的硬體解碼到推論銜接流程。

## 相關筆記

- [[CUDA125-SMP-4Libraries-05-CUFFTFamily]]（cuFFT頻域卷積三步驟基礎，本篇convolutionFFT2D是其在大核心尺寸2D卷積場景的具體應用延伸）
- [[CUDA125-SMP-2Concepts-15-SortScan]]（Hillis-Steele掃描的分階段處理手法，與本篇fastWalshTransform的蝶形運算分階段策略同屬一類演算法設計思路）
