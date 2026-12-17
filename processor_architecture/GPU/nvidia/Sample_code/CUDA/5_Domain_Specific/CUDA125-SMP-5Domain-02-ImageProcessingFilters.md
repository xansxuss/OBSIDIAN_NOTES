---
title: CUDA Samples 12.5 範例解析 - 5_Domain_Specific/bicubicTexture + bilateralFilter + recursiveGaussian + SobelFilter + stereoDisparity + HSOpticalFlow
source: cuda-samples-12.5/Samples/5_Domain_Specific/bicubicTexture/, bilateralFilter/, recursiveGaussian/, SobelFilter/, stereoDisparity/, HSOpticalFlow/
author: NVIDIA
published:
created: 2026-12-11
description: 紋理硬體雙三次插值、保邊緣雙邊濾波、Deriche遞迴高斯模糊(濾波寬度無關執行時間)、Sobel邊緣偵測、SIMD SAD立體視差、Horn-Schunck光流變分PDE求解
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/5_Domain_Specific
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - BicubicInterpolation
  - BilateralFilter
  - RecursiveGaussian
  - SobelFilter
  - StereoDisparity
  - OpticalFlow
---

# 5_Domain_Specific/影像濾波與電腦視覺 系列範例解析（一）

## 一、bicubicTexture——利用紋理硬體雙線性插值組合出雙三次插值

```cuda
__device__ T cubicFilter(float x, T c0, T c1, T c2, T c3) { /* 一維三次B-spline加權組合 */ }
__device__ R tex2DBicubic(const cudaTextureObject_t tex, float x, float y) {
  // 用16個鄰近像素(4x4)，先在x方向做4次一維三次濾波，再對這4個結果在y方向做一次三次濾波——可分離性再現
  return cubicFilter<R>(fy, cubicFilter<R>(fx, tex2D<R>(tex, px-1, py-1), ...), ...);
}
```
雙三次（Bicubic）插值比紋理硬體原生支援的雙線性插值品質更好（能產生更平滑的縮放結果），但需要取樣 4×4=16 個鄰近像素並加權組合，若每個像素都手動計算會相對昂貴。本範例利用 `tex2D<R>()` 紋理取樣本身（硬體自動完成的雙線性插值）作為建構區塊，把雙三次插值分解成「先在 x 方向做 4 次一維三次插值，再對這 4 個中間結果在 y 方向做一次一維三次插值」——這正是 [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] 介紹過的**可分離性（separability）**技巧在影像插值領域的重現：把一個二維問題拆解成兩次一維問題處理。

## 二、bilateralFilter——結合空間距離與色彩距離的保邊緣平滑濾波

```cuda
__device__ float euclideanLen(float4 a, float4 b, float d) {
  // 計算兩像素顏色值之間的歐式距離，除以d做正規化（這就是「色彩距離」）
}
__global__ void d_bilateral_filter(uint *od, int w, int h, float e_d, int r, ...) {
  // 每個輸出像素的權重 = 空間高斯權重(鄰居離中心像素多遠) × 色彩高斯權重(鄰居顏色與中心像素顏色差多少)
  factor = gaussian_space_weight * euclideanLen(curPix, center, e_d);
}
```
一般的高斯模糊只考慮像素之間的**空間距離**（離中心像素越遠權重越低），這會導致影像邊緣（顏色劇烈變化處）也被模糊掉。雙邊濾波（Bilateral Filter）額外引入**色彩距離**這個維度——`euclideanLen()` 計算鄰居像素與中心像素的顏色差異，顏色差異越大（代表很可能跨越了物件邊緣），即使空間上很近，權重也會被大幅降低。這種「空間+色彩」雙重加權機制，讓濾波器能在平滑掉雜訊的同時保留影像中的邊緣銳利度，是影像降噪領域的經典技術，常用於攝影後製的降噪與美肌等應用。

## 三、recursiveGaussian——用遞迴濾波器實作執行時間與濾波寬度無關的高斯模糊

```cpp
const float nsigma = sigma < 0.1f ? 0.1f : sigma, alpha = 1.695f / nsigma,
            ema = exp(-alpha), ema2 = exp(-2 * alpha), b1 = -2 * ema, b2 = ema2;
// 依sigma(模糊強度)計算出一組固定數量的濾波係數(a0,a1,a2,a3,b1,b2)
// 之後用這組係數做「因果(causal)」與「反因果(anti-causal)」兩次遞迴濾波並相加
```
一般的高斯模糊直接實作，計算量會隨著濾波核心（kernel）的寬度線性增加（核心越寬，每個輸出像素需要加權平均的鄰居越多）。**Deriche 遞迴方法**透過數學上把高斯函數近似成一組固定階數的遞迴濾波器係數（`a0,a1,a2,a3,b1,b2`，數量與 `sigma` 無關，只跟濾波器的「階數」有關），不論要模糊多寬的範圍，計算量維持固定——這對於需要處理大範圍模糊（例如景深效果中大光圈的強烈模糊）的應用特別有優勢，因為傳統方法在這種情境下計算量會隨核心寬度增長到難以負荷。

## 四、SobelFilter——經典邊緣偵測濾波器

```cuda
__device__ unsigned char ComputeSobel(unsigned char ul, unsigned char um, unsigned char ur, ...) {
  // Sobel運算子：用兩個3x3的梯度核心(水平、垂直方向)分別卷積，再合併成邊緣強度
}
__global__ void SobelShared(uchar4 *pSobelOriginal, ...) { /* 用共享記憶體快取影像區塊，降低重複的全域記憶體讀取 */ }
```
Sobel 邊緣偵測是影像處理中最基礎的邊緣偵測運算元之一——透過在水平與垂直兩個方向分別做 3×3 的卷積（近似計算影像的梯度），再合併兩個方向的梯度強度得出邊緣強度圖。本範例用共享記憶體（shared memory）快取每個區塊負責處理的影像區域，降低相鄰輸出像素存取重疊輸入資料時重複讀取全域記憶體的次數——這是 [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] 中 `convolutionSeparable` 介紹的 halo 快取技巧，在這個更簡單的固定 3×3 核心場景的應用。

## 五、stereoDisparity——用SIMD SAD指令計算立體視差圖

```cuda
__global__ void stereoDisparityKernel(unsigned int *g_img0, unsigned int *g_img1, ...) {
  // 對左右兩張影像的每個候選視差值，計算一個小區塊內SAD(Sum of Absolute Difference，絕對差值總和)
  // 用__vabsdiff4這類SIMD intrinsic一次處理4個像素的絕對差值計算，加速SAD運算本身
}
```
立體視差（Stereo Disparity）估計：給定一對從不同視角拍攝的左右影像（如雙眼視覺或雙鏡頭相機），計算同一個場景點在左右影像中的位置偏移量（視差），視差大小與該點到相機的距離成反比，是立體視覺重建深度資訊的基礎。本範例用 SAD（絕對差值總和）作為相似度量測：對每個候選視差值，比較左右影像對應區塊的像素差異總和，差異最小的視差即為最佳匹配。`__vabsdiff4` 這類 **SIMD（Single Instruction Multiple Data）intrinsic** 指令，讓單一指令能同時對 4 個打包在一個 32-bit 整數中的 8-bit 像素值計算絕對差值，是這類逐像素比較密集運算常用的底層加速技巧（需要 Compute Capability 2.0 以上支援）。

## 六、HSOpticalFlow——Horn-Schunck光流法，變分PDE的疊代求解

```cpp
// nSolverIters: Jacobi疊代次數
ComputeDerivatives(pI0[currentLevel], d_tmp, pW[currentLevel], ...);   // 計算影像對x、y、時間的偏導數
SolveForUpdate(d_du0, d_dv0, d_Ix, d_Iy, d_Iz, pW[currentLevel], ...);  // 用Jacobi疊代法求解線性方程組，得出光流場的更新量
```
光流（Optical Flow）估計：推算影像序列中每個像素的運動向量場（這個像素下一幀往哪個方向移動了多少）。Horn-Schunck 方法把這個問題表述為一個**變分問題**——建立一個同時考慮「資料項（光流場要讓影像亮度守恆方程盡量成立）」與「平滑項（相鄰像素的光流向量應該相近）」的能量泛函，對這個泛函取變分後得到一組**偏微分方程（PDE）**，再用疊代法（本範例用 Jacobi 疊代）數值求解這組方程。本範例也採用**金字塔（多解析度層級，`currentLevel`）**策略：先在低解析度影像上求解大範圍的運動，再逐步提升解析度細化結果——這是處理大幅度運動光流估計的標準做法（避免在單一解析度下，大位移超出演算法的收斂範圍）。本範例同時示範如何用紋理記憶體（texture）加速這類 PDE 求解過程中大量的影像梯度取樣運算。

## 相關筆記

- [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]]（可分離性、紋理快取、shared memory halo等濾波最佳化技巧的基礎，本篇bicubicTexture/SobelFilter是其延伸應用）
- [[CUDA125-SMP-2Concepts-08-eigenvalues]]（Jacobi疊代/區間相關的數值方法基礎，HSOpticalFlow的PDE疊代求解同屬數值方法範疇）
