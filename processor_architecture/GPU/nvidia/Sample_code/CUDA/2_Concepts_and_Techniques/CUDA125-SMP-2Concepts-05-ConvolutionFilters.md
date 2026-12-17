---
title: CUDA Samples 12.5 範例解析 - 2_Concepts_and_Techniques/boxFilter + convolutionSeparable + convolutionTexture
source: cuda-samples-12.5/Samples/2_Concepts_and_Techniques/boxFilter/, convolutionSeparable/, convolutionTexture/
author: NVIDIA
published:
created: 2026-12-11
description: 三種影像濾波最佳化策略合觀，滑動窗口遞增/遞減、可分離卷積+shared memory halo、紋理記憶體+常數記憶體組合
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/2_Concepts_and_Techniques
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - ImageProcessing
  - Convolution
  - SharedMemory
  - ConstantMemory
---

# 2_Concepts_and_Techniques/boxFilter + convolutionSeparable + convolutionTexture 原始碼解析

> 這三篇範例都在做「影像濾波」，但示範了三種彼此獨立、也可疊加使用的最佳化思路。合併整理便於對照三者的設計取捨。

## 一、boxFilter——用滑動窗口把 O(r) 降為 O(1)

```cuda
__global__ void d_boxfilter_x_tex(float *od, int w, int h, int r, cudaTextureObject_t tex) {
  float t = 0.0f;
  for (int x = -r; x <= r; x++) { t += tex2D<float>(tex, x, y); }   // 第一個像素：真的加總2r+1個樣本
  od[y * w] = t * scale;
  for (int x = 1; x < w; x++) {
    t += tex2D<float>(tex, x + r, y);      // 窗口右邊新進入一個樣本：加
    t -= tex2D<float>(tex, x - r - 1, y);  // 窗口左邊離開一個樣本：減
    od[y * w + x] = t * scale;
  }
}
```
Box Filter（盒狀濾波，所有核心權重相等）的特性，讓它能用一種特殊的**滑動窗口（sliding window）累加/遞減**技巧：只有第一個輸出像素需要真的把窗口內 `2r+1` 個樣本全部加總，之後每移動一步，只需要「加上新進入窗口的那個樣本、減去剛離開窗口的那個樣本」，整個濾波的計算複雜度從原本「每像素 O(半徑r)」降為「每像素 O(1)」——半徑越大，這個技巧的效益越明顯。這個技巧**只對盒狀濾波（所有權重相等）有效**，因為前後兩個部分和之間的關係剛好能用一次加一次減來維持；若是一般的加權卷積（如高斯核），就不能這樣簡化，這就是下兩篇範例要處理的情境。

## 二、convolutionSeparable——分離卷積 + shared memory 處理 halo（暈邊）

```cuda
__constant__ float c_Kernel[KERNEL_LENGTH];   // 卷積核心係數放進常數記憶體

__global__ void convolutionRowsKernel(float *d_Dst, float *d_Src, int imageW, int imageH, int pitch) {
  __shared__ float s_Data[ROWS_BLOCKDIM_Y][(ROWS_RESULT_STEPS + 2 * ROWS_HALO_STEPS) * ROWS_BLOCKDIM_X];
  // 把本區塊「含左右暈邊(halo)」範圍的資料，從global memory載入shared memory...
  __syncthreads();
  for (int i = ROWS_HALO_STEPS; i < ROWS_HALO_STEPS + ROWS_RESULT_STEPS; i++) {
    float sum = 0;
    for (int j = -KERNEL_RADIUS; j <= KERNEL_RADIUS; j++) {
      sum += c_Kernel[KERNEL_RADIUS - j] * s_Data[threadIdx.y][threadIdx.x + i * ROWS_BLOCKDIM_X + j];
    }
    d_Dst[i * ROWS_BLOCKDIM_X] = sum;
  }
}
```
一般 2D 卷積（如高斯模糊）的計算量是 `O(核心寬度 × 核心高度)` 每像素，但若核心可以**分離（separable）**成「一個橫向一維核心」乘上「一個縱向一維核心」的外積（高斯核即屬此類），就能拆成兩次一維卷積（`convolutionRowsKernel` + `convolutionColumnsKernel`），計算量降為 `O(核心寬度 + 核心高度)`。本篇進一步用兩項記憶體層級最佳化：**卷積核心係數放進 `__constant__` 常數記憶體**（所有執行緒同時讀取相同係數，常數快取能高效廣播）；**原始影像資料先搬進 shared memory，且搬入範圍故意比區塊實際輸出範圍多出兩側的「暈邊（halo）」**（`ROWS_HALO_STEPS`），確保區塊邊界的執行緒做卷積時，所需的左右鄰居像素也已經在 shared memory 中，不需要再去查詢 global memory 或擔心跨區塊邊界的資料相依。

## 三、convolutionTexture——紋理記憶體的硬體邊界處理，省去 halo 手動管理

```cuda
__constant__ float c_Kernel[KERNEL_LENGTH];   // 同樣用常數記憶體存放核心係數

__global__ void convolutionRowsKernel(float *d_Dst, int imageW, int imageH, cudaTextureObject_t texSrc) {
  float sum = 0;
  for (int k = -KERNEL_RADIUS; k <= KERNEL_RADIUS; k++) {
    sum += tex2D<float>(texSrc, x + (float)k, y) * c_Kernel[KERNEL_RADIUS - k];   // 直接用紋理取樣，不需要shared memory
  }
}
```
這篇做的是與 `convolutionSeparable` 完全相同的可分離卷積演算法，但改用 **Texture Object（`cudaTextureObject_t`）** 直接讀取來源影像，不手動管理 shared memory 與 halo——因為紋理硬體本身就內建邊界處理（clamp/wrap/mirror，見 [[CUDA125-SMP-0Intro-15-simpleTexture]]）與快取機制，鄰近像素的讀取天生就能受益於紋理快取的局部性，省去程式設計者手動搬運 halo 資料的複雜度。這是「開發者手動管理 shared memory」與「依賴硬體紋理快取/邊界處理」兩種達成相同最佳化效果的不同路徑，實際效能高低依場景（核心大小、影像尺寸、記憶體存取模式）而定，沒有絕對優劣。

## 四、三篇合觀——影像濾波最佳化的完整工具箱

| 範例 | 利用的特性 | 技巧 | 適用場景限制 |
|---|---|---|---|
| boxFilter | 盒狀濾波權重相等 | 滑動窗口加減法 | 僅限盒狀（均值）濾波 |
| convolutionSeparable | 核心可分離 | 兩次一維卷積 + shared memory halo | 僅限可分離核心（如高斯核） |
| convolutionTexture | 紋理硬體快取/邊界 | Texture Object 讀取取代手動 shared memory | 任何核心，但需權衡紋理快取命中率 |

三種技巧的適用條件各不相同，也可以視情況疊加使用（例如：先用分離卷積降低理論運算量，再用紋理記憶體簡化實作並受益於硬體快取）——這正是 CUDA 影像處理程式在記憶體頻寬受限時，常見的多層次最佳化疊加思路。

## 相關筆記

- [[CUDA125-SMP-0Intro-05-matrixMul]]（shared memory tiling 分塊運算的基礎手法，本系列convolutionSeparable的halo處理是其延伸應用）
- [[CUDA125-SMP-0Intro-15-simpleTexture]]（Texture Object API與硬體邊界處理機制的完整說明）
- [[CUDA125-SMP-0Intro-25-simpleAttributes]]（另一種記憶體層級最佳化：L2快取常駐，與本系列常數記憶體/紋理快取同屬「善用硬體快取層級」主題）
