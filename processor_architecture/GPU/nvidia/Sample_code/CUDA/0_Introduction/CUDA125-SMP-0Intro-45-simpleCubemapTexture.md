---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleCubemapTexture
source: cuda-samples-12.5/Samples/0_Introduction/simpleCubemapTexture/simpleCubemapTexture.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範Cubemap立方體貼圖紋理，用cudaArrayCubemap旗標配置6面陣列，texCubemap以3D方向向量(非uv座標)取樣對應面
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - CubemapTexture
  - cudaArray
---

# 0_Introduction/simpleCubemapTexture 原始碼解析

> 檔案：`simpleCubemapTexture.cu`。示範 **Cubemap（立方體貼圖）紋理**——由 6 張正方形影像（分別對應 +X/-X/+Y/-Y/+Z/-Z 六個面）組成、環繞包覆一個立方體內部空間的特殊紋理格式，常用於環境貼圖（environment mapping，模擬物體表面反射周遭環境）、天空盒（skybox）等 3D 圖學場景。與 [[CUDA125-SMP-0Intro-44-simpleTexture3D]] 的三維體積紋理不同：3D texture 取樣一個實心的三維資料場，Cubemap 則是用一個**三維方向向量**從立方體中心射出，決定要取樣六面中的哪一面、哪個位置。

## 一、cudaArrayCubemap——配置六面紋理陣列

```cuda
cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
cudaArray *cu_3darray;
cudaMalloc3DArray(&cu_3darray, &channelDesc,
                  make_cudaExtent(width, width, num_faces),   // num_faces固定為6
                  cudaArrayCubemap);                           // ← 關鍵旗標：標記這是cubemap格式
```
雖然底層一樣呼叫 [[CUDA125-SMP-0Intro-44-simpleTexture3D]] 介紹過的 `cudaMalloc3DArray()`，但多傳入 `cudaArrayCubemap` 這個旗標——這告訴 CUDA 執行期「這份三維陣列的第三維（深度方向）不是一般的體積切片，而是六個獨立的立方體面」，底層硬體與取樣邏輯會因此採用不同的定址與內插規則（特別是面與面交界處的無縫內插，見下）。`make_cudaExtent(width, width, num_faces)` 中 `num_faces` 固定為 6，對應六個面；資料搬移同樣透過 `cudaMemcpy3D()` 把 6 張正方形影像依序填入。

## 二、texCubemap——用三維方向向量取樣，而非 uv 座標

```cuda
__global__ void transformKernel(float *g_odata, int width, cudaTextureObject_t tex) {
  ...
  for (unsigned int face = 0; face < 6; face++) {
    // 依face決定(cx,cy,cz)方向向量，例如 face==0（+X面）時：
    if (face == 0) { cx = 1; cy = -v; cz = -u; }
    ...
    g_odata[face * width * width + y * width + x] = -texCubemap<float>(tex, cx, cy, cz);
  }
}
```
`texCubemap<float>(tex, cx, cy, cz)` 接收的不是一般紋理的二維 `(u, v)` 座標，而是一個**三維方向向量** `(cx, cy, cz)`——硬體會先判斷這個向量主要指向立方體的哪一面（看哪個分量的絕對值最大），再用另外兩個分量換算出該面內部的二維座標去取樣。這正是 Cubemap 最主要的應用情境：給定一個三維方向（例如反射光線的方向、攝影機視線方向），直接查出對應環境貼圖上的顏色，不需要程式自行判斷該用六張貼圖中的哪一張、也不需要手動計算該面內的二維座標——這些轉換全部由硬體紋理取樣單元內建完成。本範例反向操作：對每個輸出像素 `(x, y)`，刻意構造出對應到六個面的六組方向向量，逐面取樣驗證資料的正確性。

## 三、無縫過濾（seamless filtering）——面與面交界處的內插

Cubemap 紋理一個常見的視覺問題是：當取樣點落在某個面的邊緣附近，靠近兩個相鄰面的交界，若只對「目前判定的那一面」做內插，邊界處會出現可見的接縫（seam）。CUDA 的 Cubemap 紋理支援（在 `filterMode = cudaFilterModeLinear` 搭配 Cubemap 陣列時）由硬體自動處理跨越面邊界的無縫內插，取樣結果會自然地混合相鄰兩面邊緣的資料，不需要程式設計者手動處理這個邊緣情況——這是 Cubemap 作為一個**獨立紋理型別**存在的意義：讓硬體理解「這六張貼圖是拼成一個封閉立方體」這件事，而不是把六張圖當成六張互不相干的獨立紋理各自處理。

## 相關筆記

- [[CUDA125-SMP-0Intro-44-simpleTexture3D]]（cudaMalloc3DArray／cudaMemcpy3D 基礎用法，體積紋理 vs 立方體貼圖的用途對照）
- [[CUDA125-SMP-0Intro-15-simpleTexture]]（2D 紋理的 filterMode/addressMode 基礎概念）
