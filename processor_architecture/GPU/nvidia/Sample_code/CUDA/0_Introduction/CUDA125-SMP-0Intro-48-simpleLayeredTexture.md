---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleLayeredTexture
source: cuda-samples-12.5/Samples/0_Introduction/simpleLayeredTexture/simpleLayeredTexture.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範Layered Texture(紋理陣列)，用cudaArrayLayered旗標配置多層獨立2D紋理，tex2DLayered以layer索引選取指定層，各層彼此獨立不內插
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - LayeredTexture
  - TextureArray
  - cudaArray
---

# 0_Introduction/simpleLayeredTexture 原始碼解析

> 檔案：`simpleLayeredTexture.cu`。示範 **Layered Texture（分層紋理 / 紋理陣列，texture array）**——把多張**獨立、互不相干**的 2D 紋理（本範例 5 層）打包在同一個 `cudaArray` 中，取樣時多提供一個整數 `layer` 索引指定要存取哪一層。與 [[CUDA125-SMP-0Intro-44-simpleTexture3D]] 的 3D 體積紋理容易混淆——兩者底層都用三維的 `cudaExtent` 配置，差別在於**語意**：3D 紋理假設各切片間資料**連續、可在深度方向做內插**（像一塊實心的體積），Layered Texture 則假設各層是**彼此獨立、不應互相內插**的一疊資料（例如多個不同的靜態影像、或陣列紋理用於陣列化繪製），只能透過整數 `layer` 索引精確選取某一層，不能在層與層之間做內插。

## 一、cudaArrayLayered——配置多層紋理陣列

```cuda
cudaMalloc3DArray(&cu_3darray, &channelDesc,
                  make_cudaExtent(width, height, num_layers),   // num_layers=5
                  cudaArrayLayered);                              // ← 關鍵旗標：標記為分層陣列
```
與 [[CUDA125-SMP-0Intro-45-simpleCubemapTexture]] 的 `cudaArrayCubemap` 旗標類似，`cudaArrayLayered` 是另一個傳給 `cudaMalloc3DArray()` 的旗標，告知 CUDA 這份三維陣列的第三維是**獨立的層**而非連續的體積切片或固定六面的立方體——這會影響硬體取樣時對第三維座標的解讀方式（連續內插 vs 離散索引選層 vs 固定六面定向）。

## 二、tex2DLayered——額外指定 layer 索引的取樣

```cuda
__global__ void transformKernel(float *g_odata, int width, int height, int layer, cudaTextureObject_t tex) {
  ...
  float u = x / (float)width;
  float v = y / (float)height;
  g_odata[layer * width * height + y * width + x] = -tex2DLayered<float>(tex, u, v, layer) + layer;
}
```
`tex2DLayered<float>(tex, u, v, layer)` 相較一般 `tex2D<float>(tex, u, v)`（見 [[CUDA125-SMP-0Intro-15-simpleTexture]]），多了第三個參數 `layer`——這是一個**整數索引**（不像 `u`/`v` 是正規化浮點座標、可以內插），精確指定要從哪一層讀取資料；`u`/`v` 兩個座標在該指定層內部仍然正常支援 2D 的雙線性內插（若 `filterMode = cudaFilterModeLinear`），但 `layer` 本身是離散選擇，不會跨層內插。

## 三、每層各自啟動一次 Kernel

```cpp
for (unsigned int layer = 0; layer < num_layers; layer++)
  transformKernel<<<dimGrid, dimBlock, 0>>>(d_data, width, height, layer, tex);
```
Host 端用一個迴圈，對每一層各自啟動一次 `transformKernel`（傳入不同的 `layer` 值）——這呼應範例原始註解所述的設計意圖：**每一層對應一個獨立的 kernel 呼叫**，各自平行處理自己負責的那一層資料，彼此沒有相依關係。這種「同一份 kernel 程式碼，透過參數指定要處理資料的哪個子集、重複啟動多次」的模式，與 [[CUDA125-SMP-0Intro-04-simpleStreams]] 中把任務拆分到多個 stream 平行處理的思路相似，差別在於這裡的「子集」劃分邊界剛好對應紋理陣列的層。

## 四、與 Cubemap／3D 紋理的統一理解

Layered Texture、Cubemap、3D 體積紋理三者底層都共用 `cudaMalloc3DArray()` 搭配一個三維 `cudaExtent`，差異完全體現在傳入的旗標（`cudaArrayLayered`／`cudaArrayCubemap`／不傳旗標即為一般 3D 體積紋理）與對應的取樣函式（`tex2DLayered`／`texCubemap`／`tex3D`）——這三篇筆記合觀，能清楚看出 CUDA 紋理硬體如何用同一套底層配置 API，依語意需求衍生出三種截然不同的第三維解讀方式：連續內插的體積、離散索引的層疊、固定方向定址的六面立方體。

## 相關筆記

- [[CUDA125-SMP-0Intro-44-simpleTexture3D]]（3D 體積紋理：第三維連續內插對照）
- [[CUDA125-SMP-0Intro-45-simpleCubemapTexture]]（Cubemap：第三維固定六面方向定址對照）
- [[CUDA125-SMP-0Intro-15-simpleTexture]]（tex2D 基礎取樣）
