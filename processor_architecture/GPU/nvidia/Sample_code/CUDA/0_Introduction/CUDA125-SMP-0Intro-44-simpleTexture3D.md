---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleTexture3D
source: cuda-samples-12.5/Samples/0_Introduction/simpleTexture3D/simpleTexture3D_kernel.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範3D紋理(volume texture)的建立與取樣，用cudaMalloc3DArray/cudaMemcpy3D配置三維資料，tex3D做硬體三線性內插取樣
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - Texture3D
  - VolumeRendering
  - cudaArray
---

# 0_Introduction/simpleTexture3D 原始碼解析

> 檔案：`simpleTexture3D_kernel.cu`。是 [[CUDA125-SMP-0Intro-15-simpleTexture]] 的三維延伸——把原本的 2D 紋理取樣（`tex2D`）擴展到 **3D 紋理（volume texture，體積紋理）**：資料不再是平面影像，而是一個三維的體素（voxel）陣列，典型應用場景是醫學影像（CT/MRI 切片堆疊）、科學視覺化（三維密度場）等需要在三維空間中連續取樣的資料。

## 一、cudaMalloc3DArray／cudaMemcpy3D——三維資料的配置與搬移

```cuda
cudaExtent volumeSize = make_cudaExtent(32, 32, 32);          // 三維尺寸：寬/高/深
cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uchar>();
cudaMalloc3DArray(&d_volumeArray, &channelDesc, volumeSize);   // 配置三維cudaArray

cudaMemcpy3DParms copyParams = {0};
copyParams.srcPtr = make_cudaPitchedPtr((void *)h_volume, volumeSize.width * sizeof(uchar),
                                        volumeSize.width, volumeSize.height);
copyParams.dstArray = d_volumeArray;
copyParams.extent = volumeSize;
copyParams.kind = cudaMemcpyHostToDevice;
cudaMemcpy3D(&copyParams);                                     // 三維資料搬移
```
對照 [[CUDA125-SMP-0Intro-15-simpleTexture]] 的二維版本（`cudaMallocArray`/`cudaMemcpy2D`），三維紋理需要用對應的三維版本 API：`cudaExtent` 描述三維尺寸（寬、高、深三個維度），`cudaMalloc3DArray()` 配置三維的 `cudaArray`，`cudaMemcpy3DParms`／`cudaMemcpy3D()` 處理三維資料的搬移（`make_cudaPitchedPtr` 描述來源資料在記憶體中的「間距（pitch）」資訊，因為三維資料常因記憶體對齊考量而不是完全緊密排列）。

## 二、tex3D——三維硬體內插取樣

```cuda
cudaTextureObject_t tex;

__global__ void d_render(uint *d_output, uint imageW, uint imageH, float w, cudaTextureObject_t texObj) {
  float u = x / (float)imageW;
  float v = y / (float)imageH;
  float voxel = tex3D<float>(texObj, u, v, w);    // 三個座標(u,v,w)，w是切片深度
  ...
}
```
`tex3D<float>(texObj, u, v, w)` 是 `tex2D`（見 [[CUDA125-SMP-0Intro-15-simpleTexture]]）的三維版本——多了第三個座標 `w`，用來在「深度」方向上定位。本範例的使用場景是典型的**體積切片視覺化**：固定 `w`（代表目前要觀察的深度切面），讓 `(x, y)` 掃過整張輸出影像的每個像素，依此計算出對應的 `(u, v)` 紋理座標去取樣——調整 `w` 的值就能瀏覽體積資料在不同深度切面的內容，如同在 CT 掃描資料中上下滑動切片。

## 三、texDescr 設定——三線性內插與邊界處理

```cuda
cudaTextureDesc texDescr;
texDescr.normalizedCoords = true;                  // 座標正規化到[0,1]區間
texDescr.filterMode = cudaFilterModeLinear;         // 硬體三線性內插(trilinear interpolation)
texDescr.addressMode[0] = cudaAddressModeWrap;      // 三個維度各自獨立設定邊界處理模式
texDescr.addressMode[1] = cudaAddressModeWrap;
texDescr.addressMode[2] = cudaAddressModeWrap;
texDescr.readMode = cudaReadModeNormalizedFloat;    // 讀出時自動正規化成[0,1]浮點數
```
與 2D 版本的 `cudaTextureDesc` 設定幾乎相同（參見 [[CUDA125-SMP-0Intro-15-simpleTexture]] 的 `filterMode`/`addressMode` 說明），差別只在於 `addressMode` 陣列現在有**三個**元素，分別對應三個維度各自的邊界處理模式（本範例三個維度都設為 `cudaAddressModeWrap` 環繞）。當 `filterMode = cudaFilterModeLinear` 搭配 3D 紋理時，硬體執行的是**三線性內插（trilinear interpolation）**——在 x、y、z 三個維度上各自做線性內插，由硬體紋理取樣單元一次完成，不需要程式手動對周圍 8 個體素做加權平均計算，這是 3D 紋理相較於自行用一般陣列存取、手動實作三線性內插邏輯的最大效能優勢所在。

## 相關筆記

- [[CUDA125-SMP-0Intro-15-simpleTexture]]（2D 紋理基礎：cudaArray、cudaTextureObject_t、filterMode/addressMode 概念）
