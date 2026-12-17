---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleSurfaceWrite
source: cuda-samples-12.5/Samples/0_Introduction/simpleSurfaceWrite/simpleSurfaceWrite.cu
author: NVIDIA
published:
created: 2026-12-11
description: 示範Surface物件(cudaSurfaceObject_t)——紋理記憶體的可寫版本，用surf2Dwrite直接寫入cudaArray，取代一般需透過host端cudaMemcpyToArray的間接路徑
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - SurfaceMemory
  - cudaSurfaceObject
  - cudaArray
---

# 0_Introduction/simpleSurfaceWrite 原始碼解析

> 檔案：`simpleSurfaceWrite.cu`。到目前為止介紹過的紋理（[[CUDA125-SMP-0Intro-15-simpleTexture]]、[[CUDA125-SMP-0Intro-44-simpleTexture3D]]、[[CUDA125-SMP-0Intro-45-simpleCubemapTexture]]）都是**唯讀**的——kernel 只能從 `cudaArray` 讀取資料，若要把資料放進 `cudaArray`，只能透過 host 端呼叫 `cudaMemcpyToArray()` 等搬移函式。本範例示範 **Surface（表面）記憶體**——它與紋理共用同一種底層儲存結構 `cudaArray`，但額外提供**裝置端可直接寫入**的能力，讓 kernel 本身就能把運算結果寫進 `cudaArray`，不需要繞道 host 端。

## 一、配置支援寫入的 cudaArray——cudaArraySurfaceLoadStore 旗標

```cuda
cudaArray *cuArray;
cudaMallocArray(&cuArray, &channelDesc, width, height,
               cudaArraySurfaceLoadStore);    // ← 關鍵旗標：允許裝置端讀寫
```
一般 `cudaMallocArray()`（如 [[CUDA125-SMP-0Intro-15-simpleTexture]] 的用法）配置出的 `cudaArray` 預設只能被 host 端搬移函式存取、或被唯讀紋理取樣；本範例多傳入 `cudaArraySurfaceLoadStore` 這個旗標，明確要求這塊 `cudaArray` 要支援裝置端的**載入（load）與儲存（store）**操作，才能作為 Surface 物件的底層儲存。

## 二、cudaSurfaceObject_t 與 surf2Dwrite——裝置端直接寫入

```cuda
cudaSurfaceObject_t outputSurface;
cudaResourceDesc surfRes;
surfRes.resType = cudaResourceTypeArray;
surfRes.res.array.array = cuArray;
cudaCreateSurfaceObject(&outputSurface, &surfRes);   // 注意：surface沒有texDescr這類取樣設定

__global__ void surfaceWriteKernel(float *gIData, int width, int height, cudaSurfaceObject_t outputSurface) {
  unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
  surf2Dwrite(gIData[y * width + x], outputSurface, x * 4, y, cudaBoundaryModeTrap);
}
```
`cudaCreateSurfaceObject()` 建立 Surface 物件的流程比建立紋理物件簡單——只需要 `cudaResourceDesc`（指定底層是哪個 `cudaArray`），**不需要** `cudaTextureDesc` 那些控制內插/邊界/正規化座標的取樣設定，因為 Surface 存取是**精確定址**（不內插、不正規化座標），語意上更接近一般陣列的隨機存取，而非紋理那種「連續座標、可能內插」的取樣。`surf2Dwrite(value, surfObj, x_bytes, y, boundaryMode)` 把 `value` 直接寫入 Surface 底層 `cudaArray` 的 `(x_bytes, y)` 位置——注意 x 座標的單位是**位元組**而非元素個數（本範例每個元素是 4 bytes 的 `float`，所以寫入位址要乘以 4），這是 Surface 讀寫函式與一般陣列索引語意不同、容易出錯的地方。`cudaBoundaryModeTrap` 指定「若座標超出陣列邊界，觸發裝置端錯誤」（其他模式還包括忽略越界寫入、或夾止到邊界內）。

## 三、寫入與讀取的職責分工——Surface 寫入、Texture 讀取

```cuda
// 先用surf2Dwrite把資料寫進cuArray：
surfaceWriteKernel<<<dimGrid, dimBlock>>>(dData, width, height, outputSurface);

// 再用一般tex2D把同一個cuArray的內容讀出、做旋轉變換：
gOData[y * width + x] = tex2D<float>(tex, tu, tv);
```
本範例的完整流程是：先用 `surfaceWriteKernel`（Surface 寫入）把 global memory 中的資料搬進 `cuArray`，再用另一個獨立的 kernel（`transformKernel`）透過**一般紋理物件**（`tex2D`，唯讀、可內插）讀取同一塊 `cuArray` 內容去做影像旋轉變換——同一塊 `cudaArray` 底層儲存，分別透過 Surface 介面（寫入）與 Texture 介面（讀取、取樣）存取，各自發揮所長：寫入資料不需要內插、用 Surface 直接精確定址最合適；後續讀取要做旋轉這種非整數座標的取樣，則交給 Texture 的硬體內插能力。這與 host 端原本（程式註解中 `#if 1`/`#else` 保留的對照寫法）用 `cudaMemcpyToArray()` 從 host 端把資料搬進 `cuArray` 的傳統做法相比，展示了「把原本需要 host 端介入的資料準備步驟，改為完全在裝置端用 kernel 完成」的優勢——例如資料本身就是由前一個 kernel 計算產生，不需要先搬回 host 再搬回裝置。

## 相關筆記

- [[CUDA125-SMP-0Intro-15-simpleTexture]]（唯讀紋理的 cudaArray 配置與 tex2D 取樣，兩者對照顯示 Surface 是紋理的可寫互補）
