---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simpleTexture
source: cuda-samples-12.5/Samples/0_Introduction/simpleTexture/simpleTexture.cu
author: NVIDIA
published:
created: 2026-12-11
description: Texture Object API入門，用cudaArray+cudaTextureObject_t實作圖片旋轉，示範normalized座標、雙線性內插與邊界wrap模式
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - TextureMemory
  - cudaTextureObject
  - ImageProcessing
---

# 0_Introduction/simpleTexture 原始碼解析

> 檔案：`simpleTexture.cu`。示範 **Texture Object API**（CUDA 5.0 起取代舊式 texture reference 的現代寫法）最基礎的用法——讀入一張 PGM 灰階圖片，用 texture 座標旋轉的方式對圖片做旋轉變換，核心教學重點是 texture 記憶體提供的**硬體加速雙線性內插（bilinear interpolation）**與**邊界處理模式**，這些是直接用一般陣列存取無法免費取得的能力。

## 一、建立 CUDA Array——texture 的底層資料容器

```cuda
cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
cudaArray *cuArray;
cudaMallocArray(&cuArray, &channelDesc, width, height);
cudaMemcpyToArray(cuArray, 0, 0, hData, size, cudaMemcpyHostToDevice);
```
Texture 資料通常儲存在 **`cudaArray`** 這種特殊的不透明記憶體容器中（而非一般 `cudaMalloc` 配置的線性記憶體），`cudaArray` 內部使用對 2D/3D 區域性存取最佳化的記憶體佈局（類似空間填充曲線的分塊排列），讓相鄰像素的 texture 讀取能更有效利用快取。`cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat)` 描述每個元素的格式——這裡宣告為「單一 32-bit 浮點數通道」（後三個 0 代表 G/B/A 通道未使用，若是 RGBA 彩色圖則四個都會填入 bit 數）。資料先用一般 `cudaMemcpyToArray` 從主機搬進這塊 CUDA Array。

## 二、Texture Object 的兩個描述結構——資源描述 + 存取方式描述

```cuda
cudaResourceDesc texRes;
texRes.resType = cudaResourceTypeArray;
texRes.res.array.array = cuArray;          // 這個texture object讀取的「資料來源」

cudaTextureDesc texDescr;
texDescr.normalizedCoords = true;           // 座標用[0,1]正規化表示，而非原始像素索引
texDescr.filterMode = cudaFilterModeLinear; // 雙線性內插（非最近鄰）
texDescr.addressMode[0] = cudaAddressModeWrap;  // u方向邊界：環繞（wrap-around）
texDescr.addressMode[1] = cudaAddressModeWrap;  // v方向邊界：環繞
texDescr.readMode = cudaReadModeElementType;    // 讀出型別與儲存型別一致，不做正規化轉換

cudaCreateTextureObject(&tex, &texRes, &texDescr, NULL);
```
`cudaResourceDesc` 描述「這個 texture object 要讀取哪一份資料」（這裡指向剛才建立的 `cuArray`）；`cudaTextureDesc` 描述「存取這份資料時要套用哪些硬體特性」——這是 texture 記憶體相較一般記憶體讀取最大的價值所在：
- **`normalizedCoords = true`**：座標範圍變成與圖片實際尺寸無關的 `[0, 1]`，方便做縮放/旋轉等座標變換而不必關心原始解析度。
- **`filterMode = cudaFilterModeLinear`**：當計算出的座標落在兩個像素之間（例如旋轉後的非整數座標）時，硬體**自動**用雙線性內插計算出介於相鄰像素之間的平滑值——這個內插運算由 texture 取樣單元（texture fetch unit）直接用硬體完成，不需要額外撰寫任何內插程式碼，也幾乎不增加額外延遲。
- **`addressMode = cudaAddressModeWrap`**：當座標超出 `[0,1]` 範圍時（旋轉後有些取樣點可能落在圖片外），自動從對側環繞取值（類似紋理貼圖重複平鋪的效果）；其他可選模式還有 `cudaAddressModeClamp`（鉗制在邊界值）、`cudaAddressModeMirror`（鏡射）、`cudaAddressModeBorder`（填固定邊界色）。

## 三、Kernel 中讀取 Texture——tex2D 內建函式

```cuda
__global__ void transformKernel(float *outputData, int width, int height, float theta, cudaTextureObject_t tex) {
  unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

  float u = (float)x - (float)width / 2;
  float v = (float)y - (float)height / 2;
  float tu = (u * cosf(theta) - v * sinf(theta)) / (float)width;  // 旋轉後再正規化到[0,1]座標系
  float tv = (v * cosf(theta) + u * sinf(theta)) / (float)height;

  outputData[y * width + x] = tex2D<float>(tex, tu + 0.5f, tv + 0.5f);  // 從texture讀取(含自動內插/邊界處理)
}
```
`tex2D<float>(tex, tu, tv)` 是讀取 2D texture 的內建函式——傳入正規化座標 `(tu, tv)`，回傳該位置內插後的像素值。整個旋轉演算法的核心概念是**反向映射（inverse mapping）**：對於輸出圖片上的每個像素座標 `(x, y)`，先算出它在原圖座標系中「應該從哪裡取樣」的來源座標（這裡用旋轉矩陣算出 `(tu, tv)`），再用 texture 讀取該來源座標的內插值填入輸出——這種「從輸出往回查詢輸入」的寫法，天生就能避免正向映射（forward mapping，從輸入往前投影到輸出）常見的「輸出有些像素沒被任何輸入覆蓋到」的空洞問題，是影像幾何變換（旋轉/縮放/透視校正）的標準範式，也與既有筆記 `computer_vision/img_process_algorithm/warpAffine` 中討論的反向映射概念相互印證。

## 四、Texture 記憶體的價值總結

一般 `cudaMalloc` 線性記憶體讀取沒有內建的內插或邊界處理能力，若要做到同樣效果，必須在 kernel 中手動撰寫條件分支判斷邊界、手動計算四個鄰近像素的加權平均——不僅程式碼更複雜，效能也通常不如硬體 texture 取樣單元（texture 記憶體還具備專屬的快取層級，對空間局部性佳的存取模式特別有利）。這也是為何 texture 記憶體至今仍廣泛用於影像處理、電腦視覺前處理（如 letterbox/warpAffine 等幾何變換）等場合。

## 相關筆記

- `computer_vision/img_process_algorithm/warpAffine`（既有筆記，反向映射概念對照）
- `processor_architecture/GPU/nvidia/CUDA/Texture_Filtering_Unit.md`（既有筆記）
