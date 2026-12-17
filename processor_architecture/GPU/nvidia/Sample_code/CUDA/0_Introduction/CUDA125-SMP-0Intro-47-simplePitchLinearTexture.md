---
title: CUDA Samples 12.5 範例解析 - 0_Introduction/simplePitchLinearTexture
source: cuda-samples-12.5/Samples/0_Introduction/simplePitchLinearTexture/simplePitchLinearTexture.cu
author: NVIDIA
published:
created: 2026-12-11
description: 對照紋理綁定在pitch linear記憶體(cudaMallocPitch的一般線性記憶體)vs綁定在cudaArray(不透明格式)兩種底層儲存方式，同一份取樣kernel邏輯可共用
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/0_Introduction
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - PitchLinearMemory
  - TextureBinding
  - cudaMallocPitch
---

# 0_Introduction/simplePitchLinearTexture 原始碼解析

> 檔案：`simplePitchLinearTexture.cu`。到目前為止的紋理範例（[[CUDA125-SMP-0Intro-15-simpleTexture]] 等）底層儲存都是 `cudaArray`——一種**不透明格式**（opaque format，實際記憶體排列由硬體決定、對程式不可見，但換取最佳的紋理快取局部性）。本範例示範紋理其實也能綁定在**一般的線性記憶體（pitch linear memory，用 `cudaMallocPitch()` 配置）**上，並直接對照兩種綁定方式的 kernel 寫法、效能特性差異。

## 一、Pitch Linear 記憶體——帶有對齊間距的線性記憶體

```cuda
float *d_idataPL;
size_t d_pitchBytes;
cudaMallocPitch((void **)&d_idataPL, &d_pitchBytes, nx * sizeof(float), ny);
// d_pitchBytes：每一列實際佔用的位元組數，可能因對齊需求而大於 nx*sizeof(float)
```
`cudaMallocPitch()` 配置一塊二維陣列，但保證每一列的起始位址都對齊到硬體偏好的邊界——因此每列的實際跨距（pitch，單位是 bytes）可能略大於邏輯上需要的 `width * sizeof(元素)`（多出來的部分是為對齊而留的填充空間）。這是**一般、透明（程式可直接用指標運算存取）**的線性記憶體，與 `cudaArray` 那種內部排列對程式不可見的不透明格式不同。

## 二、紋理綁定在 Pitch Linear 記憶體——cudaResourceTypePitch2D

```cuda
cudaResourceDesc texRes;
texRes.resType = cudaResourceTypePitch2D;          // ← 綁定在pitch linear，而非cudaResourceTypeArray
texRes.res.pitch2D.devPtr = d_idataPL;              // 一般裝置指標
texRes.res.pitch2D.desc = channelDesc;
texRes.res.pitch2D.width = nx;
texRes.res.pitch2D.height = ny;
texRes.res.pitch2D.pitchInBytes = h_pitchBytes;     // 必須明確告知實際的跨距

cudaCreateTextureObject(&texRefPL, &texRes, &texDescr, NULL);
```
對照 [[CUDA125-SMP-0Intro-15-simpleTexture]] 中 `texRes.resType = cudaResourceTypeArray`（綁定 `cudaArray`），本範例用 `cudaResourceTypePitch2D`，`cudaResourceDesc` 的聯集欄位改填 `res.pitch2D`——直接提供一般裝置指標 `devPtr`，並明確告知該記憶體的 `pitchInBytes`（跨距），讓紋理取樣硬體知道如何正確定址每一列的起始位置。

## 三、Kernel 層級的使用方式——完全相同，差別只在綁定來源

```cuda
__global__ void shiftPitchLinear(float *odata, int pitch, int width, int height,
                                 int shiftX, int shiftY, cudaTextureObject_t texRefPL) {
  ...
  odata[yid * pitch + xid] = tex2D<float>(texRefPL, (xid + shiftX) / (float)width,
                                          (yid + shiftY) / (float)height);
}

__global__ void shiftArray(float *odata, int pitch, int width, int height,
                           int shiftX, int shiftY, cudaTextureObject_t texRefArray) {
  ...
  odata[yid * pitch + xid] = tex2D<float>(texRefArray, (xid + shiftX) / (float)width,
                                          (yid + shiftY) / (float)height);
}
```
兩個 kernel 內部呼叫 `tex2D<float>()` 的語法**完全一樣**——這正是紋理物件 API 設計的優點：一旦紋理物件建立完成，kernel 內部的取樣程式碼不需要關心底層究竟綁定在 `cudaArray` 還是 pitch linear 記憶體，兩者對 `tex2D()` 呼叫端而言是透明一致的介面。本範例用「環形位移（shift with wraparound，依 `cudaAddressModeWrap` 邊界模式循環位移影像內容）」同一個任務，分別跑一次 pitch linear 版本與 cudaArray 版本，驗證兩者算出完全相同的結果。

## 四、兩種底層儲存的取捨

`cudaArray`（不透明格式）通常針對**紋理取樣的空間局部性**做過最佳化排列（例如 Z-order/Morton 排列等對 2D 鄰近存取更友善的記憶體佈局），因此在單純的紋理取樣應用中往往有較好的快取命中率；但 `cudaArray` 是不透明的，不能用一般指標運算直接存取，也不能作為 kernel 間一般讀寫的對象。Pitch linear 記憶體則是**一般透明記憶體**，優點是同一塊記憶體既能被一般的指標存取（如 `cudaMallocPitch` 配置的 kernel 間計算），又能額外綁定成紋理供取樣用——不需要像 `cudaArray` 那樣，資料得先用 `cudaMemcpy2D`／`cudaMemcpyToArray` 等函式額外搬進一塊單獨配置的不透明儲存區才能供紋理讀取。何時選哪一種，取決於這塊記憶體除了紋理取樣外，是否還需要被其他一般 kernel 用指標直接讀寫。

## 相關筆記

- [[CUDA125-SMP-0Intro-15-simpleTexture]]（cudaResourceTypeArray 綁定方式對照）
- [[CUDA125-SMP-0Intro-46-simpleSurfaceWrite]]（另一種讓紋理相關記憶體可被裝置端直接寫入的手法：Surface 物件）
