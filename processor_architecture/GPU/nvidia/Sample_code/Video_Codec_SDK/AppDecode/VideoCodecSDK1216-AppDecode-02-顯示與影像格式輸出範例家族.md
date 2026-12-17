---
title: Video Codec SDK 12.0.16 範例解析 - AppDecode 顯示與影像格式輸出範例家族（AppDecD3D + AppDecGL + AppDecImageProvider）
source: Video_Codec_SDK_12.0.16/Samples/AppDecode/{AppDecD3D,AppDecGL,AppDecImageProvider}/
author: NVIDIA
published:
created: 2026-12-11
description: AppDecode分類中涉及圖形API即時顯示(D3D9/D3D11/GLUT/GLX)與輸出色彩格式轉換(bgra/bgrp/bgra64)的3篇範例
categorization: processor_architecture/GPU/nvidia/Sample_code/Video_Codec_SDK
tags:
  - NVIDIA
  - VideoCodecSDK
  - NVDEC
  - CUDA-Interop
  - Direct3D
  - OpenGL
  - sample-code
---

# AppDecode 顯示與影像格式輸出範例家族（AppDecD3D + AppDecGL + AppDecImageProvider）

> 延續 [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]] 的 NvDecoder 基礎解碼流程，這 3 篇範例額外處理「解碼完的 NV12 影格要怎麼變成螢幕上看得到的畫面、或其他應用程式要用的色彩格式」這個後段問題。

## 一、AppDecD3D——CUDA/Direct3D（9與11）即時顯示互通

```cpp
template<class FramePresenterType, typename = std::enable_if<std::is_base_of<FramePresenterD3D, FramePresenterType>::value>>
int NvDecD3D(CUcontext cuContext, char *szInFilePath) {
    FramePresenterType presenter(cuContext, nRGBWidth, demuxer.GetHeight());
    // ... 解碼迴圈,每張影格: NV12 → (CUDA kernel做YUV2RGB色彩空間轉換) → presenter 呈現到D3D表面
}
// main() 依命令列參數選擇:
//   "顯示用 D3D9" → NvDecD3D<FramePresenterD3D9>(...)
//   "顯示用 D3D11" → NvDecD3D<FramePresenterD3D11>(...)
```
本範例用一個模板函式 `NvDecD3D<FramePresenterType>()` 同時支援 D3D9 與 D3D11 兩種顯示後端（`FramePresenterD3D9`/`FramePresenterD3D11`，皆繼承自共同基底 `FramePresenterD3D`），展示 **CUDA 與 Direct3D 互通（interop）**的標準流程：NVDEC 解碼輸出的 NV12 影格留在 GPU 記憶體內，用 CUDA kernel 做色彩空間轉換成 RGB 後，透過 `cudaGraphicsD3D9RegisterResource`/`cudaGraphicsD3D11RegisterResource`（CUDA 的 D3D 互通註冊 API，與 [[CUDA125-SMP-5Domain-06-D3D_Vulkan_InteropFamily]] 中介紹的 CUDA Samples D3D9/D3D11 互通範例是同一套底層機制）將結果直接寫入 D3D 的渲染表面，整個過程資料不離開 GPU，避免了逐張影格回傳 CPU 再上傳顯示卡的頻寬浪費。

## 二、AppDecGL——CUDA/OpenGL（GLUT桌面版與GLX Linux版）即時顯示互通

```cpp
#ifdef _WIN32
    FramePresenterGLUT gInstance(cuContext, nWidth, demuxer.GetHeight());   // Windows: 用GLUT視窗框架
#else
    FramePresenterGLX gInstance(nWidth, demuxer.GetHeight());              // Linux: 直接用GLX(X11的OpenGL擴充)
#endif
```
與 AppDecD3D 同樣的互通概念，但顯示後端換成 OpenGL——Windows 上用跨平台的 GLUT 視窗框架（`FramePresenterGLUT`），Linux 上則直接用 GLX（`FramePresenterGLX`，透過 X11 視窗系統原生呈現，不經過 GLUT 這層額外的框架），底層互通機制是 `cudaGraphicsGLRegisterBuffer`/`cudaGraphicsGLRegisterImage`，與 [[CUDA125-SMP-5Domain-05-OpenGLInteropFamily]] 介紹的 CUDA/OpenGL 互通範例（`cudaGraphicsMapResources`/`cudaGraphicsResourceGetMappedPointer`/`cudaGraphicsUnmapResources` 標準流程）完全對應，只是這裡的資料來源是 NVDEC 解碼輸出而非 CUDA kernel 直接運算生成的影像。

## 三、AppDecImageProvider——輸出為應用程式慣用的色彩格式（而非顯示）

```cpp
#include "../Utils/ColorSpace.h"
// 支援輸出格式: 原生 nv12/p016、以及轉換後的 bgra、bgrp（平面BGR）、bgra64（16-bit BGRA）
```
本範例不做即時顯示，而是解決另一個常見實務問題：許多下游應用（例如要餵給電腦視覺函式庫 OpenCV、或要餵給深度學習推論框架的前處理管線）期望的輸入色彩格式是 BGR/BGRA 而非 NVDEC 原生輸出的 NV12/P016（YUV 4:2:0 半平面格式）。`ColorSpace.h` 提供的 CUDA kernel 負責在 GPU 上完成這個色彩空間轉換（YUV→BGR 的矩陣運算，可對照 [[CUDA125-SMP-5Domain-03-TransformsAndCodecs]] 中 NV12toBGRandResize 範例的相同轉換邏輯），讓這支範例實質上扮演「硬體解碼器 + 色彩格式轉換器」的角色，是把 NVDEC 接進既有電腦視覺/AI 推論 pipeline 時最直接可參考的範例（也呼應使用者 [[hw-decode-pipeline]] 專案要整合 Video Codec SDK 做跨平台硬體解碼 pipeline 主框架的需求）。

## 跨範例共通觀察

- AppDecD3D 與 AppDecGL 都遵循「NVDEC 解碼 → CUDA kernel 做 YUV→RGB 轉換 → CUDA/圖形API互通介面寫入渲染表面 → 顯示」的相同骨架，差別只在最後一步互通到哪一套圖形 API；這與使用者先前在 [[rk3588-mpp-player]] 專案中用 FFmpeg demux + Rockchip MPP 硬解 + SDL2/EGL/GLES 零拷貝播放器的架構，在「硬體解碼輸出直接餵給圖形顯示管線、避免 CPU 中轉」這個設計原則上是跨廠牌一致的。
- AppDecImageProvider 則代表另一條路徑：目的地不是螢幕而是另一個處理模組（AI 推論、影像分析），因此重點從「顯示互通」轉為「色彩格式轉換」。

## 相關筆記

- [[VideoCodecSDK1216-AppDecode-01-核心解碼範例家族]]（本篇範例共同依賴的 NvDecoder 基礎解碼流程）
- [[CUDA125-SMP-5Domain-06-D3D_Vulkan_InteropFamily]]（CUDA/Direct3D 互通的底層 API 詳解，AppDecD3D 的機制基礎）
- [[CUDA125-SMP-5Domain-05-OpenGLInteropFamily]]（CUDA/OpenGL 互通的底層 API 詳解，AppDecGL 的機制基礎）
- [[CUDA125-SMP-5Domain-03-TransformsAndCodecs]]（NV12toBGRandResize 範例，與 AppDecImageProvider 的色彩轉換邏輯相呼應）
- [[hw-decode-pipeline]]（使用者跨 dGPU/iGPU 硬體解碼 pipeline 專案，這 3 篇範例是其顯示/推論前處理介接層的參考）
- [[rk3588-mpp-player]]（使用者在 RK3588 上的零拷貝播放器專案，與 AppDecD3D/AppDecGL 的「解碼輸出直接餵圖形管線」設計原則一致）
