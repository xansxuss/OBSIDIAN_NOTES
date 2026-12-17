---
title: Video Codec SDK 12.0.16 範例解析 - AppEncode 顯示互通與Vulkan運動估計範例家族（AppEncD3D9 + AppEncD3D11 + AppEncD3D12 + AppEncGL + AppMotionEstimationVkCuda）
source: Video_Codec_SDK_12.0.16/Samples/AppEncode/{AppEncD3D9,AppEncD3D11,AppEncD3D12,AppEncGL,AppMotionEstimationVkCuda}/
author: NVIDIA
published:
created: 2026-12-11
description: AppEncode分類中輸入來源為圖形API紋理/表面的5篇範例，涵蓋D3D9/D3D11/D3D12三代Direct3D編碼輸入與OpenGL紋理編碼輸入，以及Vulkan/CUDA互通餵給運動估計專用模式的進階範例
categorization: processor_architecture/GPU/nvidia/Sample_code/Video_Codec_SDK
tags:
  - NVIDIA
  - VideoCodecSDK
  - NVENC
  - Direct3D
  - OpenGL
  - Vulkan
  - sample-code
---

# AppEncode 顯示互通與 Vulkan 運動估計範例家族（AppEncD3D9/11/12 + AppEncGL + AppMotionEstimationVkCuda）

> 延續 [[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]] 的編碼主流程，這 5 篇範例的差異在於**輸入影格的來源不再是 CUDA device memory，而是圖形 API 的紋理/表面物件**——分別對應 [[NvEncoder類別解析]] 介紹的 `NvEncoderD3D9`（本篇自行命名，SDK實際類別見下）/`NvEncoderD3D11`/`NvEncoderD3D12`/`NvEncoderGL` 子類別，最後一篇則是透過 Vulkan/CUDA 互通把 Vulkan 影像送進運動估計專用模式的特殊案例。

## 一、AppEncD3D9——Direct3D 9 表面編碼 + RGB→NV12 色彩轉換

```cpp
NvEncoderD3D9 enc(pDevice.Get(), nWidth, nHeight, bForceNv12 ? NV_ENC_BUFFER_FORMAT_NV12 : NV_ENC_BUFFER_FORMAT_ARGB, ...);
class RGBToNV12ConverterD3D9 {
    // 用D3D9的VideoProcessService(硬體影像處理服務)把BGRA表面轉成NV12格式表面
    void ConvertRGBToNV12(IDirect3DSurface9* pDestNV12Surface);
};
IDirect3DSurface9 *pEncodeInputSurface = reinterpret_cast<IDirect3DSurface9*>(encoderInputFrame->inputPtr);
```
本範例示範編碼輸入直接是 `IDirect3DSurface9` 表面物件（而非 CUDA 緩衝區），適用場景是輸入畫面本身就是由 D3D9 渲染產生（例如舊版 Windows 遊戲/應用程式的畫面擷取編碼）。若硬體編碼器要求 NV12 格式但渲染輸出是 BGRA（`bForceNv12=true` 分支），則額外透過 D3D9 的 `VideoProcessService`（硬體影像處理服務，可做色彩空間轉換與縮放）在表面層級完成轉換，而不需要先搬回 CPU 處理。

## 二、AppEncD3D11——Direct3D 11 紋理編碼

```cpp
NvEncoderD3D11 enc(pDevice, nWidth, nHeight, bForceNv12 ? NV_ENC_BUFFER_FORMAT_NV12 : NV_ENC_BUFFER_FORMAT_ARGB);
ID3D11Texture2D *pNV12Textyure = reinterpret_cast<ID3D11Texture2D*>(encoderInputFrame->inputPtr);
// 透過 ID3D11DeviceContext::CopyResource() 把系統記憶體紋理(pTexSysMem)內容拷貝進NVENC提供的輸入紋理
```
與 AppEncD3D9 同樣的設計理念，換成較新的 D3D11 紋理介面（`ID3D11Texture2D`）——這是目前 Windows 平台上最常見的「螢幕擷取/遊戲畫面即時編碼」整合方式（例如遊戲直播軟體的底層實作原理），輸入可以是桌面複製 API（Desktop Duplication API）或 D3D11 渲染目標直接取得的紋理，透過 `CopyResource` 拷貝進 NVENC 已配置好的輸入紋理後即可呼叫 `EncodeFrame()`。

## 三、AppEncD3D12——Direct3D 12 資源編碼 + Fence 同步

```cpp
NvEncoderD3D12 enc(pDevice, nWidth, nHeight, bufferFormat);
void CopyToTexture(const NvEncInputFrame* encoderInputFrame, ID3D12Resource *pUploadBfr, ID3D12Fence* pInpFence, uint64_t* pInpFenceVal) {
    ID3D12Resource* pRsrc = (ID3D12Resource *)encoderInputFrame->inputPtr;
    // 用D3D12CommandQueue執行拷貝命令,並透過ID3D12Fence做GPU-CPU/GPU-GPU同步,確保拷貝完成後才送去編碼
}
```
D3D12 是顯式底層 API，沒有 D3D11 那種驅動程式自動處理的隱式同步，因此應用程式必須自行管理 `ID3D12CommandQueue`（命令佇列）與 `ID3D12Fence`（柵欄物件，用於標記命令執行進度並讓 CPU/其他佇列等待特定進度點）——本範例展示的 `CopyToTexture()` 函式體現了 D3D12 程式設計的核心特徵：每一個跨佇列或跨資源的操作都需要顯式的同步原語配合，程式註解特別指出這個特性「可用於」需要精細掌控 GPU 命令排程的低延遲串流應用。

## 四、AppEncGL——OpenGL 紋理編碼

```cpp
NvEncoderGL enc(nWidth, nHeight, eFormat);
// GraphicsUtils.cpp: 提供 glGenTextures/glBindTexture 等OpenGL紋理建立與管理的輔助函式
```
與前三者同樣理念，換成 OpenGL 紋理物件作為輸入來源——適用於輸入畫面本身由 OpenGL 渲染產生（例如跨平台的 3D 應用程式畫面即時編碼，Linux 平台上常見的作法），`GraphicsUtils.cpp` 提供建立/管理 OpenGL 紋理物件的共用輔助函式，讓範例主程式聚焦在編碼流程本身。

## 五、AppMotionEstimationVkCuda——Vulkan 影像透過 CUDA 互通餵給運動估計專用模式

```cpp
/* 程式註解: This sample application demonstrates feeding of CUarrays to EncodeAPI
 * for the purposes of motion estimation between pairs of frames, using the
 * H.264 motion estimation-only mode. The CUarrays registered with EncodeAPI
 * have not been created by the application but have been obtained through the
 * interop of CUDA with the Vulkan graphics API. */

class NvEnc : public NvEncoder {       // 自訂輕量封裝,繼承NvEncoder基底類別(而非直接用NvEncoderCuda)
    virtual void AllocateInputBuffers(int32_t numInputBuffers) override;
};
// 流程: Vulkan建立VkImage+VkDeviceMemory → cudaImportExternalMemory()把Vulkan的裝置記憶體匯入CUDA → 取得CUarray
//      → NvEnc::RegisterInputResources() 把這個CUarray註冊給NVENC → RunMotionEstimation() 做兩張影格間的H.264運動估計
```
這是本篇範例中最獨特的一篇：結合 [[CUDA125-SMP-5Domain-06-D3D_Vulkan_InteropFamily]] 介紹的 CUDA/Vulkan 互通機制（`cudaImportExternalMemory`/`cudaImportExternalSemaphore`，透過 Vulkan 的 `VkImage`/`VkDeviceMemory`/`VkSemaphore` 匯出控制代碼橋接到 CUDA 端）與 [[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]] 介紹的 AppEncME 運動估計專用模式——整個資料流是「Vulkan 渲染或處理產生影像 → 透過 CUDA/Vulkan 互通匯入成 `CUarray` → 直接註冊給 NVENC 的運動估計專用模式 → 取得兩張影格間的運動向量」，示範了當影像處理管線的前段是 Vulkan（而非 CUDA 或傳統圖形 API）時，依然能無縫銜接到 NVENC 硬體加速功能，完全不需要資料離開 GPU。

## 跨範例共通觀察

- 這 5 篇範例連同 [[VideoCodecSDK1216-AppDecode-02-顯示與影像格式輸出範例家族]] 介紹的 AppDecD3D/AppDecGL，共同構成 Video Codec SDK 對 Windows（D3D9/11/12）與跨平台（OpenGL）圖形生態系的完整互通覆蓋；Vulkan 作為最新一代圖形 API，則透過 CUDA 互通（而非直接內建的 NvEncoderVulkan 子類別）間接支援。
- D3D9→D3D11→D3D12 三篇範例的演進也反映了 Windows 圖形 API 本身「隱式驅動管理（D3D9/11）→ 顯式命令與同步管理（D3D12）」的歷史演進脈絡，與 [[CUDA125-SMP-5Domain-06-D3D_Vulkan_InteropFamily]] 對 CUDA 側 D3D9→D3D12 互通演進的觀察完全呼應。

## 相關筆記

- [[VideoCodecSDK1216-AppEncode-01-CUDA核心編碼範例家族]]（AppEncME 的運動估計基礎，本篇 AppMotionEstimationVkCuda 的前置知識）
- [[NvEncoder類別解析]]（`NvEncoderD3D11`/`NvEncoderD3D12`/`NvEncoderGL` 子類別的介面設計）
- [[CUDA125-SMP-5Domain-06-D3D_Vulkan_InteropFamily]]（CUDA/D3D9/D3D11/D3D12/Vulkan 互通的底層 API 詳解，本篇所有範例的機制基礎）
- [[VideoCodecSDK1216-AppDecode-02-顯示與影像格式輸出範例家族]]（解碼端對應的圖形 API 互通範例 AppDecD3D/AppDecGL）
