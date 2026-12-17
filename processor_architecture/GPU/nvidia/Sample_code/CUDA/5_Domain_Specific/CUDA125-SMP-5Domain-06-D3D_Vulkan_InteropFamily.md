---
title: CUDA Samples 12.5 範例解析 - 5_Domain_Specific/simpleD3D9/10/11/12 + simpleVulkan + simpleVulkanMMAP + vulkanImageCUDA + SLID3D10Texture + VFlockingD3D10 + fluidsD3D9（5_Domain_Specific 分類最後一批）
source: cuda-samples-12.5/Samples/5_Domain_Specific/simpleD3D9/, simpleD3D10/, simpleD3D11/, simpleD3D12/, simpleVulkan/, simpleVulkanMMAP/, vulkanImageCUDA/, SLID3D10Texture/, VFlockingD3D10/, fluidsD3D9/
author: NVIDIA
published:
created: 2026-12-11
description: CUDA與Direct3D(9/10/11/12)/Vulkan互通演進——從早期固定裝置互通到cudaExternalMemory/cudaExternalSemaphore標準化跨API資源與同步機制，V形雁群編隊模擬
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/5_Domain_Specific
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - Direct3DInterop
  - VulkanInterop
  - ExternalMemory
  - ExternalSemaphore
  - FlockingSimulation
---

# 5_Domain_Specific/CUDA-Direct3D/Vulkan 互通 系列範例解析（5_Domain_Specific 分類最後一批）

> 這批範例示範 CUDA 與 Microsoft Direct3D（9/10/11/12 四個世代）及 Khronos Vulkan 這兩大圖形 API 家族的互通機制——與 [[CUDA125-SMP-5Domain-05-OpenGLInteropFamily]] 介紹的 OpenGL 互通核心概念相同（CUDA 直接操作圖形 API 的緩衝區/紋理，避免 CPU 中轉複製），但隨著圖形 API 本身世代演進，互通機制也從早期較為簡單直接的做法，演進成更標準化、更明確處理跨 API 同步的現代機制。

## 一、simpleD3D9/10——早期版本的直接互通

`simpleD3D9`／`simpleD3D10` 延續與 [[CUDA125-SMP-5Domain-05-OpenGLInteropFamily]] 中 `simpleGL` 相同的基本互通模式：CUDA kernel 產生/修改頂點資料（如本範例的正弦波動畫），Direct3D 直接用這塊被 CUDA 寫入的緩衝區渲染——只是改用 Direct3D 9/10 各自的 API 慣例進行資源註冊與映射。這兩個版本是互通機制歷史發展較早期的形式，隨著圖形 API 與 CUDA 本身的演進，後續版本（D3D11/12、Vulkan）發展出更明確、更強健的跨 API 同步機制。

## 二、simpleD3D11——Keyed Mutex 跨API同步

```cpp
IDXGIKeyedMutex *g_pKeyedMutex11;
g_VertexBuffer->QueryInterface(__uuidof(IDXGIKeyedMutex), (void**)&g_pKeyedMutex11);   // 取得一個「鑰匙互斥鎖」介面
cudaImportKeyedMutex(sharedHandle, extSemaphore);          // 讓CUDA也能使用同一把鎖

g_pKeyedMutex11->AcquireSync(key++, INFINITE);    // D3D端：取得鎖（用遞增的key值確保取得正確的這一輪鎖）
// ...D3D操作緩衝區...
g_pKeyedMutex11->ReleaseSync(key);                  // D3D端：釋放鎖，CUDA端接續用對應的key取得鎖繼續操作
```
**Keyed Mutex（鑰匙互斥鎖）**是 D3D11 提供的一種跨裝置/跨 API 同步機制——與一般的互斥鎖不同，它搭配一個遞增的「鑰匙（key）」值，確保 D3D 與 CUDA 之間對同一塊共享資源的存取，能依照明確定義的順序交替進行（D3D 用 key N 釋放鎖，CUDA 必須用同樣的 key N 才能取得鎖），避免兩者同時存取造成資料損壞，同時也比單純的互斥鎖更明確地表達了「這一輪資源屬於誰」的所有權轉移語意。

## 三、simpleD3D12 + simpleVulkan——標準化的cudaExternalMemory/cudaExternalSemaphore

```cpp
// D3D12
cudaExternalMemoryHandleDesc externalMemoryHandleDesc;
externalMemoryHandleDesc.type = cudaExternalMemoryHandleTypeD3D12Resource;    // 指定這是D3D12的資源控制代碼型別
cudaImportExternalMemory(&extMem, &externalMemoryHandleDesc);                    // 匯入D3D12配置的記憶體給CUDA使用
cudaExternalMemoryGetMappedBuffer(&d_ptr, extMem, &externalMemoryBufferDesc);    // 取得CUDA可用的指標

cudaExternalSemaphoreHandleDesc externalSemaphoreHandleDesc;
externalSemaphoreHandleDesc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;    // D3D12的Fence(柵欄)也能匯入成CUDA外部號誌
cudaExternalSemaphoreWaitParams / cudaExternalSemaphoreSignalParams;              // CUDA端等待/發出訊號，與D3D12的Fence同步

// Vulkan（結構幾乎一致，只是控制代碼型別換成Vulkan的）
cudaImportExternalMemory(&cudaMem, &externalMemoryHandleDesc);    // 匯入Vulkan的緩衝區記憶體
cudaImportExternalSemaphore(&cudaSem, &externalSemaphoreHandleDesc);  // 匯入Vulkan的VkSemaphore
```
從 D3D12 與 Vulkan 這兩個現代圖形 API 開始，CUDA 採用了一套**跨圖形 API 統一的標準化互通介面**——`cudaImportExternalMemory()`／`cudaImportExternalSemaphore()`，不論底層是 D3D12 的資源/Fence、還是 Vulkan 的緩衝區/VkSemaphore，CUDA 這一側的使用方式都是相同的一套 API（只是 `type` 欄位指定不同的底層控制代碼型別）。這比起 D3D11 時代各家圖形 API 各自有一套獨立同步機制（如 Keyed Mutex）的做法，更有一致性、更容易維護跨平台／跨圖形 API 的程式碼——這正呼應本系列 [[CUDA125-SMP-4Libraries-08-jitLto_cudaNvSci]] 中 NvSciBuf/NvSciSync 想解決的同一類問題（跨處理單元資源與同步共享），只是這裡統一的對象是不同的圖形 API，而非車用平台的 ISP／DLA／編解碼器。

## 四、simpleVulkanMMAP + vulkanImageCUDA——虛擬記憶體匯出與影像特化版本

`simpleVulkanMMAP` 示範另一個方向的資源流動——不是 CUDA 匯入 Vulkan 配置的記憶體，而是用 [[CUDA125-SMP-0Intro-39-vectorAddMMAP]] 介紹的 `cuMemMap` 虛擬記憶體管理 API，讓 **CUDA 匯出**一塊自己配置的記憶體，供 Vulkan 匯入作為頂點緩衝區使用——這與前面範例「CUDA 匯入圖形 API 的資源」方向相反，展示互通是雙向都能運作的。`vulkanImageCUDA` 則是把同樣的互通機制套用在 **Vulkan 影像（Image，而非一般緩衝區）**物件上，CUDA 匯入後對其執行箱型濾波（可對照 [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] 的 boxFilter），展示互通機制不僅適用於頂點資料，也適用於紋理/影像類資源。

## 五、SLID3D10Texture——多GPU SLI環境下的紋理互通

本範例展示在 **SLI（Scalable Link Interface，NVIDIA 早期的多 GPU 並聯渲染技術）**環境下，CUDA 寫入一個 D3D10 紋理、D3D10 負責渲染顯示的互通模式——與一般單 GPU 情境的差異在於，需要考量 SLI 架構下資源如何在多張協同渲染的 GPU 之間正確同步與分配的額外複雜度。

## 六、VFlockingD3D10——V字型編隊飛行的群體行為模擬

```cuda
__global__ void cuda_kernel_checkpairs(float2 *pos, uint numBirds, bool *hasproxy, bool *neighbors, ...) {
  // 檢查每對鳥之間是否形成「跟隨」關係（跟隨前方鳥產生的氣流，類似大雁的V字編隊）
}
__global__ void cuda_kernel_update(float2 *newPos, float2 *curPos, bool *neighbors, ...) {
  // 依照鄰居關係與群體行為規則，更新每隻鳥的新位置
}
```
本範例基於學術論文中「V 字形編隊」的數學模型，模擬大型候鳥（如雁、鶴）群體飛行時自然形成的 V 字編隊行為——其核心運算是檢測鳥群中每一對個體之間的鄰近關係（哪些鳥彼此距離夠近、足以形成跟隨的氣流效益），再依照群體行為規則更新每隻鳥的位置。範例同時提供 CPU 與 GPU 兩種實作（可按鍵切換比較），直觀呈現這類「每個個體需要檢查與其他所有個體的關係（類似 N 體問題的 `O(n²)` 特性）」的群體行為模擬問題，透過 GPU 平行化能獲得的顯著效能提升——與 [[CUDA125-SMP-5Domain-04-PhysicsSimulationFamily]] 的 nbody 範例在演算法結構上有相通之處（都需要每個個體與其他個體互動），但本範例檢查的是「鄰近關係」這種離散的邏輯判斷，而非連續的物理作用力計算。

## 七、simpleD3D9Texture/10Texture/11Texture + simpleD3D10RenderTarget——紋理與渲染目標的互通變體

`simpleD3D9Texture`／`simpleD3D10Texture`／`simpleD3D11Texture` 是前面介紹的 D3D 頂點緩衝區互通範例的**紋理版本**對照——與 [[CUDA125-SMP-5Domain-05-OpenGLInteropFamily]] 中「VBO 互通」vs「3D Surface Write 互通」的差異相同：這三篇改成讓 CUDA kernel 直接生成/寫入 D3D 的 **2D、3D、CubeMap 多種紋理型別**，Direct3D 再用這些紋理渲染畫面——展示圖形互通機制不限於頂點資料，也完整支援各種紋理資源型別，且這個模式在 D3D9/10/11 三個世代中維持一致。`simpleD3D10RenderTarget` 則示範另一種方向的互通：CUDA 讀取 D3D10 的**渲染目標（RenderTarget，即渲染管線輸出的畫面緩衝區）**的內容，並基於這些像素位置資料計算直方圖並視覺化——這與前述「CUDA 寫入資源供 D3D 渲染」的方向相反，展示 CUDA 也能作為渲染結果的**消費者**，對 D3D 已經渲染好的畫面做進一步分析或後製（呼應 [[CUDA125-SMP-5Domain-05-OpenGLInteropFamily]] 中 postProcessGL 的後製管線概念，只是换成 D3D10 的渲染目標作為輸入來源）。

## fluidsD3D9

`fluidsD3D9` 是 [[CUDA125-SMP-5Domain-04-PhysicsSimulationFamily]] 中 `fluidsGL` 流體模擬範例的 Direct3D 9 渲染後端變體——核心的 cuFFT 流體模擬演算法完全相同，差異同樣僅限於圖形 API 的選擇與渲染程式碼的介面差異。

## 相關筆記

- [[CUDA125-SMP-5Domain-05-OpenGLInteropFamily]]（CUDA-OpenGL互通的核心概念基礎，本篇是同一套設計哲學在不同圖形API家族上的延伸，並呈現互通機制隨API世代演進的脈絡）
- [[CUDA125-SMP-4Libraries-08-jitLto_cudaNvSci]]（NvSciBuf/NvSciSync跨處理單元資源共享，與cudaExternalMemory/cudaExternalSemaphore解決的是同一類「讓CUDA與另一個系統共享資源與同步」問題，只是對象不同）
- [[CUDA125-SMP-5Domain-04-PhysicsSimulationFamily]]（nbody的O(n²)全對全交互作用模式，VFlockingD3D10的鄰近關係檢測是同一演算法結構在群體行為模擬領域的應用）

## 5_Domain_Specific 分類總結

本分類 50 個範例已全數整理完畢，涵蓋金融選擇權定價三方法（解析公式/二項式樹/蒙地卡羅）與準隨機數生成器、影像濾波與電腦視覺（雙三次插值/雙邊濾波/遞迴高斯/Sobel/立體視差/光流）、訊號變換與視訊編解碼前處理（Haar小波/Walsh-Hadamard變換/FFT大核心卷積/DXT紋理壓縮/NV12轉換縮放）、物理模擬與視覺化（N體重力/有限差分波傳播/碎形/行進立方體/體積渲染/流體煙霧模擬/多GPU P2P效能量測），以及涵蓋全部主流圖形API世代（OpenGL/OpenGL ES/Direct3D 9-12/Vulkan）的CUDA圖形互通機制演進史。這個分類完整呈現 CUDA 作為通用平行運算平台，深入各個垂直應用領域（金融工程、電腦視覺、訊號處理、物理模擬、即時圖形渲染）時各自領域特有的演算法與工程技巧。
