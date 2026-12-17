---
title: CUDA Samples 12.5 範例解析 - 4_CUDA_Libraries/cuDLAStandaloneMode + cuDLAHybridMode + cuDLAErrorReporting + cuDLALayerwiseStatsStandalone + cuDLALayerwiseStatsHybrid
source: cuda-samples-12.5/Samples/4_CUDA_Libraries/cuDLAStandaloneMode/, cuDLAHybridMode/, cuDLAErrorReporting/, cuDLALayerwiseStatsStandalone/, cuDLALayerwiseStatsHybrid/
author: NVIDIA
published:
created: 2026-12-11
description: cuDLA讓CUDA程式驅動Jetson平台的DLA(Deep Learning Accelerator)硬體，涵蓋獨立模式/與CUDA協作的混合模式、錯誤偵測、逐層統計效能分析
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/4_CUDA_Libraries
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - cuDLA
  - DLA
  - Jetson
  - DeepLearningAccelerator
---

# 4_CUDA_Libraries/cuDLA 系列範例解析（五篇 DLA 硬體加速範例）

> **DLA（Deep Learning Accelerator）** 是 NVIDIA Jetson 系列嵌入式平台（如 Jetson Orin）上專門為深度學習推論設計的固定功能硬體加速單元——與 GPU 的通用平行運算能力不同，DLA 是針對卷積神經網路常見運算（卷積、池化、激活函式等）高度特化的電路，能以極低的功耗完成推論運算。**cuDLA** 是讓 CUDA 應用程式能夠呼叫、控制 DLA 硬體的函式庫介面。這五篇範例涵蓋 DLA 的兩種程式設計模式與輔助診斷功能。

## 一、cuDLAStandaloneMode——DLA獨立運作，不涉及CUDA

```cpp
cudlaCreateDevice(0, &devHandle, CUDLA_STANDALONE);           // 以「獨立模式」建立DLA裝置控制代碼，不需要CUDA context
cudlaModuleLoadFromMemory(devHandle, loadableData, file_size, &moduleHandle, 0);  // 載入預先編譯好的DLA可執行模組（loadable，通常由TensorRT等工具離線產生）
cudlaSubmitTask(devHandle, &task, 1, NULL, 0);                 // 提交推論任務給DLA執行，完全不透過CUDA stream
```
**Standalone（獨立）模式**下，DLA 完全獨立於 CUDA 運作——不需要建立 CUDA context，也不透過 CUDA stream 提交任務，整個資料輸入/輸出與執行流程都由 cuDLA 自己的 API（`cudlaCreateDevice`／`cudlaModuleLoadFromMemory`／`cudlaSubmitTask`）直接管理。這適合應用程式**完全不使用 GPU**、單純只想用 DLA 做推論的場景（例如系統中 GPU 資源被其他任務佔用，或應用程式本身就是純粹的 DLA 推論服務）。

## 二、cuDLAHybridMode——DLA與GPU協同運作

```cpp
cudlaCreateDevice(0, &devHandle, CUDLA_CUDA_DLA);     // 以「混合模式」建立裝置，這次會與CUDA context建立關聯
cudlaSubmitTask(devHandle, &task, 1, stream, 0);        // 關鍵差異：這次任務提交會指定一個CUDA stream
```
**Hybrid（混合）模式**則讓 DLA 任務能被整合進一般的 CUDA 工作流程中——任務提交時指定一個 CUDA stream，意味著 DLA 的執行能與該 stream 上其他的 CUDA 操作（kernel 執行、記憶體拷貝）建立前後依賴關係，被 CUDA 的排程與同步機制統一管理。這適合典型的深度學習推論管線：前處理（影像縮放/正規化，可能用 GPU kernel 或 NPP 完成）→ 送進 DLA 做卷積神經網路推論 → 後處理（如 NMS 非極大值抑制，可能又回到 GPU 做）——讓 DLA 成為整條異質運算管線中的一個環節，而不是完全獨立於外的黑盒子。

## 三、cuDLAErrorReporting——偵測並回報DLA硬體層級的錯誤

```cpp
cudlaStatus hwStatus = cudlaGetLastError(devHandle);   // 查詢DLA硬體執行過程中是否發生錯誤（如非法記憶體存取、模組格式錯誤等）
```
由於 DLA 是獨立於 CPU／GPU 之外的硬體單元，它執行任務時若發生錯誤（例如輸入資料格式不正確、硬體本身的暫態故障），這些錯誤不會像一般 CUDA kernel 錯誤那樣透過熟悉的 `cudaGetLastError()` 機制回報。本範例示範如何透過 `cudlaGetLastError()` 這類 cuDLA 專屬的錯誤查詢 API，讓應用程式能偵測並回應 DLA 執行過程中發生的硬體層級錯誤，這對於嵌入式系統（特別是像車用、工業控制這類對可靠性要求極高的場景）的錯誤處理與容錯設計是必要的基礎建設。

## 四、cuDLALayerwiseStatsStandalone / Hybrid——逐層效能剖析

這兩篇分別在「獨立模式」與「混合模式」下，展示如何取得 DLA 執行神經網路推論時的**逐層（layer-wise）統計資訊**——也就是說，不只是得到整個網路推論一次需要多少時間的總體數字，而是能看到網路中每一層（每個卷積層、池化層等）各自消耗了多少執行時間/資源。這類細粒度的效能剖析資訊，對於最佳化神經網路模型在 DLA 上的部署效率非常關鍵：能幫助開發者找出整個網路中的效能瓶頸層（例如某層因為通道數過大或是特定運算型態不適合 DLA 硬體而特別耗時），進而針對性地調整模型結構或運算子選擇。

## cuDLA 系列的共通主題

這五篇範例共同呈現在異質運算系統（CPU + GPU + 專用加速器）中整合固定功能硬體加速器的典型設計考量：**運作模式的選擇**（完全獨立 vs. 與主要運算引擎協同）、**錯誤處理機制**（專用加速器往往需要自己的一套診斷 API，不能直接套用通用框架既有的錯誤處理習慣）、以及**效能可觀測性**（逐層統計讓黑盒子般的硬體加速器執行過程變得可分析、可調校）。這些主題不只適用於 DLA，也是任何將 ASIC／FPGA 等專用加速器整合進既有 GPU／CPU 運算棧時會遇到的共通工程挑戰。

## 相關筆記

- 本分類的 cudaNvSci／cudaNvSciNvMedia 範例同屬 Jetson 平台異質運算整合主題，透過 NvSciBuf/NvSciSync 讓 CUDA 與其他處理單元（ISP、編碼器等）共享記憶體與同步
