---
title: CUDA Samples 12.5 範例解析 - 4_CUDA_Libraries/FilterBorderControlNPP + boxFilterNPP + histEqualizationNPP + cannyEdgeDetectorNPP + watershedSegmentationNPP + batchedLabelMarkersAndLabelCompressionNPP + freeImageInteropNPP
source: cuda-samples-12.5/Samples/4_CUDA_Libraries/FilterBorderControlNPP/, boxFilterNPP/, histEqualizationNPP/, cannyEdgeDetectorNPP/, watershedSegmentationNPP/, batchedLabelMarkersAndLabelCompressionNPP/, freeImageInteropNPP/
author: NVIDIA
published:
created: 2026-12-11
description: NPP(NVIDIA Performance Primitives)影像處理函式庫家族——邊界控制、箱型濾波、直方圖等化、Canny邊緣偵測、分水嶺分割、Union-Find連通元件標記、FreeImage互通
categorization: processor_architecture/GPU/nvidia/Sample_code/CUDA/4_CUDA_Libraries
tags:
  - CUDA
  - cuda-samples-12.5
  - sample-code
  - NPP
  - ImageProcessing
  - CannyEdgeDetection
  - WatershedSegmentation
  - HistogramEqualization
---

# 4_CUDA_Libraries/NPP 系列範例解析（七篇 NPP 影像處理函式庫範例）

> **NPP（NVIDIA Performance Primitives）** 是 NVIDIA 官方的 GPU 加速影像/訊號處理函式庫，提供大量現成的影像濾波、幾何變換、色彩轉換、形態學運算等函式。這七篇範例共同示範 NPP 的使用模式——呼叫高度最佳化的現成函式完成常見影像處理任務，而非自己手寫 kernel。

## 一、FilterBorderControlNPP——理解NPP濾波函式的邊界處理策略

```cpp
nppiFilterBoxBorder_8u_C1R(..., oSizeROI, NPP_MASK_SIZE_3_X_3, nppiNormL1, NPP_BORDER_REPLICATE);
```
許多影像濾波運算（如箱型濾波、卷積）需要存取目前像素周圍的鄰域，但影像邊緣的像素，其鄰域有一部分會超出影像範圍——`NppiBorderType`（如 `NPP_BORDER_REPLICATE`，複製邊緣像素值向外延伸）正是用來控制這種邊界情況該如何處理的參數。本範例系統性地展示 NPP 函式庫中「帶邊界控制版本（Border 版本）」函式的各種用法，包括如何讓它的行為等價於沒有邊界控制的版本、以及如何針對來源影像的特定邊緣（如只處理上邊界，下邊界維持原狀）選擇性地啟用/停用邊界處理——這是使用任何 NPP 濾波函式前都需要理解的基礎機制，直接影響濾波結果在影像邊緣的正確性。

## 二、boxFilterNPP——直接呼叫NPP現成函式取代手寫濾波kernel

```cpp
nppiFilterBoxBorder_8u_C1R(pSrc, nSrcStep, oSrcSize, oSrcOffset, pDst, nDstStep, oSizeROI, oMaskSize, oAnchor, eBorderType);
```
對照 [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]] 中親手實作 `boxFilter`（利用滑動窗口加減法把 O(r) 降為 O(1) 的最佳化技巧）的教學版本，本範例直接呼叫 NPP 函式庫現成的 `nppiFilterBoxBorder_8u_C1R()` 完成同樣的箱型濾波——這正是 `4_CUDA_Libraries` 分類的核心價值：NPP 內部的箱型濾波實作同樣經過高度最佳化（甚至可能用了類似或更進階的演算法技巧），對於標準的影像處理任務，直接呼叫官方函式庫通常是比自己重新實作更務實的選擇，除非有特殊的客製化需求。

## 三、histEqualizationNPP——直方圖統計 + 查找表(LUT)兩階段處理

```cpp
nppiHistogramEvenGetBufferSize_8u_C1R(oSizeROI, levelCount, &nBufferSize);
nppiHistogramEven_8u_C1R(pSrc, nSrcStep, oSizeROI, pHist, levelCount, lowerLevel, upperLevel, pBuffer);  // 統計影像各灰階值出現次數
// ...host端依統計結果，計算出一個「查找表（LUT）」，把原本分布不均的灰階值重新映射，讓直方圖更平坦...
nppiLUT_Linear_8u_C1R(pSrc, nSrcStep, pDst, nDstStep, oSizeROI, pValues, pLevels, nLevels);  // 套用LUT轉換到每個像素
```
直方圖等化（Histogram Equalization）是一種提升影像對比度的技巧：先統計影像中各灰階值出現的頻率（直方圖），再計算出一個映射函數（查找表，LUT），把原本集中在某個灰階範圍的像素值重新分散，讓最終輸出影像的灰階分布更接近均勻分布，視覺上呈現更好的對比度。本範例展示 NPP 典型的兩階段處理模式：先用 `nppiHistogramEven_8u_C1R()` 做統計分析，再用 `nppiLUT_Linear_8u_C1R()` 套用轉換——這種「先統計分析、再套用轉換」的兩段式流程，在 NPP 函式庫許多進階影像運算中都很常見。

## 四、cannyEdgeDetectorNPP——多步驟複合演算法封裝成單一函式呼叫

```cpp
nppiFilterCannyBorderGetBufferSize(oSizeROI, &nBufferSize);
nppiFilterCannyBorder_8u_C1R(pSrc, nSrcStep, oSrcSize, oSrcOffset, pDst, nDstStep, oSizeROI, eFilterType, eMaskSize, nLowThreshold, nHighThreshold, eNorm, eBorderType, pBuffer);
```
Canny 邊緣偵測是影像處理中經典的多步驟演算法（高斯平滑去噪 → 計算梯度強度與方向 → 非極大值抑制 → 雙閾值篩選與邊緣連接），手動實作需要串接好幾個獨立步驟。NPP 把整套 Canny 演算法封裝成**單一個函式呼叫** `nppiFilterCannyBorder_8u_C1R()`——輸入必須是單通道 8-bit 灰階影像（彩色影像需先用 `nppiColorToGray()`／`nppiRGBToGray()` 轉換），函式內部自動完成所有中間步驟，只需要設定低/高閾值等少數參數。這展示了 NPP 不只提供基礎的單一濾波函式，也把一些業界標準的**複合演算法**整套封裝起來，大幅簡化複雜影像演算法的應用門檻。

## 五、watershedSegmentationNPP + batchedLabelMarkersAndLabelCompressionNPP——Union-Find連通元件標記與分水嶺影像分割

```cpp
nppiLabelMarkersUF_8u32u_C1R_Ctx(...);          // 對二值化影像做連通元件標記（相鄰且同值的像素群組視為同一個標記區域）
nppiCompressMarkerLabelsUF_32u_C1IR(...);        // 壓縮標記編號，讓標記值變成連續整數（去除標記過程產生的編號空隙）
nppiSegmentWatershed_8u_C1IR_Ctx(...);           // 分水嶺分割：把影像梯度強度想像成地形高度，從區域極小值開始「淹水」，淹水邊界相遇處即為分割邊界
```
這兩篇範例共同圍繞**影像分割（image segmentation）**——把影像切分成若干個有意義的獨立區域。`batchedLabelMarkersAndLabelCompressionNPP` 展示基於 **Union-Find（並查集）演算法**的連通元件標記：對一張已經過某種前處理（如閾值化）的影像，把彼此相連且屬性相同的像素群組識別為同一個獨立區域，並給予唯一標記編號，`nppiCompressMarkerLabelsUF` 則進一步把這些標記編號壓縮成連續整數（標記演算法過程中常會產生編號不連續的中間結果，壓縮後更利於後續處理），同時也示範了單張影像與**批次（batch）多張影像**兩種版本的 API。`watershedSegmentationNPP` 則展示更進階的**分水嶺分割演算法**：把影像的梯度強度圖想像成地形的高度圖（邊緣處梯度大、地勢高，均勻區域梯度小、地勢低），從各個局部低點開始模擬「淹水」過程，不同淹水區域相遇形成的分水嶺即為分割邊界——這是比單純閾值化更能處理複雜形狀、相鄰但不同物件的影像分割技術，兩者常搭配使用（先做分水嶺分割，再用連通元件標記識別出的各個分割區域）。

## 六、freeImageInteropNPP——與開放原始碼影像函式庫FreeImage互通

本範例展示如何結合開放原始碼的 **FreeImage** 函式庫（負責讀取/寫入各種常見影像檔案格式，如 JPEG、PNG、BMP 等）與 NPP（負責 GPU 加速的影像運算）：用 FreeImage 把影像檔案讀入 host 端記憶體、解碼成原始像素資料，再把像素資料搬到裝置端讓 NPP 函式進行處理，處理完後再搬回 host 端用 FreeImage 寫出成檔案——這解決了「NPP 本身只處理記憶體中的原始像素資料、不負責檔案格式的編解碼」這個實務上的銜接需求，示範如何把 NPP 整合進一個完整的影像輸入/處理/輸出流程中。

## 相關筆記

- [[CUDA125-SMP-2Concepts-05-ConvolutionFilters]]（boxFilter/convolutionSeparable/convolutionTexture手寫濾波kernel教學版，與boxFilterNPP的官方函式庫版本形成直接對照）
- [[CUDA125-SMP-2Concepts-09-histogram]]（手寫直方圖統計kernel，與histEqualizationNPP呼叫NPP現成直方圖函式形成對照）
