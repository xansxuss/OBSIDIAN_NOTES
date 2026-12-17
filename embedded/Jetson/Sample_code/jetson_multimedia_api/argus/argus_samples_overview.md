---
title: Jetson Multimedia API 範例解析 - argus 相機API進階範例總覽（22支）
source: jetson_multimedia_api/argus/samples/
author: NVIDIA
published:
created: 2026-12-11
description: libargus獨立相機API的22支進階範例總覽，涵蓋單張擷取、多感測器/多串流同步、EGL-CUDA-OpenGL互通、3A自動控制演算法、GStreamer整合
categorization: embedded/Jetson/Sample_code/jetson_multimedia_api
tags:
  - jetson
  - libargus
  - camera
  - cuda
  - gstreamer
  - sample-code
---

# argus/samples/——libargus 相機 API 進階範例總覽（22支）

> `argus/` 是與 `samples/`（V4L2-based 範例）**平行獨立**的一套目錄，是 libargus 相機 API 的官方原生範例集，聚焦在 [[09-13_18_camera_osd_family]] 筆記提到的 libargus 基礎架構（`CameraProvider`/`CaptureSession`/`OutputStream`/`Request`）之上，更深入地示範 ISP（Image Signal Processor）層級的進階能力——這些範例大多**不涉及硬體解碼/編碼器**，純粹聚焦在「相機感測器 → ISP 處理 → 取得影像/metadata」這段管線，與前面各篇筆記的解碼/編碼/轉碼主題互補。每支範例都遵循相同的 `CameraProvider::create()` → `createCaptureSession()` → `createOutputStream(STREAM_TYPE_EGL/BUFFER)` → `createRequest()` → `capture()/repeat()` 基礎骨架（見 [[09-13_18_camera_osd_family]]），差異主要在於**額外啟用的介面與消費端處理方式**。依主題分為六組：

## 一、基礎單張/連續擷取

- **`oneShot`**：最簡化的單張拍攝範例，呼叫一次 `capture()` 取得一張畫面即結束，是學習 libargus 基礎 API 的最佳起點（比 [[09-13_18_camera_osd_family]] 提到的 09/10/13 範例更精簡，不含 JPEG/編碼器整合）。
- **`yuvOneShot`**：同樣單張擷取，但額外示範如何設定輸出為 YUV 格式並讀取其像素內容，適合需要直接存取原始 YUV 資料（而非顯示或編碼）的場景。
- **`demosaicOutput`**：示範 ISP 的去馬賽克（demosaic，把 Bayer 濾色陣列感測器的原始資料還原成 RGB/YUV 全彩影像）輸出設定。
- **`rawBayerOutput`**：取得 ISP **處理前**的原始 Bayer 格式資料（未經去馬賽克），用於需要自行實作客製化 ISP 演算法或進行感測器原始資料分析的場景。
- **`yuvJpeg`**：結合 `CaptureMetadata` 讀取拍攝時的曝光/增益等中繼資料，並將 YUV 畫面編碼成 JPEG。

## 二、多感測器 / 多串流 / 立體同步

- **`multiStream`**：單一相機、單一 `CaptureSession`，但建立多個 `OutputStream`，示範同一次拍攝的畫面如何同時分流給多個消費端（與 [[14-17_backend_multistream_family]] 筆記提到的 `17_frontend` 多消費者架構是同一概念的 libargus 原生示範版本，規模更精簡）。
- **`multiSensor`**：透過 `cameraDevices[i]` 列舉並同時操作多顆實體相機感測器，是 [[09-13_18_camera_osd_family]] 中 `13_argus_multi_camera` 的更基礎版本。
- **`syncSensor`**：示範如何讓**兩顆相機感測器的擷取時序同步**（`cameraDevices[0]`/`cameraDevices[1]` 共用同步觸發），是立體視覺（stereo vision）應用的基礎能力。
- **`syncStereoRawReprocess`**：在 `syncSensor` 的同步擷取基礎上，進一步示範對同步取得的原始 Bayer 資料做**重新處理（reprocess）**——即先擷取原始資料存下來，之後可離線用不同 ISP 參數重新跑一次去馬賽克/影像處理，常用於立體相機校正或演算法調校時需要反覆用同一組原始資料測試不同參數的場景。
- **`syncStereoPerf.h`**（`syncStereo`/`syncStereoRawReprocess` 共用）：封裝立體同步擷取的效能量測輔助工具。

## 三、EGL / CUDA / OpenGL 零拷貝互通

- **`eglImage`**：`STREAM_TYPE_BUFFER` + `EGLImageKHR` + `glBindTexture`，示範把相機畫面映射成 EGLImage 後直接綁定成 OpenGL 紋理顯示——與 [[02-04_decode_cuda_trt_family]] 筆記中「dma-buf → EGLImage → CUDA」的模式同源，只是這裡的消費端換成 OpenGL 而非 CUDA kernel。
- **`cudaBayerDemosaic`**：`CudaBayerDemosaicKernel.cu` 自訂 CUDA kernel，直接對 ISP 處理前的原始 Bayer 資料做去馬賽克運算（取代內建 ISP 的去馬賽克，換取自訂演算法的彈性，如特殊濾色陣列排列或客製化插值演算法）。
- **`cudaHistogram`**：用 CUDA kernel 計算畫面直方圖，與下方 `histogram` 範例（使用 libargus 內建 `getBayerHistogram()`/`getRGBHistogram()`）形成「硬體 ISP 內建統計」vs.「自行用 CUDA 運算統計」的兩種實作路徑對照。
- **`openglBox`**：相機畫面映射為 OpenGL 紋理後疊加繪製簡單圖形（方框），示範 OpenGL 渲染管線與相機串流整合的基本手法。

## 四、ISP 影像品質控制與統計

- **`denoise`**：`IDenoiseSettings::setDenoiseStrength()`，調整 ISP 內建降噪演算法的強度。
- **`histogram`**：透過 `CaptureMetadata`/`IMetadata` 取得每張畫面的 `getBayerHistogram()`（ISP前）與 `getRGBHistogram()`（ISP後）統計直方圖，用於畫面品質分析或作為自訂 3A 演算法的輸入資料。
- **`bayerAverageMap`**：`IBayerAverageMap` 取得畫面分區域（grid）的平均亮度值陣列，比完整直方圖更輕量，常用於自訂自動曝光演算法的亮度評估輸入。

## 五、3A（自動曝光/白平衡）自訂演算法

- **`userAutoExposure`**：示範如何**繞過 libargus 內建的自動曝光演算法**，改由應用程式自己讀取 `bayerAverageMap`/`histogram` 統計資料，計算出曝光時間與增益值，再透過 `IAutoControlSettings` 寫回控制相機——適合需要特殊曝光策略（如針對特定場景優化）的場景。
- **`userAlternatingAutoExposure`**：在自訂自動曝光基礎上，示範**交替曝光**策略（例如連續畫面輪流用長曝光/短曝光拍攝，用於後續合成 HDR 或應對閃爍光源）。
- **`userAutoWhiteBalance`**：與自動曝光同構，但換成自訂自動白平衡（AWB）演算法，透過 `IAutoControlSettings` 設定白平衡增益。

這三支範例共同展示 libargus 的 **3A 演算法可插拔（pluggable）設計**：預設走硬體 ISP 內建演算法，但應用程式隨時可以取得原始統計資料、自行運算、再寫回控制參數，取代內建演算法——這對需要特殊畫質調校（如低光源監控、特殊色溫環境）的商業應用非常關鍵。

## 六、Metadata 與第三方整合

- **`sensorPrivateMetadata`**：讀取感測器廠商自訂的私有中繼資料（非標準 `CaptureMetadata` 欄位涵蓋的資訊，通常由感測器模組廠商定義，需搭配其技術文件解讀）。
- **`gstVideoEncode`**：示範如何將 libargus 擷取的畫面接入 **GStreamer** pipeline 進行編碼，是 libargus 與系統上既有 GStreamer-based 多媒體框架整合的範例（相較 [[01_video_encode]] 直接呼叫 [[NvVideoEncoder]]，這裡改用 GStreamer 的 element/pipeline 抽象層）。

## 相關筆記

- [[09-13_18_camera_osd_family]]（libargus 基礎架構 `CameraProvider`/`CaptureSession`/`OutputStream`，本篇所有範例的共同骨架）
- [[02-04_decode_cuda_trt_family]]（dma-buf/EGLImage 零拷貝互通模式，`eglImage`/`cudaBayerDemosaic`/`cudaHistogram` 沿用同一套手法）
- [[14-17_backend_multistream_family]]（`17_frontend` 的多消費者架構，與 `multiStream` 範例同一概念的不同抽象層級版本）
- [[elderly-care-ai-fall-detection]]（使用者的毫米波雷達+影像Pose偵測長照專案，若未來需要自訂曝光/降噪策略應對特殊場域光源，`userAutoExposure`/`denoise` 範例的手法可參考）
