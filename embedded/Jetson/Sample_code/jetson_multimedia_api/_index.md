---
title: Jetson Multimedia API 筆記總索引
source: jetson_multimedia_api/
author:
published:
created: 2026-12-11
description: Jetson Multimedia API 核心類別與19支samples/範例+22支argus/範例的完整整理索引，涵蓋解碼/編碼/CUDA互通/TensorRT/相機/多路並行
categorization: embedded/Jetson/Sample_code/jetson_multimedia_api
tags:
  - jetson
  - multimedia-api
  - index
---

# Jetson Multimedia API 筆記總索引

本資料夾整理 NVIDIA Jetson Linux `jetson_multimedia_api`（`/opt/nvidia/jetson_multimedia_api` 或獨立下載包）的核心類別原始碼解析，以及 `samples/`（19支 V4L2-based 範例）與 `argus/`（22支 libargus 相機API範例）的應用層整理。

## 一、common/——跨範例共用基礎類別

| 筆記 | 內容 |
|---|---|
| [[NvElement_基底類別架構分析]] | 所有 V4L2 封裝類別的共同基底 |
| [[NvV4l2Element]] | V4L2 裝置節點操作的核心封裝 |
| [[NvV4l2ElementPlane]] | M2M 裝置 output/capture plane 操作封裝 |
| [[NvBuffer類別解析]] | dma-buf/NvBuffer 記憶體管理 |
| [[NvElementProfiler]] | 內建效能統計（FPS/延遲）工具 |
| [[NvEglRenderer與GPU記憶體渲染]] | EGL 顯示渲染器 |

## 二、核心解碼/編碼類別 + 基礎範例

| 筆記 | 內容 |
|---|---|
| [[NvVideoDecoder]] | V4L2 M2M 硬體解碼器封裝（NVDEC），output plane=壓縮輸入、capture plane=YUV輸出 |
| [[00_video_decode]] | 完整解碼主程式：動態解析度事件、blocking/non-blocking I/O、AV1 MVC |
| [[NvVideoEncoder]] | V4L2 M2M 硬體編碼器封裝（NVENC），plane語意與解碼器相反 |
| [[01_video_encode]] | 完整編碼主程式：DQ Thread Callback驅動模式、RPS/ROI/GDR進階特性 |

## 三、samples/——應用層範例家族（依主題分組）

| 筆記 | 涵蓋範例 | 主題 |
|---|---|---|
| [[02-04_decode_cuda_trt_family]] | 02_video_dec_cuda, 03_video_cuda_enc, 04_video_dec_trt | dma-buf↔EGLImage↔CUDA零拷貝互通、多路解碼直接餵入TensorRT批次推論 |
| [[05-08_jpeg_convert_drm_family]] | 05_jpeg_encode, 06_jpeg_decode, 07_video_convert, 08_video_dec_drm | 硬體JPEG編解碼、NvBufSurf格式轉換/縮放/翻轉、DRM/KMS無頭顯示+HDR metadata |
| [[09-13_18_camera_osd_family]] | 09/10/13_argus_*, 11_video_osd, 12/18_v4l2_camera_cuda* | libargus相機基礎架構(EGL/Buffer stream)、多感測器、V4L2 UVC相機、NvOSD疊圖 |
| [[14-17_backend_multistream_family]] | 14/15/16_multivideo_*, 17_frontend, backend/ | 多路並行解碼/編碼/轉碼、libargus單一相機多消費者架構、整合測試後端 |
| （`unittest_samples/`） | camera/decoder/encoder/transform_unit_sample | 四個子系統的最小單元測試（未另立筆記，規模小、用途為快速排查） |

## 四、argus/——libargus 獨立相機API範例

| 筆記 | 涵蓋範例 | 主題 |
|---|---|---|
| [[argus_samples_overview]] | 22支範例全覽 | 單張擷取、多感測器/立體同步、EGL-CUDA-OpenGL互通、ISP影像品質統計、3A自訂演算法、GStreamer整合 |

## 五、跨主題知識脈絡

- **零拷貝記憶體模型**：`dma-buf fd → NvBufSurface → EGLImage → CUDA/OpenGL` 這套映射模式貫穿 [[02-04_decode_cuda_trt_family]]、[[09-13_18_camera_osd_family]]（12/18範例）、argus的`eglImage`/`cudaBayerDemosaic` ——理解一次即可應用於解碼輸出、相機擷取輸出、編碼輸入三種場景。
- **V4L2 M2M plane語意鏡像**：解碼器「output進壓縮、capture出YUV」與編碼器「output進YUV、capture出壓縮」互為鏡像，是閱讀 [[NvVideoDecoder]]/[[NvVideoEncoder]] 原始碼時最容易混淆之處，已在 [[NvVideoEncoder]] 筆記整理成對照表。
- **多路並行的兩種架構**：「多對多獨立」（[[14-17_backend_multistream_family]] 的14/15/16，各路互不匯聚）vs.「多對一批次」（[[02-04_decode_cuda_trt_family]] 的04_video_dec_trt，匯聚成TensorRT batch）——依是否需要跨路共享GPU運算資源決定，可對照使用者自己的 [[multi-stream-inference]] 構想。
- **libargus 與 V4L2 M2M 的橋接**：[[09-13_18_camera_osd_family]] 的 `10_argus_camera_recording`（`IBufferOutputStream::acquireBuffer()` 直接餵給 `NvVideoEncoder`）是兩套API唯一直接橋接之處，其餘範例各自獨立運作於自己的API體系內。

## 六、延伸應用對照

- [[hw-decode-pipeline]]（使用者規劃的跨dGPU/iGPU硬體解碼pipeline主框架）
- [[project-556-ai-alert]]（YOLOv8多路推論告警系統，NvOSD疊圖/多路推論架構可直接參考）
- [[elderly-care-ai-fall-detection]]（長照跌倒偵測系統，argus的3A自訂演算法範例可用於特殊場域光源調校）
- [[rk3588-mpp-player]]、[[rk3588-rga-warpaffine]]（RK3588平台的對應硬解/硬體後處理方案，可與Jetson平台互相對照理解不同SoC廠商的設計哲學異同）
