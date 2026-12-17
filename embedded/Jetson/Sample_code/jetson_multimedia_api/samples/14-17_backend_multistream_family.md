---
title: Jetson Multimedia API 範例解析 - 14~17,backend（多路並行解碼/編碼/轉碼、Argus多消費者管線、整合測試後端）
source: jetson_multimedia_api/samples/14_multivideo_decode,15_multivideo_encode,16_multivideo_transcode,17_frontend,backend/
author: NVIDIA
published:
created: 2026-12-11
description: 多路並行解碼/編碼/轉碼(14/15/16,每路各自獨立pthread)、libargus單一相機來源多消費者分流架構(17_frontend)、整合decode+OSD+TRT+render的單檔測試後端(backend/v4l2_backend)
categorization: embedded/Jetson/Sample_code/jetson_multimedia_api
tags:
  - jetson
  - multi-stream
  - libargus
  - pthread
  - sample-code
---

# 14_multivideo_decode / 15_multivideo_encode / 16_multivideo_transcode / 17_frontend / backend

## 一、14/15/16——多路並行：「每路一條獨立執行緒」模式

```cpp
context_t **ctx = (context_t **)malloc(num_files * sizeof(context_t *));   // 依輸入檔案數量動態配置N份context
for (int i = 0; i < num_files; i++)
    pthread_create(&(ctx[i]->decode_thread), NULL, decode_proc, ctx[i]);   // 14: 每路各自跑一份完整的decode_proc (即00_video_decode的單路邏輯)
// 15_multivideo_encode 同構: 每路各自一份 encode_proc
// 16_multivideo_transcode: 每路同時持有 dec 與 enc 兩個物件,在同一條 transcode_thread 中先解碼再編碼
for (int i = 0; i < num_files; i++)
    pthread_create(&(ctx[i]->transcode_thread), NULL, transcode_proc, ctx[i]);
```
這三支範例的核心思路完全一致且單純：**把 [[00_video_decode]]/[[01_video_encode]] 的單路邏輯原封不動包成一個函式，每一路輸入各自配置一份獨立的 `context_t` 與硬體解碼器/編碼器物件實例，再用迴圈為每一路各自建立一條 pthread**——沒有共用任何底層硬體資源的排程邏輯，完全依賴 Jetson 硬體解碼器/編碼器本身支援的多路並行實體 instance 數（受限於晶片型號的硬體規格，如 Orin 系列支援的同時解碼路數上限）。`16_multivideo_transcode` 額外展示每路獨立的 `buffer_refill` 執行緒，負責在解碼→編碼之間搬移畫面緩衝區，形成每路三條執行緒（decode dq、encode dq、buffer refill）的小型 pipeline。

**與 [[02-04_decode_cuda_trt_family]] 的 04_video_dec_trt 之對比**：04 範例同樣多路解碼，但刻意把所有路的解碼輸出匯聚到「單一」`trtThread` 做批次推論（多對一，為了湊滿 TensorRT batch 維度）；14/15/16 這組範例則是「多對多」——每路完全獨立、互不匯聚，單純測試硬體引擎本身的多路吞吐能力。兩種是同一類問題（多路影像處理）的不同架構選擇，依「是否需要跨路共享運算資源（如GPU batch inference）」決定。

## 二、17_frontend——libargus 單一相機來源、多消費者分流架構

```cpp
UniqueObj<CameraProvider> g_cameraProvider = CameraProvider::create();
std::vector<StreamConsumer*> consumers;
VideoEncodeStreamConsumer consumer1("enc0", "output1.h265", Size2D<uint32_t>(640, 480));   // 消費者1: 編碼成H.265存檔(640x480)
VideoEncodeStreamConsumer consumer2("enc1", "output2.h265", Size2D<uint32_t>(1280, 720));  // 消費者2: 另一解析度編碼存檔
// 亦可加入 TRTStreamConsumer: 同一來源同時送進TensorRT推論

runArgusProducer(consumers);   // 單一CaptureSession產生畫面,同時分送給多個OutputStream/consumer
```
`StreamConsumer`（基底類別）/`VideoEncodeStreamConsumer`/`TRTStreamConsumer` 構成一套**生產者-消費者抽象框架**：一個相機 `CaptureSession` 作為唯一生產者（producer），可以同時建立多個 `OutputStream`，分別交給不同的消費者類別處理——有的消費者負責把畫面編碼存檔（不同解析度），有的消費者負責送進 TensorRT 做即時推論，彼此平行運作、互不干擾。`Queue.h` 提供執行緒安全佇列實作，是各消費者內部緩衝畫面用的共用元件。這是六個 numbered sample 中**抽象層級最高、最接近實際產品架構**的範例：單一相機來源、多種下游用途（錄影存檔 + AI 推論）同時進行，是監控/機器視覺應用常見的真實需求模式。

## 三、backend/v4l2_backend——單檔整合測試後端

```cpp
#include "NvVideoDecoder.h"
#include "NvEglRenderer.h"
#include "NvJpegEncoder.h"
#include "nvosd.h"
#ifdef ENABLE_TRT
#include "trt_inference.h"      // 編譯時旗標控制是否納入TensorRT推論能力
#endif
```
這支範例把 Jetson Multimedia API 中幾乎所有的主要元件串在同一支程式裡：硬體解碼（[[NvVideoDecoder]]）→ OSD 疊圖（[[09-13_18_camera_osd_family]] 提到的 NvOSD）→（編譯時選用）TensorRT 推論 → EGL 顯示 / JPEG 存檔，是整個 `samples/` 目錄中**整合度最高的單一範例**，適合作為「這些元件實際上如何串成一個完整應用」的參考範本，而非逐一學習單一 API 的教材。`ENABLE_TRT` 編譯旗標讓同一套程式碼可以在「純解碼顯示」與「解碼+AI推論」兩種模式間切換，不需要維護兩份程式碼。

## 四、unittest_samples/——四個子系統的最小單元測試

`camera_unit_sample`、`decoder_unit_sample`、`encoder_unit_sample`、`transform_unit_sample` 分別針對相機擷取、解碼、編碼、格式轉換四個子系統提供最小化的獨立測試程式，規模遠小於上述正式範例，適合用於「只想確認某個子系統本身是否正常運作」的快速排查，而非學習完整應用架構。

## 相關筆記

- [[00_video_decode]]、[[01_video_encode]]（14/15的單路邏輯基礎）
- [[02-04_decode_cuda_trt_family]]（04_video_dec_trt的「多對一批次推論」架構，與14/15/16的「多對多獨立」架構對照）
- [[09-13_18_camera_osd_family]]（libargus基礎架構、NvOSD疊圖引擎，17_frontend與backend/皆有用到）
- [[multi-stream-inference]]（使用者自己的多路推論架構構想，17_frontend的生產者-多消費者模式是值得參考的現成設計）
