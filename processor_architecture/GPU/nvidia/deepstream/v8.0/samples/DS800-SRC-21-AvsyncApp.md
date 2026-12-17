---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-avsync
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-avsync/deepstream_avsync_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-avsync-app 原始碼解析：audiomixer混音多路音訊、nvdsasr Riva語音辨識疊字、RTSP/RTMP輸出的音視訊同步管線，fakesrc防卡死與max-latency調校
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - AudioMixer
  - nvdsasr
  - RTSP
  - RTMP
---

# deepstream-avsync-app 原始碼解析

> 檔案：`deepstream_avsync_app.c`（約 52KB，全系列除 `deepstream-app`/`test5` 外最大的單檔範例）。示範多路輸入的**音視訊同步**：視訊走 `nvstreammux` 批次推論＋tiler，音訊走 `audiomixer` 混音，並串接 `nvdsasr`（NVIDIA Riva 語音辨識）把語音轉文字疊加到畫面上，最後輸出到 RTSP 或 RTMP（可直接推流 YouTube Live）。

## 一、管線拓樸（簡化）

```
(每路) uridecodebin3 ─┬─ video: queue → nvstreammux → pgie → tiler → nvdsosd(疊ASR文字) → encoder → rtsp/rtmp sink
                       └─ audio: queue → [fakesrc(is-live) 墊場] → audiomixer ─┬─ queue→nvdsasr(Riva辨識)
                                                                                └─ queue→audioconvert→encoder → rtsp/rtmp sink
```

視訊與音訊走兩條獨立子管線，分別批次化（`nvstreammux`）與混音（`audiomixer`），語音辨識結果透過共用的 `nvosd_sink_pad_buffer_probe()` 疊加回視訊畫面，是本系列唯一同時處理音訊與視訊兩種媒體流並做跨流同步輸出的範例。

## 二、程式碼功能分類

### 1. `audiomixer` 元件——多路音訊混音

```c
audiomixer = gst_element_factory_make("audiomixer", "audio-mixer");
g_object_set(G_OBJECT(audiomixer), "latency", 250000000, NULL);   // 250ms
```
`audiomixer` 是 GStreamer 標準元件（非 NVIDIA 專屬），把所有來源各自解碼出的音訊 pad 混合成單一輸出流；`latency` 設為 250ms，與 README 註記的「RTMP 來源到 `nvstreammux` 的最大延遲約 250ms」相呼應，確保音訊緩衝足以等到最慢來源的資料到齊。

### 2. `fakesrc(is-live=TRUE)` 墊場——避免 RTMP 來源卡死整條混音鏈

```c
fakesrc = gst_element_factory_make("fakesrc", "fakesrc");
g_object_set(G_OBJECT(fakesrc), "is_live", true, NULL);
g_object_set(G_OBJECT(fakesrc), "num-buffers", 0, NULL);
amixer_sinkpad = gst_element_request_pad_simple(audiomixer, pad_name);
gst_pad_link(fakesrc_srcpad, amixer_sinkpad);
```
README 第 5 點特別說明此設計動機：RTMP 來源（`rtmpsrc`）**不是** GStreamer 認定的 live source，若其中一路資料暫時不可用，`audiomixer` 可能因等待該路而整體卡住；解法是額外接一路 `fakesrc`（`is-live=TRUE`、`num-buffers=0` 表示不產生任何實際資料但維持「活躍」狀態）掛到 `audiomixer`，讓混音器始終有至少一路標記為 live 的輸入，避免整體停滯。這是處理「非即時來源混入即時管線」的典型 workaround。

### 3. `nvdsasr`——透過 customlib 介接 Riva gRPC 語音辨識服務

```c
nvasr = gst_element_factory_make ("nvdsasr", asr_name);
g_object_set (G_OBJECT (nvasr), "config-file", "riva_asr_grpc_jasper_conf.yml", NULL);
g_object_set (G_OBJECT (nvasr), "customlib-name", "libnvds_riva_asr_grpc.so", NULL);
g_object_set (G_OBJECT (nvasr), "create-speech-ctx-func", "create_riva_asr_grpc_ctx", NULL);
```
`nvdsasr` 本身是通用殼層，實際與 Riva ASR 服務的 gRPC 溝通邏輯由 `customlib-name` 指定的外部函式庫（`libnvds_riva_asr_grpc.so`）實作，`create-speech-ctx-func` 指定該函式庫對外暴露的上下文建立函式名稱——這是 DeepStream「customlib 外掛」模式的典型用法：核心元件只定義介面，實際演算法／外部服務整合放在獨立函式庫中動態載入。README 詳列了部署 Riva Jasper streaming ASR 模型倉庫的完整步驟（NGC 下載、riva-build/riva-deploy 轉換、Docker 啟動 ASR 服務），凸顯此範例依賴的外部服務相當重。

### 4. 執行期熱鍵控制 ASR 開關（README 第 14 點）

README 說明可在執行期按 `d`/`e` 鍵即時停用／啟用 ASR（對應 `nvosd_sink_pad_buffer_probe()` 內部的狀態切換，在原始碼中以鍵盤事件迴圈實作，模式與 [[DS800-SRC-20-AudioApp]] 的 `event_thread_func`／`kbhit()` 寫法相同），並提醒 Riva 的 ASR 模型設定（`config.pbtxt` 的 `max_sequence_idle_microseconds`）會限制 ASR 可被停用的最長時間，超過此時限後需要重新建立語音上下文。

### 5. 輸出目的地二選一：RTSP server bin vs RTMP sink

```c
if (!gst_element_link_many(audiomixer, rtspoutsinkbin, NULL)) { ... }
// 另一分支（RTMP）：audiomixer → aq1 → audio_convert → aq2 → audio_enc → aq3 → audioparser → flvmux → rtmpsink
```
命令列第三個參數（`1`/`0`）決定輸出走 RTSP（`rtspoutsinkbin`，供本地 `rtsp://localhost:8554/ds-test` 拉流）或 RTMP（走 `audioconvert→encoder→flvmux→rtmpsink`，可直接推送到 YouTube Live 等平台）。兩種模式共用同一條前端解碼／混音／辨識鏈，只在輸出端分岔。

### 6. 硬體／軟體編碼器切換（`enc-type`）

命令列 `enc-type 0`（硬體 V4L2 編碼器）／`1`（軟體編碼器，README 註明僅驗證過 `x264enc`）對應 [[DS800-EXT-35-NvDsTranscode]] 的 `NvDsH264Encoder`／`NvDsH265Encoder` 元件層級參數，用於沒有硬體編碼器的平台（純 CPU 編碼）。

## 三、與其他範例的關係

- RTMP 輸出、硬體/軟體編碼切換的元件參數詳見 [[DS800-EXT-35-NvDsTranscode]]、[[DS800-EXT-29-NvDsOutputSink]]（`NvDsRtspOut`）。
- 執行期鍵盤事件迴圈樣板同 [[DS800-SRC-20-AudioApp]]。
- 音訊相關 User Meta（事件訊息）處理方式可對照 [[DS800-SRC-20-AudioApp]]（本範例未深入音訊 meta，著重在混音拓樸與 ASR 整合）。

## 相關筆記

- [[DS800-SRC-20-AudioApp]]
- [[DS800-EXT-29-NvDsOutputSink]]
- [[DS800-EXT-35-NvDsTranscode]]
