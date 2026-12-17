---
title: DeepStream 8.0 Sample App 原始碼解析 - deepstream-testsr
source: /opt/nvidia/deepstream/deepstream-8.0/sources/apps/sample_apps/deepstream-testsr/deepstream_test_sr_app.c
author: NVIDIA
published:
created: 2026-12-15
description: deepstream-testsr 原始碼解析：gst-nvdssr（Smart Video Record）API 實戰，雙 tee（含框/不含框）分流錄影、硬體/軟體編碼器切換、RTSP 來源音視訊動態 pad。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/samples
tags:
  - DeepStream
  - deepstream-8.0
  - sample-code
  - Smart-Video-Record
  - gst-nvdssr
  - testsr
---

# deepstream-testsr 原始碼解析

> 檔案：`deepstream_test_sr_app.c`（約 593 行）。本篇是 [[DS800-KF-04-Smart-Video-Record]] API（`gst-nvdssr.h`）的**完整應用範例**，示範如何把 Smart Record 的 `recordbin` 插入既有管線，並支援「含 BBox 疊字」與「不含 BBox 原始串流」兩種錄影來源。

## 一、管線拓樸

```
rtspsrc → rtph264depay → tee_pre_decode ──┬→ queue → nvv4l2decoder → nvstreammux → pgie
                                           │                                          ↓
                                           │                                   nvvideoconvert → nvdsosd → nvvideoconvert2 → capsfilter → tee_post_osd ──┬→ queue → sink（顯示）
                                           │                                                                                                           └→ queue → encoder → h264parse → recordbin（含 BBox 錄影）
                                           └→ (不含 BBox 模式) h264parse → recordbin（原始串流直接錄影，不經解碼重編碼）
```

兩個 `tee`：`tee_pre_decode`（解碼前，原始 RTP depay 後的 H.264 elementary stream）與 `tee_post_osd`（OSD 疊框後，RGBA → 重新編碼）。`--bbox-enable` 參數決定接哪一條到 `recordbin`。

## 二、程式碼功能分類

### 1. 命令列選項（`GOptionEntry`）

`-e/--bbox-enable`（是否錄進偵測框）、`-c/--enc-type`（0=硬體 nvv4l2h264enc／1=軟體 x264enc）、`-s/--sink-type`（1=fakesink／2=eglsink／3=RTSP 輸出）、`-m/--sr-mode`（0=音視訊／1=純視訊／2=純音訊，僅影響不含 BBox 分支）、`-p/--pgie-type`（0=nvinfer／1=nvinferserver）。

### 2. `cb_newpad`：RTSP 來源的雙重動態 Pad 分流

`rtspsrc` 的 `pad-added` signal 可能產生 video 或 audio 的 RTP pad（依 `gst_structure_get_string(str, "media")` 判斷）：

- **video pad**：一律連到 `depay_elem`（`rtph264depay`）；若 `!bbox_enabled`，額外建立 `h264parse`（`parser_pre_recordbin`）把 `tee_pre_decode` 的原始流接到 `nvdssrCtx->recordbin`——**不經過解碼/重編碼，直接錄製收到的 H.264**，省去編解碼開銷。
- **audio pad**：若 `!bbox_enabled` 且 `sr_mode` 允許音訊，建立 `parsebin`（能自動偵測音訊編碼格式）接上，並監聽它自己的 `pad-added`（`cb_newpad_audio_parsebin`）把解析出的真正音訊流接到 `nvdssrCtx->recordbin` 的 `"asink"` pad。
- 這兩條「不含 BBox」路徑都用 `gst_element_sync_state_with_parent()` 讓動態加入的元件立刻同步到 Pipeline 目前的播放狀態（PLAYING 時動態加元件必須手動同步，否則該元件停在 NULL 狀態不會真正跑）。

### 3. `NvDsSRInitParams` 設定與 `recordbin` 掛載

```c
params.containerType = SMART_REC_CONTAINER;      // 0 = mp4
params.cacheSize = CACHE_SIZE_SEC;               // 15 秒環形快取
params.defaultDuration = SMART_REC_DEFAULT_DURATION; // 10 秒
params.callback = smart_record_callback;         // 完成後回呼
params.fileNamePrefix = bbox_enabled ? "With_BBox" : "Without_BBox";
NvDsSRCreate(&nvdssrCtx, &params);
gst_bin_add_many(GST_BIN(pipeline), nvdssrCtx->recordbin, NULL);
```
`recordbin` 是 `gst-nvdssr` 內部封裝好的 GstBin（含環形快取、檔案 sink、container muxer），呼叫 `NvDsSRCreate()` 後即可直接當一般 GStreamer 元件加入 Pipeline 並連結。

### 4. 含 BBox 分支：依 `enc_type` 建立不同編碼鏈

```c
if (bbox_enabled) {
  if (enc_type == 0) {              // 硬體編碼
    encoder_post_osd = gst_element_factory_make("nvv4l2h264enc", ...);
    link: tee_post_osd → queue_post_osd → encoder_post_osd → parser_post_osd → recordbin
  } else if (enc_type == 1) {       // 軟體編碼（x264enc）
    nvvidconv3 設定 "copy-hw"=2;    // Jetson 上 cudaMemcopy 已知問題的 workaround（程式註解明載）
    swenc_caps 限制 "video/x-h264, profile=baseline";
    link: tee_post_osd → nvvidconv3 → queue_post_osd → encoder_post_osd → swenc_caps → parser_post_osd → recordbin
  }
}
```
軟體編碼路徑多一道 `nvvidconv3`（GPU buffer → 系統記憶體，x264enc 是純 CPU 編碼器）與 `swenc_caps`（x264enc 預設可能輸出非 baseline profile，需用 capsfilter 強制）。

### 5. `smart_record_event_generator`：定時觸發錄影的範例邏輯

```c
g_timeout_add(SMART_REC_INTERVAL * 1000, smart_record_event_generator, nvdssrCtx);
...
if (ctx->recordOn) {
  NvDsSRStop(ctx, 0);
} else {
  NvDsSRStart(ctx, &sessId, START_TIME, SMART_REC_DURATION, NULL);
}
```
每 `SMART_REC_INTERVAL`（7 秒）用 GLib timeout 切換一次錄影開關，模擬真實場景中「事件觸發 → 呼叫 `NvDsSRStart`」的時機；`ctx->recordOn` 是 [[DS800-KF-04-Smart-Video-Record]] 筆記中提到的 `NvDsSRContext` 內部狀態旗標，直接讀取即可判斷目前是否正在錄影。

### 6. `smart_record_callback`：完成後寫 log

`NvDsSRRecordingInfo` 包含 `sessionId`、`containsVideo`/`containsAudio`、`width`/`height`、`channels`/`samplingRate`、`duration`、`dirpath`/`filename`，回呼中用 `GMutex` 保護對 `smart_record.log` 的寫入（多個 session 可能並發觸發回呼）。

### 7. 輸出 Sink 三選一

`sink_type`：`1`=`fakesink`（純測試吞吐量）、`2`=`nv3dsink`/`nveglglessink`（依 Jetson/aarch64 判斷，一般顯示）、`3`=`nvrtspoutsinkbin`（內建 RTSP 伺服器，重新推流輸出，固定 `bitrate=768000`、`enc-type=1`=軟體編碼）。

## 三、與其他範例的關係

- API 結構定義（`NvDsSRContext`、`NvDsSRInitParams`、回呼型別）已在 [[DS800-KF-04-Smart-Video-Record]] 詳列。
- 與 [[DS800-SRC-01-Test1]] 系列相比，本範例首次示範 **RTSP 即時來源**（而非檔案）與 **tee 分流錄影**，是理解「邊推論邊錄影」架構的範例。

## 相關筆記

- [[DS800-KF-04-Smart-Video-Record]]
- [[DS800-SRC-04-Test4]]（另一種雲端/IoT 整合路徑）
