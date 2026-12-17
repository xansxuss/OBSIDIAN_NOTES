---
title: DeepStream 6.4 Sample App 原始碼解析 - deepstream-testsr
source: /opt/nvidia/deepstream/deepstream-6.4/sources/apps/sample_apps/deepstream-testsr/deepstream_test_sr_app.c
author: NVIDIA
published:
created: 2026-12-12
description: deepstream-testsr 原始碼解析：gst-nvdssr（Smart Video Record）API實戰，雙tee（含框/不含框）分流錄影、硬體/軟體編碼器切換、RTSP來源音視訊動態pad。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/samples
tags:
  - DeepStream
  - deepstream-6.4
  - sample-code
  - Smart-Video-Record
  - gst-nvdssr
  - testsr
---

# deepstream-testsr 原始碼解析

> 檔案：`deepstream_test_sr_app.c`（約 593 行）。本篇是 [[DS640-KF-01-Smart-Video-Record]] API（`gst-nvdssr.h`）的**完整應用範例**，示範如何把 Smart Record 的 `recordbin` 插入既有管線，並支援「含 BBox 疊字」與「不含 BBox 原始串流」兩種錄影來源。

相關筆記：[[DS640-KF-01-Smart-Video-Record]]、[[DS640-SRC-04-Test4]]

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

- **video pad**：一律連到 `depay_elem`（`rtph264depay`）；若 `!bbox_enabled`，額外建立 `h264parse` 把 `tee_pre_decode` 的原始流接到 `nvdssrCtx->recordbin`——**不經過解碼/重編碼，直接錄製收到的 H.264**。
- **audio pad**：若 `!bbox_enabled` 且 `sr_mode` 允許音訊，建立 `parsebin` 接上，把解析出的音訊流接到 `nvdssrCtx->recordbin` 的 `"asink"` pad。
- 這兩條路徑都用 `gst_element_sync_state_with_parent()` 讓動態加入的元件立刻同步到 Pipeline 目前播放狀態。

### 3. `NvDsSRInitParams` 設定與 `recordbin` 掛載

```c
params.containerType = SMART_REC_CONTAINER;      // 0 = mp4
params.cacheSize = CACHE_SIZE_SEC;               // 15 秒環形快取
params.defaultDuration = SMART_REC_DEFAULT_DURATION; // 10 秒
params.callback = smart_record_callback;
params.fileNamePrefix = bbox_enabled ? "With_BBox" : "Without_BBox";
NvDsSRCreate(&nvdssrCtx, &params);
```

### 4. 含 BBox 分支：依 `enc_type` 建立不同編碼鏈

硬體編碼（`nvv4l2h264enc`）或軟體編碼（`x264enc`，需 `nvvidconv3` 的 `copy-hw=2` workaround 與 `swenc_caps` 強制 baseline profile）。

### 5. `smart_record_event_generator`：定時觸發錄影

每 `SMART_REC_INTERVAL`（7 秒）用 GLib timeout 切換一次錄影開關，呼叫 `NvDsSRStart`/`NvDsSRStop`，模擬事件觸發錄影的時機。

### 6. `smart_record_callback`：完成後寫 log

`NvDsSRRecordingInfo` 包含 session/時長/檔名等資訊，用 `GMutex` 保護對 log 檔的並發寫入。

### 7. 輸出 Sink 三選一

`sink_type`：`1`=`fakesink`、`2`=`nv3dsink`/`nveglglessink`（依 Jetson/aarch64 判斷）、`3`=`nvrtspoutsinkbin`（內建 RTSP 伺服器重新推流）。

## 三、與其他範例的關係

- 與 [[DS640-SRC-01-Test1]] 系列相比，本範例首次示範 **RTSP 即時來源** 與 **tee 分流錄影**，是理解「邊推論邊錄影」架構的範例。

## 相關筆記

- [[DS640-KF-01-Smart-Video-Record]]
- [[DS640-SRC-04-Test4]]
