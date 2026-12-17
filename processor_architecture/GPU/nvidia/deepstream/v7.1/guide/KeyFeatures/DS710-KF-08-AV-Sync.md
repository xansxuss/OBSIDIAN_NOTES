---
title: DeepStream 7.1 AV Sync in DeepStream
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_AVSync.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 音視訊同步（Alpha）：RTMP/RTSP/檔案輸入輸出參考管線、nvstreammux sync-inputs / max-latency 與 audiomixer 設定要點。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-7.1
  - AVSync
  - RTMP
---

# DeepStream 7.1 AV Sync

> ⚠️ 7.1 本頁拒絕自動擷取，依 6.x / 9.0 同章節（內容一致）整理。

## 一、概述

- DS 6.0 起支援音視訊同步，目前為 **Alpha**
- 典型場景：多路影音輸入 → 影像批次推論 + 拼接，音訊以 `audiomixer` 混音 → 一起編碼推 RTMP / RTSP / 存檔

## 二、設定要點

| 項目 | 說明 |
|------|------|
| `nvstreammux sync-inputs=1` | 以時間戳記同步輸入 |
| `max-latency=250000000`（250 ms） | RTMP 來源到 mux 所需最大延遲；音訊路徑 `audiomixer` 設相同值，可依需求調整 |
| `fakesrc is-live=true → audiomixer` | RTMP 來源**不是 live source**，加一個 live fakesrc 確保任一路沒資料時也不會中斷 |
| sink | `rtmpsink async=0 qos=0 sync=1` |
| 音訊格式 | 各路音訊編碼設定（取樣率等）必須一致，否則 audiomixer 會 crash |
| RTSP 輸出 | `rtsp://<host_ip>:8554/ds-test` |
| 新版 mux | 管線前加 `USE_NEW_NVSTREAMMUX=yes` |

## 三、參考管線（FILE / RTMP IN → RTMP OUT，舊版 mux）

```bash
gst-launch-1.0 \
  uridecodebin3 uri=$input1 name=demux1 ! queue ! nvvideoconvert ! "video/x-raw(memory:NVMM)" ! mux1.sink_0 \
  nvstreammux name=mux1 batch-size=2 max-latency=250000000 batched-push-timeout=33333 \
              width=1920 height=1080 sync-inputs=1 \
  ! queue ! nvmultistreamtiler width=480 height=360 ! nvvideoconvert ! "video/x-raw(memory:NVMM)" \
  ! nvv4l2h264enc ! h264parse ! queue ! flvmux name=mux streamable=true \
  ! rtmpsink location=$output async=0 qos=0 sync=1 \
  uridecodebin3 uri=$input2 name=demux2 ! queue ! nvvideoconvert ! "video/x-raw(memory:NVMM)" ! mux1.sink_1 \
  demux1. ! queue ! audioconvert ! mixer.sink_0 \
  audiomixer name=mixer latency=250000000 ! queue ! avenc_aac ! aacparse ! queue ! mux. \
  demux2. ! queue ! audioconvert ! mixer. \
  fakesrc num-buffers=0 is-live=1 ! mixer. -e
```

其他變體：FILE_IN→RTSP_OUT（改用 `nvrtspoutsinkbin`）、RTSP_IN→RTMP_OUT、搭配 ASR（nvdsasr）的 AVSync + 語音辨識管線。

## 四、測試用 RTMP / RTSP 伺服器

官方頁面「Setup for RTMP/RTSP Input streams for testing」說明以本機 RTMP 伺服器（如 nginx-rtmp）推送測試串流後再作為輸入。

## 相關筆記

- [[DS710-PG-Gst-nvstreammux-New]] — sync-inputs / max-latency 調校
- [[DS710-SA-01-C-Sample-Apps]] — `deepstream-avsync-app`
