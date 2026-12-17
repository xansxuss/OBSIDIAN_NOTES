---
title: DeepStream 7.1 Extensions Manual - NvDsSourceExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsSourceExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 輸入元件：NvDsSingleSrcInput、NvDsMultiSrcInput（執行期增刪 / Smart Record / Warped / WithRecord）、相機、測試源、ALSA 與相關 action / signal。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Source
  - SmartRecord
---

# DeepStream 7.1 NvDsSourceExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `a632d022-3425-4848-9074-e6483ef74366` |
| 版本 | 1.6.0 |

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsSourceInfoLoader` | Component | 從 YAML 載入來源資訊（`source-info-file`） |
| `NvDsSingleSrcInput` | INvDsElement | 單一來源（nvurisrcbin） |
| `NvDsMultiSrcInput` | INvDsElement | 多來源，可執行期增刪 |
| `NvDsMultiSrcWarpedInput` | NvDsMultiSrcInput | 解碼後加 dewarper |
| `NvDsMultiSrcInputWithRecord` | NvDsMultiSrcInput | 自訂錄影功能 |
| `NvDsCameraSrcInput` | INvDsElement | 相機（V4L2 / Argus） |
| `VideoTestSrc` / `AudioTestSrc` | INvDsElement | 測試源 |
| `AlsaAudioInput` | INvDsElement | ALSA 錄音 |
| `NvDsStartSrAction` / `NvDsStopSrAction` | INvDsAction | 開始 / 停止 smart record |
| `NvDsSrDoneSignal` | INvDsSignal | 錄影完成回報檔案資訊 |
| `NvDsSourceManipulationAction` | INvDsAction | 通知 MultiSrcInput 增刪來源 |
| `NvDsMultiSourceSmartRecordAction` | INvDsAction | 對指定來源啟停 smart record |
| `NvDsRecordAction` | INvDsAction | 通知 WithRecord 錄影 |

## NvDsSingleSrcInput

| 參數 | 預設 | 說明 |
|------|------|------|
| `uri` | — | 檔案或 RTSP |
| `type` | 0 | 0 auto、1 uri、2 rtsp |
| `source-id` | -1 | 來源 ID |
| `gpu-id` | 0 | |
| `cudadec-memtype` | 0 | 0 device、1 pinned、2 unified |
| `dec-skip-frames` | 0 | 0 全部、1 非參考、2 只 key |
| `drop-frame-interval` | 0 | |
| `num-extra-surfaces` | 1 | |
| `file-loop` | False | 檔案循環 |
| `latency` | 100 | RTSP jitterbuffer（ms） |
| `rtsp-reconnect-interval` | 0 | 無資料幾秒後重連 |
| `select-rtp-protocol` | 0 | 0 multi、4 TCP |
| `udp-buffer-size` | — | |
| `smart-record` | 0 | 0 關、1 雲端、2 multi（RTSP only） |
| `smart-rec-cache` | 0 | 快取秒數 |
| `smart-rec-container` | 0 | 0 MP4、1 MKV |
| `smart-rec-default-duration` | 20 | 無 Stop 時自動停止 |
| `smart-rec-dir-path` / `smart-rec-file-prefix` | — / Smart_Record | 輸出 |
| `smart-rec-mode` | 0 | 0 av、1 video、2 audio |
| `start-sr-action` / `stop-sr-action` / `sr-done-signal` | — | 連接元件 |
| `video-out-%u` / `audio-out-%u` | — | NvDsDynamicOutput |

## NvDsMultiSrcInput（另有）

`uri-list`（分號分隔）、`source-id-list`（與 uri-list 一一對應）、`peer-pad-id-same-as-source-id`（False）、`source-info-loader`、`source-manip-action`、`smart-record-action`、`smart-record-done-signal`、`smart-rec-status`、`video-%u-out` / `audio-%u-out`（NvDsMultiOutput）

- **WarpedInput** 多：`dewarper-config-file`、`interpolation-method`、`num-batch-buffers`、`num-output-buffers`
- **WithRecord** 以 `record-action`、`record-mode`（0 none、1 video、2 snapshot）、`pre-event-rec-time` 取代 smart-record 系列

## NvDsCameraSrcInput

`type`（0 v4l2、1 nvargus）、`v4l2-device`（/dev/video0）、`sensor-id`（0）、`width`（640）、`height`（480）、`framerate`（30）、`source-id`、`gpu-id`、`nvbuf-memory-type`、`video-out`

## 測試源 / ALSA

| 元件 | 主要參數 |
|------|---------|
| VideoTestSrc | `pattern`（0~24，0 smpte、18 ball）、`is-live`、`num-buffers`、`animation-mode`、`motion`、前景 / 背景色 |
| AudioTestSrc | `wave`（0 sine … 12 violet-noise）、`freq`（440）、`volume`（0.8）、`is-live`、`samplesperbuffer`（1024） |
| AlsaAudioInput | `device`（default）、`buffer-time`（200000）、`latency-time`（10000）、`slave-method`（2 skew） |

## 相關筆記

- [[DS710-PG-Gst-nvurisrcbin]]
- [[DS710-KF-04-Smart-Video-Record]]
