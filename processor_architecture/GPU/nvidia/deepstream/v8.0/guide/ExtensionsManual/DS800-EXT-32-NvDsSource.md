---
title: "DeepStream 8.0 NvDsSourceExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsSourceExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 來源元件：單一/多來源URI、RTSP smart record、相機、測試來源與ALSA輸入
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Source
  - NVIDIA
---

DeepStream 的 source 與輸入相關元件（URI／RTSP 來源、多來源、smart record、相機、測試來源、ALSA 輸入）。

## 元件總覽

| 元件 | 基底 | 說明 |
|---|---|---|
| `NvDsSourceInfoLoader` | Component | 從 YAML 檔載入來源資訊，其他元件呼叫其方法讀取 |
| `NvDsStartSrAction` / `NvDsStopSrAction` | `INvDsAction` | 開始／停止 smart record 的連接元件，須連到觸發它的元件 |
| `NvDsSrDoneSignal` | `INvDsSignal` | 錄影完成並附上錄製檔資訊的回呼連接元件 |
| `NvDsSingleSrcInput` | `INvDsElement` | 單一來源 `NvUriSrc` bin（nvurisrcbin 外掛） |
| `NvDsSourceManipulationAction` | `INvDsAction` | 通知 `NvDsMultiSrcInput` 新增或移除來源 |
| `NvDsMultiSourceSmartRecordAction` | `INvDsAction` | 通知 `NvDsMultiSrcInput` 對特定來源開始／停止 smart record |
| `NvDsMultiSrcInput` | `INvDsElement` | 多來源元件：以 URI 清單建立多個來源，每個來源有獨立 pad |
| `NvDsMultiSrcWarpedInput` | `NvDsMultiSrcInput` | 擴充多來源，在解碼器後加 dewarper |
| `NvDsRecordAction` | `INvDsAction` | 通知 `NvDsMultiSrcInputWithRecord` 開始／停止錄影 |
| `NvDsMultiSrcInputWithRecord` | `NvDsMultiSrcInput` | 具自訂錄影功能的多來源 bin |
| `NvDsCameraSrcInput` | `INvDsElement` | `NvCameraSrc` bin（相機輸入） |
| `VideoTestSrc` / `AudioTestSrc` | `INvDsElement` | 視訊／音訊測試來源 |
| `AlsaAudioInput` | `INvDsElement` | 透過 ALSA 從音效卡讀取 |

## NvDsSingleSrcInput 參數

| 參數 | 說明 | 預設 |
|---|---|---|
| `uri` | 檔案或 RTSP 來源的 URI | — |
| `type` | 來源類型：0 auto、1 uri、2 rtsp；使用 smart record 需設為 rtsp | 0 |
| `source-id` | 輸入來源的唯一 ID | -1 |
| `gpu-id` | GPU ID | 0 |
| `cudadec-memtype` | CUDA 解碼器緩衝記憶體：0 device、1 pinned、2 unified | 0 |
| `dec-skip-frames` | 解碼時略過的 frame：0 全解、1 略過非參考、2 只解關鍵 frame | 0 |
| `drop-frame-interval` | 丟 frame 間隔，例如 5 表示解碼器每 5 個 frame 才給 1 個 | 0 |
| `num-extra-surfaces` | 解碼器最小表面數之外額外的表面數 | 1 |
| `file-loop` | EOS 後循環播放檔案；須 `type` 為 uri 且 URI 以 `file:/` 開頭 | False |
| `latency` | jitterbuffer 大小（ms），僅 RTSP | 100 |
| `rtsp-reconnect-interval` | 距離上次收到 RTSP 資料多少秒後強制重連（0 停用） | 0 |
| `select-rtp-protocol` | RTP 傳輸協定：0 rtp-multi、4 rtp-tcp | 0 |
| `udp-buffer-size` | UDP 緩衝大小（bytes），僅 RTSP | — |
| `video-out-%u` / `audio-out-%u` | `NvDsDynamicOutput`，輸出 video／audio 格式 | — |

### Smart record 參數

僅在來源類型為 RTSP 時可用，多來源元件共用：

| 參數 | 說明 | 預設 |
|---|---|---|
| `smart-record` | 0 停用、1 cloud（回應雲端訊息）、2 multi（回應 action 元件） | 0 |
| `smart-rec-mode` | 0 音視訊、1 僅視訊、2 僅音訊 | 0 |
| `smart-rec-container` | 0 MP4、1 MKV | 0 |
| `smart-rec-cache` | 快取秒數（音視訊皆適用） | 0 |
| `smart-rec-video-cache` | 視訊快取秒數；**已棄用**，改用 `smart-rec-cache` | 0 |
| `smart-rec-default-duration` | 未收到 Stop 事件時的預設錄影時長（秒） | 20 |
| `smart-rec-dir-path` | 錄製檔存放目錄 | — |
| `smart-rec-file-prefix` | 檔名前綴；每個來源應使用唯一前綴 | `Smart_Record` |
| `start-sr-action` / `stop-sr-action` / `sr-done-signal` | 對應的 action／signal 元件 handle | — |

## NvDsMultiSrcInput 與衍生元件

沿用上述單一來源的解碼、RTSP、smart record 參數（`cudadec-memtype`、`dec-skip-frames`、`drop-frame-interval`、`file-loop`、`gpu-id`、`latency`、`num-extra-surfaces`、`rtsp-reconnect-interval`、`select-rtp-protocol`、`type`、`udp-buffer-size`、`smart-rec-*`），另有：

| 參數 | 說明 | 預設 |
|---|---|---|
| `uri-list` | 以分號分隔的 URI 清單（覆寫單一來源的 `uri`） | — |
| `source-id-list` | 以分號分隔的來源 ID，須與 `uri-list` 一對一對應 | — |
| `source-info-loader` | `NvDsSourceInfoLoader` handle | — |
| `source-manip-action` | `NvDsSourceManipulationAction` handle（執行期增減來源） | — |
| `smart-record-action` / `smart-record-done-signal` | `NvDsMultiSourceSmartRecordAction`／`NvDsSrDoneSignal` | — |
| `smart-rec-status` | 目前是否正在 smart record | — |
| `peer-pad-id-same-as-source-id` | 強制下游元素的 request pad 索引等於來源 ID | False |
| `video-%u-out` / `audio-%u-out` | `NvDsMultiOutput`（每個來源一個） | — |

### NvDsMultiSrcWarpedInput 額外參數

`dewarper-config-file`（dewarper 設定檔）、`interpolation-method`（dewarper 插值方法）、`num-batch-buffers`（每個輸出 buffer 的表面數）、`num-output-buffers`（dewarper 輸出 buffer 數）。

### NvDsMultiSrcInputWithRecord 額外參數

`record-action`（`NvDsRecordAction` handle）、`record-mode`，其餘同 `NvDsMultiSrcInput`。

## NvDsCameraSrcInput

| 參數 | 說明 | 預設 |
|---|---|---|
| `type` | 介面：0 v4l2、1 nvargus | 0 |
| `v4l2-device` | V4L2 擷取裝置 | `/dev/video0` |
| `sensor-id` | 相機感測器 ID | 0 |
| `width` / `height` | 向來源要求的寬／高 | 640／480 |
| `framerate` | 向來源要求的幀率 | 30 |
| `gpu-id` | GPU ID | 0 |
| `nvbuf-memory-type` | 輸出緩衝記憶體 0–3（同其他元件） | 0 |
| `source-id` | 唯一 ID | -1 |
| `video-out` | video（I420、NV12、P010_10LE、BGRx、RGBA、GRAY8） | — |

## VideoTestSrc

GStreamer `videotestsrc` 的對應，產生測試圖樣。主要參數：`pattern`（圖樣，0）、`is-live`（False）、`num-buffers`（-1 無限）、`animation-mode`、`motion`、`flip`、`foreground-color`（4294967295）、`background-color`（4278190080）、`horizontal-speed`、`xoffset`／`yoffset`，以及 zoneplate 係數 `k0 kt kt2 kx kx2 kxt kxy ky ky2 kyt`（皆預設 0）、`blocksize`（4096）、`do-timestamp`、`timestamp-offset`、`typefind`、`video-out`。

## AudioTestSrc

GStreamer `audiotestsrc` 的對應。主要參數：`wave`（波形，0）、`freq`（頻率，440.0）、`volume`（0.8）、`samplesperbuffer`（1024）、`is-live`（False）、`num-buffers`（-1）、`tick-interval`（1000000000 ns）、`sine-periods-per-tick`（10）、`apply-tick-ramp`、`marker-tick-period`、`marker-tick-volume`、`blocksize`、`can-activate-pull`／`can-activate-push`（False／True）、`do-timestamp`、`timestamp-offset`、`typefind`、`audio-out`。

## AlsaAudioInput

| 參數 | 說明 | 預設 |
|---|---|---|
| `device` | ALSA 裝置 | `default` |
| `buffer-time` | 音訊緩衝大小（µs） | 200000 |
| `latency-time` | 每次迭代讀取的最小資料量（µs） | 10000 |
| `provide-clock` | 提供時鐘作為全域管線時鐘 | True |
| `slave-method` | 匹配主時鐘速率的演算法（2 = none） | 2 |
| `num-buffers`、`blocksize`、`do-timestamp`、`typefind`、`audio-out` | 通用 source 參數 | -1、0、False、False |

相關：[[DS800-EXT-30-NvDsSample]]（smart record 使用範例）。
