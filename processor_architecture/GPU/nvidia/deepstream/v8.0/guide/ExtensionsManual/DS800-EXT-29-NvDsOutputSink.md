---
title: "DeepStream 8.0 NvDsOutputSinkExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsOutputSinkExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream sink 元件：NvDsFileOut/NvDsRtspOut/NvDsVideoRenderer/XvImageSink/AlsaAudioRenderer 與參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Sink
  - NVIDIA
---

DeepStream 的 sink 與輸出相關元件。

## 元件總覽

| 元件 | 說明 |
|---|---|
| `NvDsFakeSink` | 資料的黑洞（丟棄資料） |
| `NvDsFileOut` | 視訊檔案輸出 bin：`queue→nvvideoconvert→encoder→codecparse→mux→filesink` |
| `NvDsVideoRenderer` | 視訊渲染 bin：`queue→nvvideoconvert→renderer` |
| `NvDsVideoRendererPropertyController` | 控制 `NvDsVideoRenderer` 屬性的連接元件（`INvDsPropertyController`） |
| `NvDsRtspOut` | RTSP 輸出 bin：`queue→nvvideoconvert→encoder→codecparse→rtppay→udpsink` |
| `XvImageSink` | 以 Xv 為基礎的 videosink |
| `AlsaAudioRenderer` | 透過 ALSA 輸出到音效卡 |

## 編碼／輸出類共通參數

`NvDsFileOut` 與 `NvDsRtspOut` 共用：

| 參數 | 說明 | 預設（FileOut／RtspOut） |
|---|---|---|
| `bitrate` | 編碼位元率（bps） | 0 |
| `codec` | 1 h264、2 h265、3 mpeg4 | 1 |
| `enc-type` | 0 硬體、1 軟體編碼器 | 0 |
| `profile` | 0 baseline、1 main、2 high、3 main10 | 0 |
| `iframeinterval` | Intra frame 出現頻率（僅硬體編碼器） | 0／30 |
| `gpu-id` | GPU ID | 0 |
| `nvbuf-memory-type` | 0 default、1 cuda-pinned、2 cuda-device、3 cuda-unified | 0 |
| `qos` | 向上游產生 QoS 事件 | False |
| `sync` | 依時鐘同步 | False／True |
| `output-file` | 輸出檔（FileOut 用；RtspOut 也列有此參數） | — |

專屬參數：

- `NvDsFileOut`：`container`（1 mp4、2 mkv，預設 1）、`video-in`（I420、NV12、P010_10LE、BGRx、RGBA、GRAY8、GBR、RGB 等）。
- `NvDsRtspOut`：`rtsp-port`（RTSP 伺服器監聽 port，預設 8554）、`video-in`／`audio-in`（on-request 輸入，需透過 [[DS800-EXT-20-NvDsBase]] 的 `NvDsOnRequestInput`）。

## NvDsVideoRenderer

| 參數 | 說明 | 預設 |
|---|---|---|
| `video-sink` | 1 fake、2 egl、3 overlay | 2 |
| `width` / `height` | 渲染寬／高 | 0 |
| `offset-x` / `offset-y` | 水平／垂直偏移 | 0 |
| `gpu-id`、`nvbuf-memory-type`、`qos`、`sync` | 同上 | 0、0、False、True |
| `prop-controller` | 屬性控制器 | — |
| `color-range`、`conn-id`、`plane-id`、`set-mode` | 僅適用 `nvdrmvideosink`：色彩範圍（`set-mode=1` 時）、連接索引、渲染平面、視訊模式 | — |
| `video-in` | I420、NV12、P010_10LE、BGRx、RGBA、GRAY8、GBR | — |

## NvDsFakeSink

GStreamer fakesink 的對應；主要參數：

| 參數 | 說明 | 預設 |
|---|---|---|
| `sync` | 依時鐘同步 | False |
| `async` | 非同步進入 PAUSED | True |
| `dump` | 把 buffer 內容傾印到 stdout | False |
| `num-buffers` | 接受幾個 buffer 後 EOS（-1 無限） | -1 |
| `silent` | 不產生 last_message 事件 | True |
| `state-error` | 製造狀態切換錯誤：0 none、1 null-to-ready、2 ready-to-paused、3 paused-to-playing、4 playing-to-paused、5 paused-to-ready、6 ready-to-null | 0 |
| `signal-handoffs` | 釋放 buffer 前送出訊號 | False |
| `can-activate-pull` / `can-activate-push` | 可否以 pull／push 模式啟動 | False／True |
| `drop-out-of-segment` | 丟棄 segment 外的 buffer | True |
| 其餘 | `blocksize`（4096）、`enable-last-sample`（True）、`max-bitrate`、`max-lateness`（-1）、`qos`、`render-delay`、`throttle-time`、`ts-offset` | — |

## XvImageSink

X Video 顯示 sink，主要參數：

| 類別 | 參數（預設） |
|---|---|
| 顯示 | `display`（X Display 名稱）、`device`（視訊轉接器編號，0）、`double-buffer`（False）、`synchronous`（False，僅供除錯） |
| 影像調整 | `brightness`、`contrast`、`hue`、`saturation`（皆 0） |
| 縮放／邊框 | `force-aspect-ratio`（True）、`draw-borders`（True）、`pixel-aspect-ratio` |
| 覆蓋 | `colorkey`（526352）、`autopaint-colorkey`（True） |
| 事件 | `handle-events`（True）、`handle-expose`（True） |
| 同步／品質 | `sync`（True）、`qos`（True）、`max-lateness`（5000000）、`processing-deadline`（15000000）、`show-preroll-frame`（True）、`async`（True） |
| 其他 | `blocksize`、`enable-last-sample`、`max-bitrate`、`render-delay`、`throttle-time`、`ts-offset`、`in` |

## AlsaAudioRenderer

| 參數 | 說明 | 預設 |
|---|---|---|
| `device` | ALSA 裝置（`asound` 設定檔中定義） | `default` |
| `buffer-time` | 音訊緩衝大小（µs），即 sink 回報的最小延遲 | 200000 |
| `latency-time` | 每次迭代寫入的最小資料量（µs） | 10000 |
| `alignment-threshold` | 時間戳對齊門檻（ns） | 40000000 |
| `discont-wait` | 建立不連續點前等待的時間（ns） | 1000000000 |
| `drift-tolerance` | 時鐘漂移容忍（µs） | 40000 |
| `slave-method` | 匹配主時鐘速率的演算法：0 resample、1 skew、2 none、3 custom | 1 |
| `provide-clock` | 提供時鐘作為全域管線時鐘 | True |
| `processing-deadline` | 最大處理期限（ns） | 20000000 |
| `sync`、`async`、`qos`、`audio-in` 等 | 與其他 sink 同義 | — |
