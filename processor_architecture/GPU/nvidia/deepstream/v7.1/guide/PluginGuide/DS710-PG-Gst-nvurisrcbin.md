---
title: DeepStream 7.1 Gst-nvurisrcbin 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvurisrcbin.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvurisrcbin 來源 bin：包裝 uridecodebin 並加入檔案循環、RTSP 自動重連與 Smart Record，含完整 GObject 屬性。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvurisrcbin
  - RTSP
  - SmartRecord
---

# DeepStream 7.1 Gst-nvurisrcbin 插件

## 一、功能概述

包裝 `uridecodebin` 的 DeepStream 來源 bin，額外提供：
- **檔案循環播放**
- **RTSP 自動重連**
- **Smart Record**（事件觸發錄影）

輸入：URI（`file://`、`rtsp://`）；輸出：解碼後影像 buffer（通常接 `nvstreammux` 的 `sink_N`）。

> DS 7.1 起 nvurisrcbin **原始碼釋出**（見 [[DS710-RN]]）。

## 二、GObject 屬性

### 解碼

| 屬性 | 說明 | 預設 |
|------|------|------|
| `uri` | 來源 URI | — |
| `num-extra-surfaces` | 解碼器最低需求外的額外 surface | 1 |
| `gpu-id` | 解碼器與 nvvideoconvert 使用的 GPU | 0 |
| `cudadec-memtype` | 0 device、1 pinned host、2 unified | 0 |
| `dec-skip-frames` | 0 全部解碼、1 跳過非參考幀（僅 Jetson）、2 只解 key frame | 0 |
| `drop-frame-interval` | 每 N 幀輸出 1 幀（1~30） | 0 |
| `low-latency-mode` | I / IPPP 串流低延遲解碼 | false |
| `disable-audio` | 初始化時停用音訊路徑 | true |

### RTSP

| 屬性 | 說明 | 預設 |
|------|------|------|
| `select-rtp-protocol` | 0 UDP + multicast + TCP、4 僅 TCP | 0 |
| `latency` | jitterbuffer 大小（ms） | 100 |
| `udp-buffer-size` | UDP buffer（bytes） | 524288 |
| `drop-on-latency` | jitterbuffer 不超過設定延遲 | true |
| `rtsp-reconnect-interval` | 無資料多少秒後強制重連；0 停用 | — |
| `rtsp-reconnect-attempts` | 最大重連次數；-1 無限 | — |

### 檔案

| 屬性 | 說明 | 預設 |
|------|------|------|
| `file-loop` | EOS 後重新播放（URI 需以 `file:/` 開頭） | false |

### Smart Record（僅 RTSP 來源）

| 屬性 | 說明 | 預設 |
|------|------|------|
| `smart-record` | 0 停用、1 僅雲端訊息觸發、2 雲端 + 本地事件 | 0 |
| `smart-rec-dir-path` | 錄影檔目錄 | — |
| `smart-rec-file-prefix` | 檔名前綴（每路應不同） | `Smart_Record` |
| `smart-rec-cache` | 快取秒數（音訊 + 影像） | 0 |
| `smart-rec-video-cache` | **已棄用**，改用 `smart-rec-cache` | 0 |
| `smart-rec-container` | 0 MP4、1 MKV | 0 |
| `smart-rec-mode` | 0 音訊 + 影像、1 僅影像、2 僅音訊 | 0 |
| `smart-rec-default-duration` | 未收到停止事件時自動停止的秒數 | 20 |

### IPC（搭配 nvunixfdsrc）

| 屬性 | 說明 | 預設 |
|------|------|------|
| `ipc-socket-path` | 共享記憶體傳輸的 control socket | null |
| `ipc-connection-attempts` | 最大連線嘗試（-1 無限） | -1 |
| `ipc-connection-interval` | 連線嘗試間隔（µs） | 1000000 |
| `ipc-buffer-timestamp-copy` | 複製 buffer 時間戳記 | false |

### 其他

| 屬性 | 說明 | 預設 |
|------|------|------|
| `async-handling` | 處理非同步狀態變更 | true |
| `message-forward` | 轉發子元件所有訊息 | false |

## 三、RTSP 重連行為

- 最後一次收到資料後經過 `rtsp-reconnect-interval` 秒 → 強制重連
- 重連最多 `rtsp-reconnect-attempts` 次（-1 無限）
- 僅對 RTSP 來源且 interval ≠ 0 時生效

## 四、範例

```bash
gst-launch-1.0 nvurisrcbin \
  uri=file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4 \
  ! m.sink_0 nvstreammux name=m width=1280 height=720 batch-size=1 \
  ! nvmultistreamtiler ! nveglglessink

# RTSP + 自動重連 + 只用 TCP
gst-launch-1.0 nvurisrcbin uri=rtsp://192.168.1.10/stream \
  select-rtp-protocol=4 latency=200 rtsp-reconnect-interval=10 rtsp-reconnect-attempts=-1 \
  ! m.sink_0 nvstreammux name=m width=1920 height=1080 batch-size=1 live-source=1 ! ...
```

> `source-id` 等屬性官方頁面未列出，完整清單請用 `gst-inspect-1.0 nvurisrcbin`。

## 相關筆記

- [[DS710-PG-Gst-nvmultiurisrcbin]] — 多路 + REST API 版本
- [[DS800-PG-Gst-nvurisrcbin]] — DS 8.0 版本（可對照）
