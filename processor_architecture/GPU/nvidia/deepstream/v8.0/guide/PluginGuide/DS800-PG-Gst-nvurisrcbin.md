---
title: "DeepStream 8.0 Plugin Guide — Gst-nvurisrcbin"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvurisrcbin.html
author:
published:
created: 2026-11-20
description: Gst-nvurisrcbin URI 來源插件的解碼設定、RTSP 重連、循環播放與智慧錄影屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvurisrcbin
  - 來源插件
  - RTSP
---

## 功能概述

Gst-nvurisrcbin 是 `uridecodebin` 的包裝（GstBin），額外提供循環播放、RTSP 自動重連與智慧錄影（Smart Record）功能，是建立單路 AI 分析 pipeline 的標準來源元件。

**典型 pipeline**：
```
nvurisrcbin → nvstreammux（需設定 width/height/batch-size）→ nvmultistreamtiler → nveglglessink
```

---

## 主要屬性

### 解碼與硬體
| 屬性 | 說明 | 預設值 |
|------|------|--------|
| `gpu-id` | GPU 裝置 ID | 0 |
| `num-extra-surfaces` | 額外解碼 surface 數量 | 1 |
| `cudadec-memtype` | CUDA 解碼緩衝記憶體類型（0 裝置、1 Pinned、2 Unified） | 0 |
| `drop-frame-interval` | 丟幀間隔（1–30，0 停用） | 0 |
| `dec-skip-frames` | 跳幀策略（0 全解、1 跳非參考幀、2 僅關鍵幀）；`=1` 僅 Jetson | 0 |

### RTSP 連線
| 屬性 | 說明 | 預設值 |
|------|------|--------|
| `select-rtp-protocol` | RTP 傳輸協定（0 UDP/多播/TCP、4 僅 TCP） | 0 |
| `rtsp-reconnect-interval` | 無資料後強制重連秒數（0 停用） | 0 |
| `rtsp-reconnect-attempts` | 最大重連次數（-1 無限） | -1 |
| `latency` | Jitterbuffer 大小（毫秒） | 100 |
| `udp-buffer-size` | UDP 緩衝區大小（bytes） | 524288 |

### 循環播放
| 屬性 | 說明 |
|------|------|
| `file-loop` | 檔案 EOS 後是否循環（僅 `file://` URI） |

### 智慧錄影（Smart Record）
| 屬性 | 說明 |
|------|------|
| `smart-record` | 0 停用、1 雲端訊息觸發、2 雲端與本地皆可觸發（需 RTSP 來源） |
| `smart-rec-dir-path` | 錄影儲存目錄 |
| `smart-rec-file-prefix` | 錄影檔名前綴 |
| `smart-rec-cache` | 音視訊快取秒數（取代已棄用的 `smart-rec-video-cache`） |
| `smart-rec-container` | 容器格式（MP4 或 MKV，預設 MP4） |
| `smart-rec-mode` | 錄製內容（音視訊、僅視訊、僅音訊） |
| `smart-rec-default-duration` | 未收到停止事件時的預設錄製秒數 | 20 |

### 其他
| 屬性 | 說明 |
|------|------|
| `disable-audio` | 停用音訊解碼 |
| `low-latency-mode` | 低延遲模式 |
| `async-handling` | 非同步狀態處理 |
| `drop-on-latency` | 超過 latency 閾值時丟棄 buffer |
| `message-forward` | 轉發 bus 訊息 |
| `ipc-socket-path` | nvunixfdsrc 共享記憶體 socket 路徑 |
| `ipc-connection-attempts` | IPC 連線重試次數 |

---

## 使用注意

- `file-loop` 僅適用於 `file://` URI，非 RTSP
- `smart-record` 相關屬性僅適用於 RTSP 來源
- `smart-rec-video-cache` 已棄用，改用 `smart-rec-cache`
- `dec-skip-frames=1` 為 Jetson 平台專用

---

## 相關筆記

- [[DS800-PG-Gst-nvmultiurisrcbin]] — 多 URI 來源管理（整合此插件）
- [[DS800-PG-Gst-nvstreammux]] — 串流多工插件（下游）
