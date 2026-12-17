---
title: DeepStream 8.0 Gst-nvstreammux New 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvstreammux2.html
author: NVIDIA
published:
created: 2026-12-11
description: 新版Gst-nvstreammux：啟用方式、與舊版差異、mux設定檔參數(fps控制、adaptive batching)、live/file來源調校與已知限制。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvstreammux
  - batching
  - 音視訊同步
---

# DeepStream 8.0 Gst-nvstreammux New 插件

## 一、功能概述

- 將多路輸入組成批次，附加 `NvDsBatchMeta`（每幀來源、原始解析度、PTS）
- 支援執行期增減來源、NTP 時間戳記、**音訊與影像批次化**
- **不會**把輸入縮放 / 色彩轉換成單一解析度（與舊版最大差異）

### 啟用方式

```bash
export USE_NEW_NVSTREAMMUX=yes
```

| 方向 | 內容 |
|------|------|
| 輸入 | 任意數量來源的 NV12/RGBA 影像、mono S16LE/F32LE 音訊 |
| 輸出 | 批次 `NvBufSurface`（影像）或 `NvBufAudio`（音訊）+ `GstNvBatchMeta` |

## 二、GObject 屬性

| 屬性 | 說明 | 預設 |
|------|------|------|
| `batch-size` | 每批最大幀數 | — |
| `batched-push-timeout` | 第一個 buffer 抵達後等待時間（µs） | — |
| `num-surfaces-per-frame` | 每幀最多 surface 數（dewarper 用途需 > 1） | 1 |
| `config-file-path` | mux 設定檔路徑（絕對或相對於 app 設定檔） | — |
| `sync-inputs` | 強制輸入時間戳記同步 | 0 |
| `max-latency` | 上游最大延遲（ns）；`sync-inputs=1` 時超過者丟棄 | 0 |
| `frame-duration` | 輸入幀間隔（ms）供 NTP 修正；0 由 PTS 推算、-1 停用 | -1 |
| `drop-pipeline-eos` | 所有 sink pad EOS 時是否往下游送 EOS（實驗性） | 0 |
| `attach-sys-ts` | NTP 模式：系統時間 / RTCP Sender Report | — |

## 三、與舊版差異

| 舊版屬性 | 新版 |
|----------|------|
| `batch-size`、`num-surfaces-per-frame`、`batched-push-timeout`、`attach-sys-ts`、`sync-inputs`、`max-latency` | 保留 |
| `width`、`height`、`enable-padding`、`gpu-id` | **不支援**（縮放與色彩轉換已棄用） |
| `live-source` | 棄用 |
| `nvbuf-memory-type`、`buffer-pool-size` | 不適用 |
| — | 新增 `config-file-path` |

## 四、mux 設定檔

### `[property]`

| 參數 | 說明 | 預設 |
|------|------|------|
| `algorithm-type` | 批次演算法；1 = 優先權相同時 round-robin，否則高優先權串流先批次 | 1 |
| `batch-size` | 期望批次大小，會覆蓋插件屬性 | 1，或 adaptive-batching=1 時 = 來源數 |
| `overall-max-fps-n` / `-d` | 最大輸出幀率（需 ≥ min-fps，即使 max-fps-control=0） | 120/1 |
| `overall-min-fps-n` / `-d` | 最小輸出幀率，決定批次組成逾時 | 5/1 |
| `max-same-source-frames` | 同一來源每批最多幀數（與 `max-num-frames-per-batch` 取小） | 1 |
| `adaptive-batching` | 啟用時 batch-size = sink pad 數 × num-surfaces-per-frame | 1 |
| `max-fps-control` | 啟用時將輸出幀率限制在 overall-max-fps | 0 |

### 範例

```ini
[property]
algorithm-type=1
batch-size=4
overall-max-fps-n=120
overall-max-fps-d=1
overall-min-fps-n=30
overall-min-fps-d=1
max-same-source-frames=1
adaptive-batching=1
```

## 五、調校建議

| 情境 | 建議 |
|------|------|
| 多來源幀率不同 | `overall-min-fps` 設為**最高**來源幀率，否則會以最慢串流速度組批並增加延遲 |
| 幀率會變動 | 用預期最高幀率設 `overall-min-fps` |
| 檔案來源（音視訊混合） | `sync-inputs=1` 並調整 `max-latency`，讓同一來源的音訊與影像一起流動 |
| RTMP / RTSP | `sync-inputs=1` + 非 0 `max-latency` |
| 下游 flvmux / qtmux | 其 `latency` 設為 muxer `max-latency` 的約 **2 倍** |
| Sink 元件 | 設 `async=0` 避免狀態切換卡住 |

## 六、事件

| 事件 | 時機 |
|------|------|
| `GST_NVEVENT_PAD_ADDED` | 收到新來源的 buffer（帶來源 ID） |
| `GST_NVEVENT_PAD_DELETED` | 移除 sink pad（帶來源 ID） |
| `GST_NVEVENT_STREAM_EOS` | 單一來源 EOS |

定義於 `sources/includes/gst-nvevent.h`。

## 七、已知限制

| 問題 | 說明 / 解法 |
|------|-------------|
| 不自動縮放 / 轉換格式 | 在每個 sink pad 前加 `nvvideoconvert` + capsfilter 統一 caps |
| 串接 muxer | pad index 必須唯一；下游 instance 關閉 adaptive-batching |
| gst-inspect 顯示舊資訊 | 刪除 `~/.cache/gstreamer-1.0/registry.x86_64.bin` 後重跑；8.0 文件仍列此為已知問題 |

## 相關筆記

- [[DS800-PG-Gst-nvstreammux]] — 舊版 streammux
- [[DS800-PG-Gst-nvstreamdemux]] — 拆分批次
- [[DS640-PG-Gst-nvstreammux-New]] — 6.4 對照版本
