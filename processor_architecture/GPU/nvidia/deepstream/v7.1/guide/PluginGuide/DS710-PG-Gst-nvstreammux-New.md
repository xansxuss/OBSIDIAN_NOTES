---
title: DeepStream 7.1 Gst-nvstreammux New 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvstreammux2.html
author: NVIDIA
published:
created: 2026-11-23
description: 新版 Gst-nvstreammux：啟用方式、與舊版差異、mux 設定檔參數（fps 控制、adaptive batching）、live/file 來源調校與已知限制。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvstreammux
  - batching
  - 音視訊同步
---

# DeepStream 7.1 Gst-nvstreammux New 插件

## 一、功能概述

- 將多路輸入組成批次，附加 `NvDsBatchMeta`（每幀來源、原始解析度、PTS）
- 支援執行期增減來源、NTP 時間戳記、**音訊與影像批次化**
- **不會**把輸入縮放 / 色彩轉換成單一解析度（與舊版最大差異）

### 啟用方式

```bash
export USE_NEW_NVSTREAMMUX=yes
```

> 官方表示已脫離 beta，未來版本將預設載入新版。

| 方向 | 內容 |
|------|------|
| 輸入 | 任意數量來源的 NV12/RGBA 影像、mono S16LE/F32LE 音訊 |
| 輸出 | 批次 `NvBufSurface`（影像）或 `NvBufAudio`（音訊）+ `GstNvBatchMeta` |

### 功能演進

| 功能 | 版本 |
|------|------|
| 新版 muxer，參數放在獨立設定檔 | DS 5.0 |
| 時間戳記同步（`sync-inputs`、`max-latency`） | DS 6.0 |
| mux/demux 間複製 GstMeta 與 NvDsMeta | DS 6.1 |
| 串接 muxer（再次批次化已批次化的 buffer） | DS 6.1 |
| 執行期更換設定檔 | DS 6.1 |
| 影像與音訊延遲量測 | DS 6.1 |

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

### `[source-config-N]`（每來源，多數已棄用）

| 參數 | 說明 | 預設 |
|------|------|------|
| `max-fps-n` / `-d` | 來源最大幀率（棄用） | 60/1 |
| `min-fps-n` / `-d` | 來源最小幀率（棄用） | — |
| `priority` | 優先權，值越小越優先（棄用，改用 algorithm-type） | 0 |
| `max-num-frames-per-batch` | 此串流每批最多幀數 | — |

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
| 檔案來源（音視訊混合） | `sync-inputs=1` 並調整 `max-latency`，讓同一來源的音訊與影像一起流動（供 flvmux / qtmux 等聚合 muxer） |
| RTMP / RTSP | `sync-inputs=1` + 非 0 `max-latency`（RTMP 不支援內建 upstream latency query） |
| 下游 flvmux / qtmux | 其 `latency` 設為 muxer `max-latency` 的約 **2 倍**，或直接設最大值 |
| Sink 元件 | 設 `async=0` 避免狀態切換卡住 |

## 六、事件

| 事件 | 時機 |
|------|------|
| `GST_NVEVENT_PAD_ADDED` | 收到新來源的 buffer（帶來源 ID） |
| `GST_NVEVENT_PAD_DELETED` | 移除 sink pad（帶來源 ID） |
| `GST_NVEVENT_STREAM_EOS` | 單一來源 EOS |

定義於 `sources/includes/gst-nvevent.h`，下游可據此重新設定。

## 七、已知限制

| 問題 | 說明 / 解法 |
|------|-------------|
| 不自動縮放 / 轉換格式 | 批次內可混合解析度與格式，src pad caps 無法代表單一解析度 → 在每個 sink pad 前加 `nvvideoconvert` + capsfilter 統一 caps |
| 串接 muxer | 整條管線 pad index 必須唯一；下游 instance 關閉 adaptive-batching；只有最後一個 muxer 送 GST_EOS，應用程式需追蹤所有 instance 的 stream-EOS |
| 不完整批次 | 低延遲設定（較低 min-fps、`max-same-source-frames` > 1）可能產生 |
| 「Lot of buffers are being dropped」 | 增加 `max-latency`，檢查 min/max fps |
| 低幀率卡頓 | 設定 `max-latency`（特別是非即時管線） |
| gst-inspect 顯示舊資訊 | 刪除 `~/.cache/gstreamer-1.0/registry.x86_64.bin` 後重跑 |

## 相關筆記

- [[DS710-PG-Gst-nvstreammux]] — 舊版 streammux
- [[DS710-PG-Gst-nvstreamdemux]] — 拆分批次
- [[DS710-PG-Gst-nvdewarper]] — num-surfaces-per-frame > 1 的用途
