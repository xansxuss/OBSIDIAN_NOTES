---
title: DeepStream 7.1 Gst-nvstreammux 插件（Legacy）
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvstreammux.html
author: NVIDIA
published:
created: 2026-11-23
description: 舊版 Gst-nvstreammux 多路串流批次化插件：GObject 屬性、批次組成規則、live source、記憶體類型與 NTP 時間戳記。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvstreammux
  - batching
---

# DeepStream 7.1 Gst-nvstreammux 插件（Legacy）

> 本篇為**舊版 streammux**。新版請見 [[DS710-PG-Gst-nvstreammux-New]]。

## 一、功能概述

- 將多路輸入來源的幀合併成**單一批次緩衝區**，供下游推論與處理
- 每路來源連接到 `sink_%u` request pad

| 方向 | 內容 |
|------|------|
| 輸入 | 任意數量來源的 NV12 / RGBA buffer |
| 輸出 | NV12 / RGBA 批次 buffer + `NvDsBatchMeta`（每幀的來源 ID、原始解析度、原始 PTS）；`sink_N` 的來源在 meta 中 `pad_index = N` |

## 二、GObject 屬性

| 屬性 | 說明 | 值 |
|------|------|-----|
| `batch-size` | 每批最大幀數 | Int |
| `batched-push-timeout` | 收到第一個 buffer 後等待多久（**微秒**）就推出不完整批次 | -1 ~ 2147483647 |
| `width` / `height` | 輸出解析度；非 0 時 muxer 會縮放輸入 | Int |
| `enable-padding` | 加黑邊保持長寬比 | Bool |
| `gpu-id` | 縮放與記憶體配置用 GPU（僅 dGPU） | Int |
| `live-source` | 宣告輸入為即時來源（RTSP、USB 攝影機） | Bool |
| `nvbuf-memory-type` | 輸出記憶體類型（見第五節） | 0~4 |
| `num-surfaces-per-frame` | 每幀最多 surface 數 | 1~4 |
| `buffer-pool-size` | 輸出 pool buffer 數 | ≤ 1024 |
| `attach-sys-ts` | NTP 時間戳記來源 | Bool |
| `compute-hw` | 縮放引擎：0 預設、1 GPU、2 VIC（僅 Jetson） | 0~2 |
| `interpolation-method` | 縮放插值方法（`NvBufSurfTransform_Inter`） | Int |
| `sync-inputs` | 以 PTS 同步輸入幀 | Bool |
| `frame-duration` | 輸入幀間隔（ms），用於依幀率修正 NTP；0 自動推算、-1 停用 | UInt64 |
| `drop-pipeline-eos` | 所有 sink pad 都 EOS 時是否往下游傳 EOS（實驗性） | Bool（預設 0） |

## 三、批次組成規則

1. **推出時機**：批次填滿，或 `batched-push-timeout` 到期（計時從該批第一個 buffer 抵達開始）
   - 例：`40000` = 40 ms
2. **輪流收集（round-robin）**：每路約貢獻 `batch-size / 來源數` 幀，實際比例隨各路幀率變動
3. **格式相同直接傳遞**：輸入格式與輸出一致時直接放入批次，批次釋放後才歸還給來源；否則縮放複製進批次並立即歸還上游
4. **每路 buffer pool**：4 個 buffer，大小 = 輸出寬 × 高 × f（NV12：f = 1.5；RGBA：f = 4.0）

## 四、Live source 與時間戳記

| 設定 | 批次 PTS 來源 |
|------|---------------|
| `live-source=1` | 最後複製進批次的輸入 buffer |
| `live-source=0` | 依第一個完成 caps 協商的來源幀率計算 |

| `attach-sys-ts` | NTP 時間戳記（寫入 `NvDsFrameMeta.ntp_timestamp`） |
|-----------------|------|
| true | 使用目前系統時間 |
| false | 由 RTCP Sender Report 計算 |

## 五、解析度與記憶體類型

- 單一輸出解析度，同一批次所有幀共用
- `nvbuf-memory-type`：

| 平台 | 可用值 |
|------|--------|
| dGPU | 0 預設、1 pinned host、2 device、3 unified |
| Jetson | 0 預設（surface array）、4 surface array |

## 六、平台注意事項

- `gpu-id` 僅 dGPU；`compute-hw=2`（VIC）僅 Jetson
- 在新 / 舊版 streammux 間切換後，`gst-inspect` 若顯示舊屬性，刪除快取後重跑：

```bash
rm ~/.cache/gstreamer-1.0/registry.x86_64.bin
gst-inspect-1.0 nvstreammux
```

## 相關筆記

- [[DS710-PG-Gst-nvstreammux-New]] — 新版 streammux
- [[DS710-PG-Gst-nvstreamdemux]] — 批次拆回各路
- [[DS800-PG-Gst-nvstreammux]] — DS 8.0 版本（可對照）
