---
title: "DeepStream 8.0 Plugin Guide — Gst-nvstreammux"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvstreammux.html
author:
published:
created: 2026-11-20
description: Gst-nvstreammux 串流多工插件（舊版與新版）的批次機制與主要屬性說明
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvstreammux
  - 串流批次
---

## 功能概述

Gst-nvstreammux 將多個輸入來源的影格組成一個批次（batch），統一縮放解析度後送往下游推論插件。

> DS 8.0 同時提供**舊版**（Gst-nvstreammux）與**新版**（Gst-nvstreammux New），兩者可切換使用。

---

## 批次機制（舊版）

1. **接入來源**：每個來源透過 `sink_%u` 樣板向 muxer 請求新的 pad
2. **輪詢收集（round-robin）**：每批平均每個來源約取得 `batch-size ÷ 來源數量` 個影格
3. **推送條件**：批次滿載推送，或等待 `batched-push-timeout` 逾時後推送
4. **縮放策略**：
   - 格式與輸出相同 → 直接加入批次
   - 解析度不同 → 縮放後加入，原始 buffer 歸還上游
5. **記憶體**：需縮放的來源會建立緩衝池，預配置 4 個緩衝區
6. **中繼資料**：輸出 buffer 附帶 `NvDsBatchMeta`（來源 ID、原始解析度、原始 PTS）
7. **動態增減串流**：
   - 新增 → PAD_ADDED 事件
   - 移除 → PAD_DELETED 事件
   - 結束 → STREAM_EOS 事件

---

## 主要 Gst Properties（舊版）

| 屬性 | 說明 |
|------|------|
| `batch-size` | 單一批次最大影格數 |
| `batched-push-timeout` | 收到第一個 buffer 後等待組成完整批次的逾時（微秒）；-1 表示無限等待 |
| `width` / `height` | 輸出解析度，非零時縮放輸入 |
| `enable-padding` | 縮放時以黑邊保持長寬比 |
| `gpu-id` | 指定 GPU（僅 dGPU） |
| `live-source` | 告知 muxer 來源為即時串流（如 RTSP、USB 相機） |
| `nvbuf-memory-type` | 配置的記憶體類型（依平台） |
| `num-surfaces-per-frame` | 每個影格的最大 surface 數（1–4） |
| `buffer-pool-size` | 輸出緩衝池大小（上限 1024） |
| `attach-sys-ts` | 以系統時間或 RTCP Sender Report 計算 NTP 時間戳 |
| `compute-hw` | 縮放運算引擎（預設、GPU，或 Jetson VIC） |
| `sync-inputs` | 依 PTS 同步輸入影格 |
| `frame-duration` | 依幀率修正 NTP 時間戳的影格長度（毫秒） |
| `sort-batch` | 依 pad ID 升序排列批次中的影格 |
| `cache-buffer` / `cache-buffer-timeout` | 新影格延遲時重用前一幀 |

---

## 新版 Gst-nvstreammux New 特性

> 官方文件網址：`DS_plugin_gst-nvstreammux-new.html`

新版 muxer 相對舊版的主要改進方向：

- **異質批次（Heterogeneous Batching）**：允許不同解析度的影格在同一批次中不縮放，下游自行處理
- **自適應批次（Adaptive Batching）**：根據實際串流數量動態調整批次大小
- **低延遲模式**：可針對延遲 vs 吞吐量做設定調整（`optimizing-nvstreammux-config-for-low-latency-vs-compute`）
- **音訊延遲測量**：提供音訊 pipeline 的延遲測量 API
- **Known Issues**：在舊版與新版之間切換時，`gst-inspect` 可能顯示不正確
  - 修正方法：刪除 `~/.cache/gstreamer-1.0/registry.x86_64.bin` 再重新執行

---

## 相關插件

- **Gst-nvstreamdemux**：將批次拆回個別串流輸出
- **Gst-nvmultistreamtiler**：將多路串流平鋪成單一畫面
- **Gst-nvmultiurisrcbin**：多 URI 來源管理（支援動態增減）

---

## 相關筆記

- [[DS800-PG-Gst-nvtracker]] — 物件追蹤插件
- [[DS800-PG-Gst-nvinfer]] — TensorRT 推論插件
- [[DS800-GS-Ch4-Quickstart]] — 快速啟動範例
