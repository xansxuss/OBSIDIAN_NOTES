---
title: DeepStream 7.1 Gst-nvdsudpsink 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdsudpsink.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdsudpsink 以 Rivermax 發送 RTP：Generic / Media API 三種模式、SMPTE 2110 traffic shaping、SDP 設定與 payload-size 計算。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdsudpsink
  - Rivermax
  - ST2110
---

# DeepStream 7.1 Gst-nvdsudpsink 插件

## 一、功能概述

使用 **Rivermax SDK** 經 IP 網路發送 RTP 封包的 sink 插件，三種模式：

| 模式 | 說明 | 啟用條件 |
|------|------|----------|
| 1. RTP + Generic API（預設） | 不需理解封包內容直接送出 | — |
| 2. RTP + Media API | 送出 SMPTE 2110-20（影像）/ 2110-30（音訊）RTP，含 **traffic shaping** | 設定 `sdp-file` |
| 3. 未壓縮幀 + Media API | 輸入原始影像 / 音訊幀，插件自行封包為 RTP 後送出 | 模式 2 條件 + 輸入為未壓縮幀 |

### 需求

Rivermax SDK 1.40.x + development license、ConnectX-5 以上網卡、`CAP_NET_RAW`。與 `udpsink` 共存時以 `LOCAL_IFACE_IP` 或 `local-iface-ip` 選用。

| 方向 | 內容 |
|------|------|
| 輸入 | RTP 封包 `GstBufferList`，或含單一未壓縮影像 / 音訊幀的 `GstBuffer` |
| 輸出 | 無 |

## 二、GObject 屬性

| 屬性 | 說明 | 範例 |
|------|------|------|
| `host` | 單播 / 群播目的位址 | `host=192.168.4.60` |
| `port` | 目的埠 | `port=5004` |
| `local-iface-ip` | 發送用網卡 IP | `"192.168.2.20"` |
| `chunk-size` | 配置的 chunk 數（Generic API） | `100` |
| `packets-per-chunk` | 每 chunk 封包數（Generic API） | `10` |
| `payload-size` | RTP payload 大小，**含 20 byte RTP header**（Media API） | `1400` |
| `packets-per-line` | 每條影像掃描線的封包數（Media API） | `4` |
| `sdp-file` | SDP 檔路徑；設定即啟用 Media API | `"sdp_video.txt"` |
| `internal-thread-core` | Rivermax 內部執行緒綁定 CPU 核心 | `2` |
| `ptp-src` | PTP 來源 IP（使用網卡硬體時間戳記） | `"192.168.2.20"` |
| `render-thread-core` | 封包 / 發送執行緒 CPU 核心（模式 3，逗號分隔） | `"2,3"` |

> 官方範例用 `address=`，但屬性表寫 `host`，以 `gst-inspect` 確認。

## 三、ST 2110 與 SDP

- **影像**：設定 `packets-per-line`、`payload-size`、`sdp-file`；payloader 的 `mtu` 必須等於 `payload-size`
- **音訊**：在 payloader（如 `rtpL24pay`）設定 `max-ptime`、`ptime-multiple`
- **未壓縮影像輸入**：只支援 8/10-bit 的 YCbCr 4:2:2 與 RGB

### payload-size 計算

1. 掃描線 stride = 寬 × pgroup 大小 ÷ pgroup 涵蓋像素數
2. stride 平均切成等長封包 → `packets-per-line`
3. 每封包再加 20 bytes → `payload-size`

（假設每封包一個 sample row、stride 可整除）

### 1920×1080 參考值

| 格式 | 位元深度 | payload-size | packets-per-line |
|------|---------|--------------|------------------|
| YCbCr 4:2:2 | 8 | 1300 | 3 |
| YCbCr 4:2:2 | 10 | 1220 | 4 |
| YCbCr 4:2:0 | 8 | 1460 | 2 |
| YCbCr 4:2:0 | 10 | 1220 | 3 |
| RGB | 8 | 1460 | 4 |
| RGB | 10 | 1220 | 6 |

驗算（YCbCr 4:2:2 10-bit）：pgroup = 5 bytes / 2 像素 → stride = 1920 × 5 / 2 = 4800；4800 / 4 = 1200；+20 = **1220** ✓

## 四、範例管線（概要）

| # | 情境 | 重點 |
|---|------|------|
| 1 | 24-bit 2ch 48kHz 音訊 | `audiotestsrc → rtpL24pay (ptime-multiple=max-ptime=1000000) → nvdsudpsink sdp-file=... internal-thread-core=4` |
| 2 | 10-bit YUV422 1080p30 + payloader | `videotestsrc → rtpvrawpay mtu=1220 → nvdsudpsink payload-size=1220 packets-per-line=4 sdp-file=...` |
| 3 | 10-bit YUV422 1080p60 不經 payloader | `videotestsrc → nvdsudpsink payload-size=1220 packets-per-line=4 sdp-file=...` |
| 4 | PTP 硬體時鐘 | 同 3 + `ptp-src` |
| 5 | 獨立 render 執行緒 | 同 4 + `render-thread-core` + `sync=0` |

## 五、功能演進

| 功能 | 版本 |
|------|------|
| Generic API、Media API、SMPTE 2110-20/30 traffic shaping、RTCP | DS 6.1 |
| 未壓縮影像 / 音訊封包化、PTP 時鐘、render 執行緒 CPU 綁定 | DS 6.2 |

## 相關筆記

- [[DS710-PG-Gst-nvdsudpsrc]] — 接收端
