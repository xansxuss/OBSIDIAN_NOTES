---
title: DeepStream 8.0 Gst-nvdsudpsink 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsudpsink.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvdsudpsink以Rivermax發送RTP：Generic/Media API三種模式、SMPTE 2110 traffic shaping、SDP設定與payload-size計算；DS8.0已開源並新增音訊幀大小設定。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvdsudpsink
  - Rivermax
  - ST2110
---

# DeepStream 8.0 Gst-nvdsudpsink 插件

## 一、功能概述

使用 **Rivermax SDK** 經 IP 網路發送 RTP 封包的 sink 插件，三種模式：

| 模式 | 說明 | 啟用條件 |
|------|------|----------|
| 1. RTP + Generic API（預設） | 不需理解封包內容直接送出 | — |
| 2. RTP + Media API | 送出 SMPTE 2110-20（影像）/ 2110-30（音訊）RTP，含 **traffic shaping** | 設定 `sdp-file` |
| 3. 未壓縮幀 + Media API | 輸入原始影像 / 音訊幀，插件自行封包為 RTP 後送出 | 模式 2 條件 + 輸入為未壓縮幀 |

⚠️ **DS 8.0 起本插件已開源**；**新增可設定音訊幀大小**。

### 需求

Rivermax SDK + development license、ConnectX-5 以上網卡、`CAP_NET_RAW`。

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
| `chunk-size` / `packets-per-chunk` | Generic API 配置 | — |
| `payload-size` | RTP payload 大小，**含 20 byte RTP header**（Media API） | `1400` |
| `packets-per-line` | 每條影像掃描線的封包數（Media API） | `4` |
| `sdp-file` | SDP 檔路徑；設定即啟用 Media API | `"sdp_video.txt"` |
| `internal-thread-core` | Rivermax 內部執行緒綁定 CPU 核心 | `2` |
| `ptp-src` | PTP 來源 IP | `"192.168.2.20"` |
| `render-thread-core` | 模式 3 封包 / 發送執行緒 CPU 核心 | `"2,3"` |
| **音訊幀大小**（8.0 新增） | 設定音訊封包化的幀大小 | — |

## 三、ST 2110 與 SDP

- **影像**：設定 `packets-per-line`、`payload-size`、`sdp-file`；payloader 的 `mtu` 必須等於 `payload-size`
- **音訊**：payloader 設定 `max-ptime`、`ptime-multiple`；8.0 另有音訊幀大小屬性可微調
- **未壓縮影像輸入**：只支援 8/10-bit 的 YCbCr 4:2:2 與 RGB

### 1920×1080 參考值

| 格式 | 位元深度 | payload-size | packets-per-line |
|------|---------|--------------|------------------|
| YCbCr 4:2:2 | 8 | 1300 | 3 |
| YCbCr 4:2:2 | 10 | 1220 | 4 |
| YCbCr 4:2:0 | 8 | 1460 | 2 |
| RGB | 8 | 1460 | 4 |

## 四、範例管線（概要）

```
videotestsrc → nvdsudpsink payload-size=1220 packets-per-line=4 sdp-file=... ptp-src=192.168.2.20
```

## 相關筆記

- [[DS800-PG-Gst-nvdsudpsrc]] — 接收端
