---
title: DeepStream 7.1 Gst-nvdsudpsrc 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdsudpsrc.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdsudpsrc 以 Rivermax kernel-bypass 接收 UDP-RTP，支援 SMPTE ST 2110-20/30 解封包、header/payload 分離與 GPU Direct。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdsudpsrc
  - Rivermax
  - ST2110
---

# DeepStream 7.1 Gst-nvdsudpsrc 插件

## 一、功能概述

- 從網路接收 **UDP-RTP** 封包的 source 插件
- 使用 **Rivermax SDK** 與 kernel-bypass / RDMA，在高封包率下降低 CPU 負載與延遲
- 可輸出 RTP 封包給下游 depayloader，或直接輸出**解封包後的完整影像 / 音訊 / 通用幀**

### 需求

| 項目 | 需求 |
|------|------|
| SDK | Rivermax 1.40.x |
| 授權 | Rivermax development license（SDK 下載頁取得） |
| 網卡 | NVIDIA **ConnectX-5 以上** |
| 權限 | `CAP_NET_RAW`（root 或 `sudo setcap CAP_NET_RAW=ep <執行檔>`） |
| 與 udpsrc 共存 | 以環境變數 `LOCAL_IFACE_IP` 或屬性 `local-iface-ip` 選用 nvdsudpsrc |

## 二、運作模式（由 caps 決定）

| 模式 | caps | 輸出 |
|------|------|------|
| 預設 | `application/x-rtp, ...` | `GstBufferList`（RTP 封包，給 depayloader） |
| 未壓縮影像 | `video/x-raw(memory:NVMM), ...` | 完整影像幀（SMPTE 2110-20） |
| 未壓縮音訊 | `audio/x-raw, ...` | 音訊幀（SMPTE 2110-30） |
| 通用 | `application/x-custom, ...` | 固定封包數組成的幀（`payload-multiple`） |

## 三、GObject 屬性

| 屬性 | 說明 | 範例 |
|------|------|------|
| `port` | 接收 UDP 埠 | `5004` |
| `address` | 發送端 IP | `192.168.4.60` |
| `uri` | `udp://<ip>:<port>` | `udp://192.168.4.60:5004` |
| `payload-size` | 每封包 RTP payload 大小 | `1500` |
| `header-size` | RTP header 大小 | `12` |
| `num-packets` | 預先配置記憶體的封包數 | `10000` |
| `local-iface-ip` | 接收用網卡 IP | `192.168.2.20` |
| `buffer-size` | kernel 接收 buffer（bytes） | `50000` |
| `reuse` | 埠重用 | `1` |
| `multicast-iface` | 加入 multicast 的介面 | `eth0` |
| `auto-multicast` | 自動加入 / 離開 multicast 群組 | `1` |
| `loop` | multicast loop | `1` |
| `source-address` | 只接受此單播來源 | `"192.168.3.4"` |
| `gpu-id` | 配置 buffer 的 GPU（-1 ~ 32767） | `0` |
| `payload-multiple` | 通用模式下每個輸出 buffer 的封包數 | `4320` |

所有屬性 dGPU 與 Jetson 皆適用。

## 四、ST 2110 重點

| 標準 | 說明 |
|------|------|
| SMPTE 2110-20 | 未壓縮影像 → 解封包為完整幀，輸出 `video/x-raw(memory:NVMM)` |
| SMPTE 2110-30 | 音訊 → 解封包為音訊幀，輸出 `audio/x-raw` |

前提假設：每個 RTP 封包大小固定（header 與 payload 皆固定）；每封包最多一個 sample row data（SRD）。

### header-size / payload-size

- `header-size` 設為**非 0 固定值**即啟用 **header / payload 分離**：header 放系統記憶體，payload 可放 GPU（pinned）記憶體 → GPU 處理 payload 時免複製
- `payload-size` 必須與發送端封包配置一致

## 五、範例管線（概要）

| # | 情境 | 重點設定 |
|---|------|----------|
| 1 | 24-bit 2ch 48kHz 音訊 + `rtpL24depay` | RTP caps → `rtpL24depay` → `rawaudioparse` → audio sink |
| 2 | 10-bit YUV422 1080p30 + `rtpvrawdepay` | RTP caps → `rtpvrawdepay` → `nvvideoconvert` → 顯示 |
| 3 | 影像不經 depayloader | caps `video/x-raw(memory:NVMM)`、`header-size=20 payload-size=1200` |
| 4 | 同 3 + GPU Direct | 加 `gpu-id=0` |
| 5 | 音訊不經 depayloader | caps `audio/x-raw`（S24BE、48kHz、2ch）、`payload-size=288 header-size=12` |
| 6 | 通用 payload | caps `application/x-custom`、`header-size=20 payload-size=1200 payload-multiple=4320` |

```bash
# 範例 4：ST 2110-20 影像直接解封包到 GPU
sudo gst-launch-1.0 nvdsudpsrc address=239.1.1.1 port=5004 local-iface-ip=192.168.2.20 \
  header-size=20 payload-size=1200 gpu-id=0 \
  caps="video/x-raw(memory:NVMM), format=UYVP, width=1920, height=1080, framerate=30/1" \
  ! nvvideoconvert ! nveglglessink
```

## 相關筆記

- [[DS710-PG-Gst-nvdsudpsink]] — 發送端
- [[DS710-RN]] — DS 7.1 支援 Rivermax v1.40 / v1.50
