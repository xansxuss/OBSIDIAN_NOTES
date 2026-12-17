---
title: DeepStream 8.0 Gst-nvdsudpsrc 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsudpsrc.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvdsudpsrc以Rivermax kernel-bypass接收UDP-RTP，支援SMPTE ST 2110-20/30解封包、header/payload分離與GPU Direct；DS8.0已開源並新增音訊幀大小設定。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvdsudpsrc
  - Rivermax
  - ST2110
---

# DeepStream 8.0 Gst-nvdsudpsrc 插件

## 一、功能概述

- 從網路接收 **UDP-RTP** 封包的 source 插件
- 使用 **Rivermax SDK** 與 kernel-bypass / RDMA，在高封包率下降低 CPU 負載與延遲
- 可輸出 RTP 封包給下游 depayloader，或直接輸出**解封包後的完整影像 / 音訊 / 通用幀**
- ⚠️ **DS 8.0 起本插件已開源**；**新增可設定音訊幀大小**的插件強化

### 需求

| 項目 | 需求 |
|------|------|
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
| `gpu-id` | 配置 buffer 的 GPU | `0` |
| `payload-multiple` | 通用模式下每個輸出 buffer 的封包數 | `4320` |
| **音訊幀大小**（8.0 新增） | 設定接收端音訊幀的 sample 數 / 大小，取代固定假設 | — |

## 四、ST 2110 重點

| 標準 | 說明 |
|------|------|
| SMPTE 2110-20 | 未壓縮影像 → 解封包為完整幀，輸出 `video/x-raw(memory:NVMM)` |
| SMPTE 2110-30 | 音訊 → 解封包為音訊幀，輸出 `audio/x-raw`；8.0 起可設定幀大小 |

### header-size / payload-size

- `header-size` 設為**非 0 固定值**即啟用 **header / payload 分離**：header 放系統記憶體，payload 可放 GPU（pinned）記憶體
- `payload-size` 必須與發送端封包配置一致

## 五、範例管線

```bash
sudo gst-launch-1.0 nvdsudpsrc address=239.1.1.1 port=5004 local-iface-ip=192.168.2.20 \
  header-size=20 payload-size=1200 gpu-id=0 \
  caps="video/x-raw(memory:NVMM), format=UYVP, width=1920, height=1080, framerate=30/1" \
  ! nvvideoconvert ! autovideosink
```

## 相關筆記

- [[DS800-PG-Gst-nvdsudpsink]] — 發送端
