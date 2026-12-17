---
title: "DeepStream 8.0 NvDsUdpExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsUdpExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 以 Rivermax 經 UDP 傳輸資料的 Sink 與 Src 元件
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - UDP
  - NVIDIA
---

以 NVIDIA Rivermax SDK API 透過網路傳輸資料的元件。

## 元件

| 元件 | 說明 |
|---|---|
| `NvDsUdpSink` | 以 Rivermax API 經 UDP 送出資料 |
| `NvDsUdpSrc` | 以 Rivermax API 經 UDP 接收資料 |

## NvDsUdpSink 參數

| 類別 | 參數與說明 |
|---|---|
| 目的地 | `host`（目標 host／IP／multicast 群組）、`port`、`local-iface-ip`（資料經過的網路介面 IP） |
| 封包 | `payload-size`（RTP／UDP 封包 payload 大小）、`chunk-size`（配置的記憶體 chunk 數）、`packets-per-chunk`、`packets-per-line`（Rivermax media API 需要） |
| Rivermax media | `sdp-file`：解析連線資訊的 SDP 檔；設定後以 Rivermax media API 傳輸，預設用 Rivermax Generic API |
| Multicast | `auto-multicast`（自動加入／離開 multicast 群組；FALSE 需使用者自行處理）、`loop`（multicast loop 參數）、`close-socket` |
| 同步／節流 | `sync`、`async`、`qos`、`max-lateness`（-1 無限）、`ts-offset`、`render-delay`、`throttle-time`、`max-bitrate`（0 停用）、`processing-deadline`、`blocksize`、`enable-last-sample` |
| 輸入 | `in`（ANY） |

## NvDsUdpSrc 參數

| 類別 | 參數與說明 |
|---|---|
| 來源 | `uri`（格式 `udp://multicast_group:port`）、`address`、`port`（0＝自動配置）、`local-iface-ip`、`multicast-iface`（加入 multicast 的網路介面，可用逗號分隔多個，如 `eth0,eth1`） |
| 封包 | `payload-size`、`header-size`（RTP header 大小）、`num-packets`（配置記憶體的封包數） |
| Socket | `buffer-size`（核心接收緩衝 bytes，0 預設）、`reuse`（僅為避免 rtspsrc 警告，port 一律重用）、`timeout`（逾時後發出訊息，ns，0 停用） |
| Multicast | `auto-multicast`、`loop` |
| 通用 | `blocksize`、`num-buffers`（輸出幾個 buffer 後 EOS，-1 無限）、`do-timestamp`、`typefind`（已棄用且無作用）、`caps`（src pad 的 caps） |
| 輸出 | `out`（ANY） |
