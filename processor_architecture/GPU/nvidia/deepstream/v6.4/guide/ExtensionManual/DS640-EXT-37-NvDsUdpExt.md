---
title: DeepStream 6.4 Extensions Manual - NvDsUdpExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsUdpExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Rivermax UDP元件：NvDsUdpSink/NvDsUdpSrc(nvdsudpsink/nvdsudpsrc)參數，含SDP、multicast與封包設定。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Rivermax
  - UDP
  - ST2110
---

# DeepStream 6.4 NvDsUdpExt

> 6.4 搭配 **Rivermax v1.40**（見 [[DS640-Migration-Guide]]）。

## 元件

| 元件 | 說明 |
|------|------|
| `NvDsUdpSink` | 以 Rivermax SDK 經 UDP 傳送（nvdsudpsink） |
| `NvDsUdpSrc` | 以 Rivermax SDK 經 UDP 接收（nvdsudpsrc） |

## NvDsUdpSink

| 參數 | 必填 | 說明 |
|------|:----:|------|
| `local-iface-ip` | ✓ | 本機介面 IP |
| `host` | ✓ | 目標主機 / IP / multicast group |
| `port` | ✓ | 目標 port |
| `payload-size` | | RTP/UDP payload 大小 |
| `chunk-size` / `packets-per-chunk` | | 記憶體 chunk 設定 |
| `packets-per-line` | | 每行封包數（Rivermax media API 必填） |
| `sdp-file` | | SDP 檔，設定後改用 media API |
| `auto-multicast` / `loop` / `close-socket` | | multicast / socket 行為 |
| `in` | | 任意格式 |

## NvDsUdpSrc

| 參數 | 必填 | 說明 |
|------|:----:|------|
| `local-iface-ip` | ✓ | 本機介面 IP |
| `port` | ✓ | 接收 port（0 = 自動配置） |
| `uri` | | `udp://multicast_group:port` |
| `address` / `multicast-iface` | | 接收位址 / 加入 multicast 的介面（逗號分隔） |
| `payload-size` / `header-size` / `num-packets` | | 封包與記憶體 |
| `timeout` | | 逾時訊息（ns） |
| `auto-multicast` / `loop` | | multicast |
| `out` | | 任意格式 |

## 相關筆記

- [[DS640-PG-Gst-nvdsudpsrc]] / [[DS640-PG-Gst-nvdsudpsink]]
- [[DS640-KF-10-NMOS]]
