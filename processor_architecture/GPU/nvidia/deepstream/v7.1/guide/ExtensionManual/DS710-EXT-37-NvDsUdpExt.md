---
title: DeepStream 7.1 Extensions Manual - NvDsUdpExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsUdpExt.html
author: NVIDIA
published:
created: 2026-11-28
description: Rivermax UDP 元件：NvDsUdpSink / NvDsUdpSrc（nvdsudpsink / nvdsudpsrc）參數，含 SDP、multicast 與封包設定。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Rivermax
  - UDP
  - ST2110
---

# DeepStream 7.1 NvDsUdpExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `798c0dca-34b3-4f73-b794-ad5995186601` |
| 版本 | 1.4.0 |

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
| `sync`、`async`、`qos`、`max-lateness`、`ts-offset`… | | GstBaseSink 屬性 |
| `in` | | 任意格式 |

## NvDsUdpSrc

| 參數 | 必填 | 說明 |
|------|:----:|------|
| `local-iface-ip` | ✓ | 本機介面 IP |
| `port` | ✓ | 接收 port（0 = 自動配置） |
| `uri` | | `udp://multicast_group:port` |
| `address` / `multicast-iface` | | 接收位址 / 加入 multicast 的介面（逗號分隔） |
| `payload-size` / `header-size` / `num-packets` | | 封包與記憶體 |
| `caps` | | src pad caps |
| `buffer-size` | | 核心接收 buffer（0 預設） |
| `timeout` | | 逾時訊息（ns） |
| `auto-multicast` / `loop` | | multicast |
| `out` | | 任意格式 |

## 相關筆記

- [[DS710-PG-Gst-nvdsudpsrc]] / [[DS710-PG-Gst-nvdsudpsink]]
- [[DS710-KF-13-NMOS]]
