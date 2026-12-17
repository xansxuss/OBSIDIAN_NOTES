---
title: DeepStream 7.1 Extensions Manual - NetworkExtension
source: https://docs.nvidia.com/metropolis/deepstream/7.1/graphtools-docs/docs/text/ExtensionsManual/NetworkExtension.html
author: NVIDIA
published:
created: 2026-11-28
description: GXF 網路擴充：TCP Client / Server codelet 與跨應用時鐘同步（ClockSyncPrimary / Secondary）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - TCP
---

# DeepStream 7.1 NetworkExtension

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `f50665e5-ade2-f71b-de2a-2380614b1725` |
| 版本 | 1.6.0 |
| 用途 | 計算圖對外通訊 |

## 介面與元件

| 名稱 | 基底 | 說明 |
|------|------|------|
| `TcpCodelet`（介面） | Codelet | TCP 兩端共用介面 |
| `ClockSyncPrimary` | Codelet | 發佈應用時鐘時間戳記 |
| `ClockSyncSecondary` | Codelet | 把 SyntheticClock 推進到收到的時間戳記 |
| `TcpClient` | Codelet | TCP client 端 |
| `TcpServer` | Codelet | TCP server 端 |

## 參數

| 元件 | 參數 |
|------|------|
| ClockSyncPrimary | `tx_timestamp`（Transmitter）、`clock`（Clock） |
| ClockSyncSecondary | `rx_timestamp`（Receiver）、`clock`（SyntheticClock） |

### TcpClient / TcpServer（相同）

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `receivers` | Handle\<Receiver\> | — | 收要送出的 entity |
| `transmitters` | Handle\<Transmitter\> | — | 發佈收到的 entity |
| `entity_serializer` | Handle\<EntitySerializer\> | — | 序列化器 |
| `address` | STRING | — | TCP 位址 |
| `port` | INT32 | — | TCP port |
| `timeout_ms` | UINT64 | — | 重試等待（已淘汰） |
| `timeout_period` | STRING | 100ms | 重試等待（Hz / s / ms） |
| `maximum_attempts` | UINT64 | 10 | I/O 失敗前最多嘗試 |
| `async_scheduling_term` | Handle | — | socket 或 receiver 有資料時觸發 |
| `max_msg_delay_ms` / `max_duration_ms` / `max_connection_attempts` | | — | 除錯用上限 |

## 相關筆記

- [[DS710-EXT-07-SerializationExtension]] — entity_serializer
