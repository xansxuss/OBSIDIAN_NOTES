---
title: DeepStream 6.4 Extensions Manual - NetworkExtension
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/graphtools-docs/docs/text/ExtensionsManual/NetworkExtension.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: GXF網路擴充：TCP Client/Server codelet與跨應用時鐘同步(ClockSyncPrimary/Secondary)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - TCP
---

# DeepStream 6.4 NetworkExtension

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
| `timeout_period` | STRING | 100ms | 重試等待（Hz / s / ms） |
| `maximum_attempts` | UINT64 | 10 | I/O 失敗前最多嘗試 |
| `async_scheduling_term` | Handle | — | socket 或 receiver 有資料時觸發 |

## 相關筆記

- [[DS640-EXT-07-SerializationExtension]] — entity_serializer
