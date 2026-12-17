---
title: "DeepStream 8.0 NetworkExtension"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/graphtools-docs/docs/text/ExtensionsManual/NetworkExtension.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: GXF 網路 extension：TcpClient/TcpServer 與 ClockSyncPrimary/Secondary 時鐘同步元件，用於計算圖外部通訊
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - TCP
  - NVIDIA
---

用於計算圖**外部**通訊的 extension（UUID `f50665e5-ade2-f71b-de2a-2380614b1725`，版本 1.6.0）。

## 介面

**`nvidia::gxf::TcpCodelet`**（基底型別 `Codelet`）：TCP 連線任一端 codelet 的介面。

## 元件

### 時鐘同步

| 元件 | 說明 | 參數 |
|---|---|---|
| `ClockSyncPrimary`（Codelet） | 發布應用的時鐘時間戳，供其他應用使用 | `tx_timestamp`（輸出時間戳通道，Transmitter）、`clock`（應用的 Clock） |
| `ClockSyncSecondary`（Codelet） | 把應用的 `SyntheticClock` 推進到收到的時間戳 | `rx_timestamp`（輸入時間戳通道，Receiver）、`clock`（應用的 SyntheticClock） |

### TcpClient 與 TcpServer

兩者（皆為 Codelet）參數相同：`TcpClient` 作為 TCP 連線的客戶端，`TcpServer` 作為伺服器端。

| 參數 | 說明 | 型別／旗標／預設 |
|---|---|---|
| `receivers` | 接收 entity 的 receiver 清單 | HANDLE（Receiver） |
| `transmitters` | 發布 entity 的 transmitter 清單 | HANDLE（Transmitter） |
| `entity_serializer` | 序列化 entity 的序列化器 | HANDLE（`EntitySerializer`） |
| `address` | TCP 連線位址 | STRING |
| `port` | TCP 連線 port | INT32 |
| `timeout_ms` | 重試連線前等待的毫秒數；**已棄用**，改用 `timeout_period` | UINT64，選用 |
| `timeout_period` | 重試連線前等待的時間，字串為數字加選用單位（無單位視為 ns；支援 Hz、s、ms） | STRING，預設 `100ms` |
| `maximum_attempts` | I/O 操作失敗前的最大嘗試次數 | UINT64，預設 10 |
| `async_scheduling_term` | 在 TCP socket 或 receiver 有訊息時排程執行 | HANDLE（`AsynchronousSchedulingTerm`） |
| `max_msg_delay_ms` | 訊息之間等待多久才結束連線，利於除錯 | INT64，選用 |
| `max_duration_ms` | 元件最長執行時間（ms）；未指定則無限執行（除非有其他終止條件），利於除錯 | INT64，選用 |
| `max_connection_attempts` | 最多重連次數；未指定則無限重連，利於除錯 | UINT64，選用 |

序列化器見 [[DS800-EXT-08-Serialization]]。

相關：[[DS800-EXT-13-UCX]]、[[DS800-EXT-14-Http]]。
