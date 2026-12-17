---
title: DeepStream 7.1 Extensions Manual - NvDsCloudMsgExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsCloudMsgExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 雲端訊息擴充：NvDsMessage、Relay 傳送 / 接收、C2D Receiver、D2C Transmitter、MsgBroker / MsgConverter / MsgConvBroker 參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvmsgbroker
  - IoT
---

# DeepStream 7.1 NvDsCloudMsgExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `d16b1366-dba2-47f6-95fc-b09b39f885de` |
| 版本 | 1.6.0 |

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsMessage` | — | 資料元件：topic + 內容 buffer |
| `NvDsMsgRelayTransmitter` | INvDsComponent | 把訊息傳給 receiver（不產生訊息） |
| `NvDsMsgRelayReceiver` | INvDsComponent | 從 transmitter 收；消費者設 callback |
| `NvDsMsgBrokerC2DReceiver` | INvDsComponent | 經 broker 訂閱雲端 topic |
| `NvDsMsgBrokerD2CTransmitter` | INvDsComponent | 經 broker 送雲端 |
| `NvDsMsgRelay` | INvDsConnection | 連接 RelayTransmitter 與 RelayReceiver |
| `NvDsMsgBroker` | INvDsElement | nvmsgbroker：payload meta → 遠端 server |
| `NvDsMsgConverter` | INvDsElement | nvmsgconv：buffer meta → schema / payload |
| `NvDsMsgConvBroker` | INvDsElement | sink bin：queue → nvmsgconv → nvmsgbroker |

## 參數

### C2D Receiver / D2C Transmitter

| 參數 | 說明 |
|------|------|
| `proto-lib`（必填） | 實作 NvDsMsgAPI 的 adapter 函式庫 |
| `conn-str` | 連線字串，例 `foo.bar.com;80;dsapp1` |
| `cfg-file` | adapter 設定檔 |
| `debug` | 以字串印出訊息（False） |
| `topics`（C2D） | 分號分隔訂閱 topic |
| `tx`（C2D） / `rx`（D2C） | RelayTransmitter / RelayReceiver |

### NvDsMsgBroker

| 參數 | 預設 | 說明 |
|------|------|------|
| `proto-lib`（必填） | — | adapter 絕對路徑 |
| `conn-str`（必填） | — | 連線字串 |
| `config` | — | adapter 設定檔 |
| `topic` | "" | topic |
| `comp-id` | 0 | 只處理指定 NvDsPayload |
| `new-api` | False | 用新 `libnvds_msgbroker` API |
| `sync` | True | 依時鐘同步 |
| 其他 sink 屬性 | | `async`、`qos`、`max-lateness`、`ts-offset`… |

### NvDsMsgConverter

| 參數 | 預設 | 說明 |
|------|------|------|
| `config` | — | 設定檔 |
| `msg2p-lib` | — | 自訂 payload 產生函式庫 |
| `payload-type` | 0 | 0 DEEPSTREAM、1 DEEPSTREAM_MINIMAL、256 RESERVED、257 CUSTOM |
| `frame-interval` | 30 | 每幾幀產生 payload |
| `comp-id` | 0 | 只處理指定 NvDsEventMsgMeta |
| `msg2p-newapi` / `multiple-payloads` | False | 新 API / 多 payload |
| `debug-payload-dir` | — | 傾印 payload |

### NvDsMsgConvBroker

`msg-conv-config`、`msg-conv-msg2p-lib`、`msg-conv-payload-type`、`msg-conv-comp-id`、`msg-broker-proto-lib`（必填）、`msg-broker-conn-str`（必填）、`msg-broker-config`、`msg-broker-comp-id`、`topic`、`disable-msgconv`、`multiple-payloads`、`new-api`、`sync`、`debug-payload-dir`

## 相關筆記

- [[DS710-KF-05-IoT]]
- [[DS710-PG-Gst-nvmsgconv]] / [[DS710-PG-Gst-nvmsgbroker]]
