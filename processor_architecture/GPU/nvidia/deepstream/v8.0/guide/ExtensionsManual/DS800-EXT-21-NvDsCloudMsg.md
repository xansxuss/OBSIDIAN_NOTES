---
title: "DeepStream 8.0 NvDsCloudMsgExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsCloudMsgExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 雲端訊息元件：NvDsMsgBroker/NvDsMsgConverter/NvDsMsgConvBroker 與 C2D/D2C 中繼
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - CloudMessaging
  - NVIDIA
---

雲端訊息傳遞元件。

## 元件總覽

| 元件 | 基底 | 說明 |
|---|---|---|
| `NvDsMessage` | — | 雲端訊息的資料元件，含 topic 與訊息內容緩衝 |
| `NvDsMsgRelayTransmitter` | `INvDsComponent` | 輔助元件，把訊息 payload 傳給 receiver 元件；本身不產生訊息，由訊息產生者呼叫其方法 |
| `NvDsMsgRelayReceiver` | `INvDsComponent` | 輔助元件，從 transmitter 收訊息 payload；訊息消費者呼叫其方法 |
| `NvDsMsgRelay` | `INvDsConnection` | 連接 `NvDsMsgRelayTransmitter`（`source`）與 `NvDsMsgRelayReceiver`（`target`） |
| `NvDsMsgBrokerC2DReceiver` | `INvDsComponent` | 透過 message broker 從雲端接收訊息（Cloud→Device） |
| `NvDsMsgBrokerD2CTransmitter` | `INvDsComponent` | 透過 message broker 傳送訊息到雲端（Device→Cloud） |
| `NvDsMsgBroker` | `INvDsElement` | 把 payload metadata 送到遠端伺服器（nvmsgbroker 外掛） |
| `NvDsMsgConverter` | `INvDsElement` | 把 buffer meta 轉成 schema／payload meta（nvmsgconv 外掛） |
| `NvDsMsgConvBroker` | `INvDsElement` | 訊息 broker sink bin，內部管線 `queue→nvmsgconv→nvmsgbroker` |

C2D／D2C 使用實作 DeepStream 訊息介面 `NvDsMsgApi` 的協定函式庫。

## C2D Receiver 與 D2C Transmitter

| 參數 | 說明 | 適用 |
|---|---|---|
| `cfg-file` | 傳給協定轉接器的設定檔路徑 | 兩者 |
| `conn-str` | 後端 broker 的連線字串，例如 `foo.bar.com;80;dsapp1` | 兩者 |
| `debug` | 以字串印出訊息內容 | 兩者，預設 False |
| `proto-lib` | 實作 `NvDsMsgAPI` 的協定轉接器函式庫路徑 | 兩者 |
| `topics` | 訂閱的 topic，以分號分隔（`topic1;topic2`） | C2D |
| `tx` | 推送訊息給其他元件的 `NvDsMsgRelayTransmitter` | C2D |
| `rx` | 取得其他元件推送訊息的 `NvDsMsgRelayReceiver` | D2C |

## NvDsMsgBroker

| 參數 | 說明 | 預設 |
|---|---|---|
| `config` | 設定檔（絕對路徑） | — |
| `conn-str` | 後端連線字串 | — |
| `proto-lib` | 協定轉接器函式庫（絕對路徑） | — |
| `topic` | 訊息 topic 名稱 | 空 |
| `comp-id` | 預設處理全部 `NvDsPayload` meta，可用此 ID 限制 | 0 |
| `new-api` | 使用新的 `libnvds_msgbroker` API | False |
| `async` | 非同步進入 PAUSED | True |
| `sync` | 依時鐘同步 | True |
| `qos` | 向上游產生 QoS 事件 | False |
| `blocksize` | 每個 buffer 拉取的位元組數 | 4096 |
| `max-bitrate` / `throttle-time` / `render-delay` | 最大位元率／輸出間隔／額外渲染延遲（0 停用） | 0 |
| `max-lateness` | buffer 最多延遲幾 ns 才丟棄（-1 無限） | -1 |
| `ts-offset` | 時間戳偏移（ns） | 0 |
| `enable-last-sample` | 啟用 last-sample 屬性 | True |
| `in` | 靜態輸入 | — |

## NvDsMsgConverter

| 參數 | 說明 | 預設 |
|---|---|---|
| `config` | 設定檔 | — |
| `msg2p-lib` | payload 產生函式庫 | — |
| `comp-id` | 預設處理全部 `NvDsEventMsgMeta`，可用此 ID 限制 | 0 |
| `frame-interval` | 產生 payload 的 frame 間隔 | 30 |
| `payload-type` | 0 `PAYLOAD_DEEPSTREAM`、1 `PAYLOAD_DEEPSTREAM_MINIMAL`、256 `PAYLOAD_RESERVED`、257 `PAYLOAD_CUSTOM` | 0 |
| `msg2p-newapi` | 新 API，支援用 `NvDsFrameMeta` 發布多個 payload | False |
| `multiple-payloads` | 使用可從轉換函式庫接收多個 payload 的 API | False |
| `debug-payload-dir` | 傾印除錯用 payload 的目錄 | — |
| `in` / `out` | 靜態輸入／輸出 | — |

## NvDsMsgConvBroker

整合版，參數即上述兩者的合併，轉換端加 `msg-conv-` 前綴，broker 端加 `msg-broker-` 前綴：`msg-conv-config`、`msg-conv-msg2p-lib`、`msg-conv-payload-type`、`msg-conv-comp-id`、`msg-broker-config`、`msg-broker-conn-str`、`msg-broker-proto-lib`、`msg-broker-comp-id`；另有 `disable-msgconv`（預設 False）、`multiple-payloads`、`new-api`、`sync`（預設 True）、`topic`、`debug-payload-dir`、`in`。
