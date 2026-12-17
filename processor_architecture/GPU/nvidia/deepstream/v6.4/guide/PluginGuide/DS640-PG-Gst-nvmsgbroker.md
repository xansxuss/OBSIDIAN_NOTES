---
title: DeepStream 6.4 插件指南 - Gst-nvmsgbroker
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvmsgbroker.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvmsgbroker以協定轉接器(Kafka/Azure IoT/AMQP/Redis等)將payload送往後端伺服器，nvds_msgapi介面。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvmsgbroker
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvmsgbroker

## 功能概述

`Gst-nvmsgbroker` 是管線末端的 **sink 元件**，負責把 [[DS640-PG-Gst-nvmsgconv]] 產生的 payload 訊息，透過指定的通訊協定**送往後端伺服器**（雲端資料儲存、告警系統、資料庫等）。插件接受任何已附加 `NvDsPayload` metadata 的 buffer，透過 **`nvds_msgapi_*`** 介面呼叫實際的協定轉接器（protocol adapter）完成傳送。

## 支援的協定轉接器

| 協定 | 說明 | 首次支援版本 |
|---|---|---|
| **Kafka** | Kafka 協定轉接器 | DS 3.0 |
| **Azure IoT** | 與 Azure IoT 框架整合 | DS 4.0 |
| **AMQP** | AMQP 0-9-1 協定轉接器實作 | DS 4.0 |
| **Redis** | 使用 Redis Streams 的 Redis 協定轉接器 | DS 5.1 |
| **MQTT** | 使用 Eclipse Mosquitto 的 MQTT 協定轉接器 | DS 6.3（6.4 已可用） |

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `proto-lib` | 實作 `nvds_msgapi_*` 介面的協定轉接器函式庫 `.so` 絕對路徑，例如 `libnvds_kafka_proto.so` |
| `conn-str` | 連線字串，格式依協定而異（如 broker 位址;port;topic） |
| `config` | 協定專屬設定檔路徑 |
| `topic` | 訊息主題（topic） |
| `comp-id` | 元件 ID |
| `new-api` | `0`=直接使用協定轉接器API；`1`=透過 msgbroker 函式庫的包裝 API（`nv_msgbroker`） |
| `sleep-time` | 傳送間隔（整數，需為非負值；設定過大數值易導致傳送失敗） |

## 自訂協定轉接器（`nvds_msgapi` 介面）

若官方內建的協定不符需求，開發者可自行實作 `nvds_msgapi` 介面（連線建立、同步/非同步訊息傳送、連線終止等函式），並透過 `proto-lib` 屬性指定自己的轉接器函式庫，藉此整合任意後端系統。6.4 起所有官方隨附的協定轉接器原始碼位於 `sources/libs/*_protocol_adaptor`（自 7.1 起才明確開放，6.4 時部分協定仍為封閉原始碼）。

## 相關筆記

- [[DS640-PG-Gst-nvmsgconv]] — 上游產生本插件所需的 `NvDsPayload`
- [[project-556-ai-alert]] — 使用者目前以自訂 MQTT 多路推論告警主程式實作類似功能；若改用 DeepStream 內建管線，`nvmsgbroker` 的 MQTT 轉接器（DS 6.3+ 已支援）可直接取代自建的 MQTT 發送邏輯
