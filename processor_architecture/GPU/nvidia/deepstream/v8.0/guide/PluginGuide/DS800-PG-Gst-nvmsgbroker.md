---
title: DeepStream 8.0 Gst-nvmsgbroker 插件
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvmsgbroker.html
author: NVIDIA
published:
created: 2026-12-11
description: Gst-nvmsgbroker訊息傳送sink插件：GObject屬性、Kafka/Azure/AMQP/Redis/MQTT protocol adapter設定與nv_msgbroker函式庫API。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - Gst-nvmsgbroker
  - Kafka
  - MQTT
  - IoT
---

# DeepStream 8.0 Gst-nvmsgbroker 插件

## 一、功能概述

- **Sink 插件**，將 payload 訊息發布到遠端伺服器
- 透過實作 `nvds_msgapi_*` 介面的 **protocol adapter 函式庫**運作
- 輸入：帶 `NvDsPayload` metadata 的 GstBuffer（由 [[DS800-PG-Gst-nvmsgconv]] 產生）；無輸出

## 二、GObject 屬性

| 屬性 | 說明 | 值 |
|------|------|-----|
| `proto-lib` | protocol adapter `.so` 路徑 | String |
| `conn-str` | 伺服器端點 `<name>;<port>;<specifier>`（格式依 adapter） | String |
| `config` | adapter 設定檔路徑 | String |
| `topic` | 訊息 topic（依 adapter 可為 stream / route） | String |
| `comp-id` | 只處理特定元件的 metadata（預設全部） | Int |
| `sleep-time` | `do_work` 呼叫間隔（ms）；Azure 建議 ≥ 10 | Int ≥ 0 |
| `new-api` | 0 直接呼叫 adapter API；1 使用 nv_msgbroker 包裝層 | Int |

## 三、Protocol Adapters

| Adapter | 函式庫 | `conn-str` | 主要設定 / 憑證 |
|---------|--------|-----------|------------------|
| Kafka | `libnvds_kafka_proto.so` | `<broker>;<port>` | `[message-broker]` 內 `proto-cfg`（librdkafka 參數）、`partition-key`、`consumer-group-id`；需 librdkafka |
| Azure 裝置端 | `libnvds_azure_proto.so` | `HostName=<hub>.azure-devices.net;DeviceId=<id>;SharedAccessKey=<key>` | `custom_msg_properties`；**忽略 topic**；需 Azure IoT C SDK |
| Azure 模組端 | `libnvds_azure_edge_proto.so` | 留空，讀 `/etc/iotedge/config.yaml` | `topic` 設定訊息路由 |
| AMQP 0-9-1 | `libnvds_amqp_proto.so` | `hostname;<port>;username` | `hostname`、`port`、`exchange`、`topic`；帳密環境變數 `USER_AMQP` / `PASSWORD_AMQP` |
| Redis Streams | `libnvds_redis_proto.so` | `hostname;6379` | `hostname`、`port`、`password`、`payloadkey`、`consumergroup`；密碼 `PASSWORD_REDIS` |
| MQTT（Mosquitto） | `libnvds_mqtt_proto.so` | `hostname;<port>` | `username`、`password`、`client-id`、`enable-tls`；帳密 `USER_MQTT` / `PASSWORD_MQTT`；**不支援同步傳送** |

### 設定範例

```ini
# Kafka：cfg_kafka.txt
[message-broker]
proto-cfg="message.timeout.ms=2000;retries=5"
consumer-group-id=groupid
partition-key=keyid
```

```bash
export USER_MQTT=user PASSWORD_MQTT=pass
nvmsgbroker proto-lib=/opt/nvidia/deepstream/deepstream/lib/libnvds_mqtt_proto.so \
  conn-str="localhost;1883" topic=ds/events
```

## 四、nv_msgbroker 函式庫 API

| 函式 | 說明 |
|------|------|
| `nv_msgbroker_connect(conn_str, proto_lib, connect_cb, cfg)` | 建立連線，回傳 handle |
| `nv_msgbroker_send_async(h, message, cb, user_ctx)` | 非同步送出 |
| `nv_msgbroker_subscribe(h, topics, num_topics, cb, user_ctx)` | 訂閱 topic |
| `nv_msgbroker_disconnect(h)` | 關閉連線並釋放資源 |
| `nv_msgbroker_version()` | 回傳函式庫版本 |

`cfg_nvmsgbroker.txt` 可設：`auto-reconnect`、`retry-interval`、`max-retry-limit`、`work-interval`（預設 10000 µs）；**MQTT 不支援 auto-reconnect**。

## 五、雲端到裝置（C2D）訊息

透過 subscribe API（`nvds_msgapi_subscribe` / `nv_msgbroker_subscribe`）從外部端點接收訊息，以 callback 處理；Kafka 支援此路徑，Azure 裝置端不支援 topic。

## 六、原始碼

Protocol adapter 與 nvmsgbroker API 原始碼（AMQP、Azure、Kafka、MQTT、Redis）皆已釋出，可自行修改編譯。

## 相關筆記

- [[DS800-PG-Gst-nvmsgconv]] — payload 產生
