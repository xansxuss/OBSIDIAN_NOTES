---
title: DeepStream 6.4 官方文件 - DeepStream Reference Application (deepstream-test5 app)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_ref_app_test5.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: deepstream-test5建立在deepstream-app之上，示範雲端訊息傳送/接收、事件式智慧錄影(Smart Record)、OTA模型更新。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - deepstream-test5
  - SmartRecord
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream Reference Application (deepstream-test5 app)

## 功能概述

`deepstream-test5-app` 建立在 [[DS640-SA-03-deepstream-app]] 之上，在一般推論管線之外額外支援：

1. **把訊息送往後端伺服器**（透過 [[DS640-PG-Gst-nvmsgconv]] + [[DS640-PG-Gst-nvmsgbroker]]）
2. **作為訊息消費端（message consumer）接收後端訊息**
3. 依接收到的訊息**觸發事件式錄影**
4. **OTA（On-The-Air）模型更新**
5. 透過 REST API 做**感測器佈建（Sensor Provisioning）**支援

## IoT 協定支援與雲端設定

`nvmsgbroker` 插件支援的 IoT 協定（Kafka、Azure、AMQP 等）詳見 [[DS640-PG-Gst-nvmsgbroker]]；`[sink]` 群組搭配 `type=6` 可啟用 `nvmsgconv`/`nvmsgbroker` 的對應設定（參見 [[DS640-SA-03-deepstream-app]] 的設定群組說明）。

## Message Consumer（訊息消費端）

`deepstream-test5-app` 可設定為**雲端訊息消費端**，解析收到的訊息後依內容觸發對應動作（實作細節參考 `deepstream_c2d_msg*` 原始檔），需配置 `[message-consumer]` 群組。

## Smart Record（事件式智慧錄影）

可依伺服器端送來的事件，觸發**原始影像的錄影**，避免全程錄影佔用儲存空間。目前僅支援 **RTSP（type=4）**來源啟用智慧錄影，於 `[sourceX]` 群組設定：

| `smart-record` 值 | 說明 |
|---|---|
| `0` | 停用（預設） |
| `1` | 僅透過雲端事件觸發 |
| `2` | 透過雲端事件 **與** 本地事件觸發 |

預設參數：錄影快取(cache) 30 秒、容器格式 MP4、預設錄影長度 10 秒、觸發間隔 10 秒、檔名前綴 `Smart_Record`。觸發訊息為最小 JSON 格式，含 `command`（`start-recording`/`stop-recording`）、`start`（時間戳，如 `"2020-05-18T20:02:00.051Z"`）、`sensor.id` 等欄位。

## OTA 模型更新

支援在應用程式**不中斷運作**的情況下動態更新推論模型。

## 相關筆記

- [[DS640-SA-03-deepstream-app]] — 本範例所建立的基礎參考應用程式
- [[DS640-PG-Gst-nvmsgconv]] / [[DS640-PG-Gst-nvmsgbroker]] — 雲端訊息傳送所需插件
- [[project-556-ai-alert]] — 使用者自有的MQTT多路推論告警主程式，可對照本範例的雲端訊息/智慧錄影設計
