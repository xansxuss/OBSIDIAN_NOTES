---
title: DeepStream 6.4 插件指南 - Gst-nvmsgconv
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvmsgconv.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvmsgconv將metadata轉換成訊息payload(JSON)，DeepStream schema(full/minimal)與自訂schema、新舊API差異。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvmsgconv
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvmsgconv

## 功能概述

`Gst-nvmsgconv` 負責將 DeepStream 的 metadata **轉換成訊息 payload**（JSON 格式），為後續 [[DS640-PG-Gst-nvmsgbroker]] 傳送到後端（雲端、資料庫、告警系統等）做準備。插件透過底層 `nvmsgconv` 函式庫提供 payload 產生 API。

## 兩種資料來源 API

| API | 資料來源 | 說明 |
|---|---|---|
| **舊 API**（`nvds_msg2p_generate`） | `NvDsEventMsgMeta` | 需應用程式自行建立並附加事件訊息 metadata（`NVDS_EVENT_MSG_META`），再交由本插件轉換 |
| **新 API**（`nvds_msg2p_generate_new`，`msg2p-newapi=true`） | `NvDsFrameMeta`/`NvDsObjectMeta` | 直接解析 Gst Buffer 中標準的畫面/物件 metadata 欄位產生 payload，應用程式不需手動建立/銷毀 payload 物件 |

## Schema 類型

- **PAYLOAD_DEEPSTREAM**：完整版 DeepStream 訊息 schema
- **PAYLOAD_DEEPSTREAM_MINIMAL**：精簡版（最小化傳輸資料量，適合頻寬有限場景）
- **PAYLOAD_CUSTOM**：自訂 schema，透過實作 `nvds_msg2p` 介面並以 `msg2p-lib` 屬性指定自訂函式庫

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `config` | 設定檔路徑，定義感測器/地點/模組的靜態屬性（支援 key-value 文字檔或 CSV 格式） |
| `msg2p-lib` | 自訂 payload 產生函式庫 `.so` 路徑（搭配 `payload-type=PAYLOAD_CUSTOM`） |
| `payload-type` | Schema 類型（見上） |
| `comp-id` | 元件 ID |
| `msg2p-newapi` | 是否啟用新 API（直接解析 `NvDsFrameMeta`/`NvDsObjectMeta`） |
| `multiple-payloads` | 是否產生多筆 payload（一個批次拆成多則訊息） |
| `debug-payload-dir` | 除錯用：將產生的 payload 傾印到指定目錄 |

## 輸出

產生的 payload（`NvDsPayload`）以 `NVDS_PAYLOAD_META` 類型的 user metadata 附加回輸入 buffer，供下游 `Gst-nvmsgbroker` 讀取並送出。

## 相關筆記

- [[DS640-PG-Gst-nvmsgbroker]] — 消費本插件產生的 payload，實際送往後端
- [[project-556-ai-alert]] — 使用者的 MQTT 多路推論告警主程式，若改用DeepStream內建機制，nvmsgconv+nvmsgbroker 是官方建議的告警訊息管線
