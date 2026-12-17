---
title: DeepStream 6.4 官方文件 - DeepStream With REST API Server (Alpha)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_RestServer.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: nvds_rest_server(Alpha,DS6.2起)基於Civetweb+jsoncpp的REST API伺服器，執行期更新插件參數與動態增減串流。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - REST-API
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream With REST API Server (Alpha)

## 功能概述

自 **DeepStream 6.2** 起支援（目前仍為 **Alpha** 階段），讓 DeepStream 應用程式以**伺服器模式**運作，透過 **REST API** 在**執行期（runtime）**動態調整特定元件的參數。底層以開源 **Civetweb** 函式庫實作 HTTP 伺服器處理各 REST API 端點，並以開源 **jsoncpp** 函式庫解析 JSON 格式的請求內容（payload）。

## 支援的 REST API 類別

| 群組/元件 | 可調整項目 |
|---|---|
| **nvdspreprocess** | 更新 ROI 設定（`/roi/update`） |
| **nvv4l2decoder** | `drop-frame-interval` 屬性更新 |
| **nvdsinfer** | `interval`（推論間隔）屬性更新 |
| **串流層級** | 串流的新增與移除（Stream addition/removal） |

## 與 nvmultiurisrcbin 的整合

自 **DS 6.2** 起，`nvds_rest_server` 函式庫整合進 [[DS640-PG-Gst-nvmultiurisrcbin]]，支援**執行期動態新增/移除感測器（串流）**：

```bash
curl -XPOST 'http://localhost:9000/stream/remove' -d '{
    "key": "sensor",
    "value": {
        "camera_id": "uniqueSensorID1",
        "camera_name": "front_door",
        "camera_url": "file:///opt/nvidia/deepstream/..."
    }
}'
```

官方範例 `deepstream-server-app` 示範了透過 REST API 在執行期設定 DeepStream 插件參數，可選擇使用 `nvmultiurisrcbin` 或直接呼叫底層 `nvds_rest_server` 函式庫 API。

## 自訂 REST API 端點

開發者可依需求自行擴充新的 REST API 端點：
1. 定義並實作該元件/群組專屬的自訂端點
2. 以 Civetweb 的 `httpServerHandler->addHandler` 介面**註冊**該處理函式
3. 定義並實作對應的**負載解析函式**，解析該自訂端點收到的 HTTP 請求內容（可自訂資料結構）

> 原始碼位置：`sources/libs/nvds_rest_server/nvds_rest_server.cpp`；詳細應用程式使用方式、payload schema 與完整端點清單，參見 `sources/apps/sample_apps/deepstream-server/README`。

## 相關筆記

- [[DS640-PG-Gst-nvmultiurisrcbin]] — 內建整合REST Server的官方bin元件
- [[DS640-KF-02-IoT]] — 另一項雲端互動相關功能（Cloud-to-Edge訊息），與REST API同屬執行期動態控制範疇
