---
title: "DeepStream 8.0 Plugin Guide — Gst-nvmultiurisrcbin"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvmultiurisrcbin.html
author:
published:
created: 2026-11-20
description: Gst-nvmultiurisrcbin 多 URI 來源管理插件的動態串流增減、REST API 控制與主要屬性
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvmultiurisrcbin
  - 動態串流
  - RESTAPI
---

## 功能概述

Gst-nvmultiurisrcbin 整合 `nvds_rest_server`、`nvurisrcbin` 與 `nvstreammux` 於單一 GstBin，是建立多路 AI 分析 pipeline 的便捷入口。

- 只提供一個 source pad，輸出已批次化的 buffer
- 每路串流以唯一的 **Sensor ID + URI** 識別
- 支援 pipeline 執行中動態新增/移除串流（不需重啟）

---

## 動態增減串流

| 操作 | 說明 |
|------|------|
| 新增 | 以 Sensor ID + URI 建立新串流 |
| 移除 | 依 Sensor ID + URI 找到對應串流並移除 |
| Pad 回收 | 移除或 EOS 後，muxer 的 pad ID 會被回收重用 |

> 建議設定 `drop-pipeline-eos=1`，讓 pipeline 在最後一路串流結束後繼續運作，以接受後續新增請求。

---

## REST API 控制

| 操作 | 端點 |
|------|------|
| 新增串流 | `POST http://<ip>:<port>/api/v1/stream/add` |
| 移除串流 | `POST http://<ip>:<port>/api/v1/stream/remove` |

**必要欄位**：`camera_id`、`camera_url`、`change`（值需含 "add" 或 "remove"）

### DS 版本新增功能
| 版本 | 新增 REST 功能 |
|------|--------------|
| DS 7.0 | GET stream-info 查詢 |
| DS 7.1 | `/api/v1` 版本路徑支援 |
| DS 8.0 | DeepStream readiness 查詢；透過 REST 重新載入 nvdsanalytics config；更新 nvdstracker 設定參數 |

---

## 主要 Gst Properties

| 屬性 | 說明 | 預設值 |
|------|------|--------|
| `uri-list` | 逗號分隔的初始來源 URI 清單 | — |
| `sensor-id-list` | 與 uri-list 一一對應的 Sensor ID（需唯一） | — |
| `sensor-name-list` | 選填：Sensor 名稱清單 | — |
| `ip-address` | REST API 監聽位址 | localhost |
| `port` | REST API 連接埠（0 停用） | 9000 |
| `max-batch-size` | 此實例最多可支援的串流數 | 30 |
| `mode` | 0 純影像 / 1 純音訊 | 0 |
| `gpu-id` | 解碼與轉換所用 GPU | 0 |
| `file-loop` | 檔案來源 EOS 後是否循環播放 | false |
| `rtsp-reconnect-interval` | RTSP 無資料後強制重連秒數（0 停用） | 0 |
| `latency` | RTSP jitterbuffer 大小（毫秒） | 100 |
| `smart-record` | 智慧錄影模式（僅 RTSP 來源） | 0 |
| `drop-pipeline-eos` | 所有來源 EOS 時不向下游傳遞 EOS | false |

> `nvstreammux` 的其他屬性（除 batch-size 外）均可沿用原屬性名稱設定。

---

## 使用建議

- 設定 nvstreammux 的 `live-source=1`，讓串流數少於 max-batch-size 時仍能正常批次化
- 新版 nvstreammux 目前不支援音訊與影像並用（可能異常）

---

## 相關筆記

- [[DS800-PG-Gst-nvstreammux]] — 串流多工插件
- [[DS800-PG-Gst-nvurisrcbin]] — 單路 URI 來源插件
