---
title: "DeepStream 8.0 參考應用程式 — deepstream-test5"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_ref_app_test5.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-15
description: DeepStream 8.0 deepstream-test5參考應用，涵蓋雲端訊息收發、Smart Record、OTA模型更新、REST API動態來源管理
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Samples
tags:
  - DeepStream
  - NVIDIA
  - 參考應用
  - deepstream-test5
  - IoT
---

## 概述

`deepstream-test5` 在一般推論管線之外，額外支援以下進階功能：

- 將訊息送往後端伺服器
- 作為雲端訊息的消費者（consumer），依訊息內容觸發動作
- 依伺服器訊息啟動/停止事件型錄影（Smart Record）
- 動態模型更新（OTA）
- 透過 REST API 在執行期動態新增/移除感測器來源

## IoT 協定支援

支援的協定（Kafka、Azure、AMQP 等）來自 [[DS800-PG-Gst-nvmsgbroker]] 插件，於設定檔的 `[sink]` 群組設定 `type=6` 啟用。

## 訊息消費者(Message Consumer)

透過 `[message-consumer]` 群組訂閱雲端訊息，預設動作為事件型錄影；其他類型訊息的客製處理邏輯需開發者自行實作，可參考 `deepstream_c2d_msg*` 相關檔案的實作方式。

## Smart Record

- 於 `[sourceX]` 群組設定 `smart-record` 啟用，**僅支援 source type 4（RTSP）**
- `smart-record=1`：僅由雲端訊息觸發
- `smart-record=2`：雲端訊息 + 本機事件，本機事件預設每10秒觸發一次start/stop
- 雲端觸發訊息需包含：`command`（start-recording / stop-recording）、`start`/`end` 時間戳記、`sensor.id`

## OTA（On-the-Fly）模型更新

```bash
deepstream-test5-app -o <ota_override_file>
```

- 應用程式執行中編輯並儲存 `<ota_override_file>` 即可觸發模型更新
- **僅支援主要模型（Primary GIE）更新**
- 前提：新模型網路參數需相同，需自行提供對應的 engine 或 cache 檔；切換後 override 檔中其他 Primary GIE 設定會被忽略
- 更新失敗時會印出錯誤訊息並維持使用舊模型
- `config-file` 參數可用於抑制設定解析錯誤訊息

## 執行期動態來源新增/移除（REST API）

- 於 `[source-list]` 設定 `use-nvmultiurisrcbin=1`
- 範例設定檔：`test5_config_file_nvmultiurisrcbin_src_list_attr_all.txt`
- 應用程式啟動時以2路來源開始；預設 `drop-pipeline-eos` 設定會讓管線在最後一路串流結束後仍保持運作，以便繼續接受新感測器
- 可選設定：`stream-name-display=1`（FPS log 顯示串流名稱）、`square-seq-grid=1`（新增來源時重用空白圖格）

### 執行方式（REST API 感測器範例）

```bash
cd /opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-test5/configs
deepstream-test5-app -c test5_config_file_nvmultiurisrcbin_src_list_attr_all.txt
```

## 相關筆記

- [[DS800-SA-03-Ref-App-Deepstream]] — 基礎參考應用 deepstream-app
- [[DS800-PG-Gst-nvmultiurisrcbin]] — 動態多來源管理插件
- [[DS800-PG-Gst-nvmsgbroker]] / [[DS800-PG-Gst-nvmsgconv]] — 雲端訊息轉換與轉發
