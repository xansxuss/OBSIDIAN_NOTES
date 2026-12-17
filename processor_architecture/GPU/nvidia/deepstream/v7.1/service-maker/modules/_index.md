---
title: DeepStream 7.1 Service Maker 插件模組原始碼解析索引
source: /opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/
author: NVIDIA
published:
created: 2026-12-11
description: DeepStream 7.1 Service Maker 13個內建插件模組原始碼解析總索引，涵蓋BufferProbe/SignalHandler/DataFeeder/DataReceiver/SignalEmitter各類介面範例
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/service-maker/modules
tags:
  - DeepStream
  - ServiceMaker
  - deepstream-7.1
  - sample-code
  - index
---

# DeepStream 7.1 Service Maker 插件模組原始碼解析索引

> 來源目錄：`/opt/nvidia/deepstream/deepstream-7.1/service-maker/sources/modules/`。Service Maker 是 DeepStream 7.1 新增的 C++/Python 高階管線建構 API，相對傳統 `apps-common`/GStreamer 直接操作風格更物件導向。本資料夾收錄其 13 個內建插件模組的原始碼解析，每個模組對應一篇筆記。核心共用 API（`BufferProbe`/`SignalHandler`/`DataFeeder`/`DataReceiver`/`CustomFactory` 的介面階層）集中說明於 [[DS710-SM-MOD-01-AddMessageMetaProbe]] 與各篇筆記內文。

## 模組總覽

| 編號 | 模組名稱 | 基底介面 | 一句話摘要 |
|---|---|---|---|
| 01 | [[DS710-SM-MOD-01-AddMessageMetaProbe]] | `BufferProbe::IBatchMetadataOperator` | 依 `frame-interval` 屬性為物件產生 `NVDS_EVENT_MSG_META` |
| 02 | [[DS710-SM-MOD-02-KittiDumpProbe]] | `BufferProbe::IBatchMetadataOperator` | 把每幀偵測框以 KITTI 格式逐幀落檔 |
| 03 | [[DS710-SM-MOD-03-MeasureFpsProbe]] | `BufferProbe::IBatchMetadataObserver` | 獨立執行緒每 5 秒印出各路即時/累計 FPS |
| 04 | [[DS710-SM-MOD-04-MeasureLatencyProbe]] | `BufferProbe::IBufferObserver` | 呼叫 `Buffer::measureLatency()` 印出每幀端到端延遲 |
| 05 | [[DS710-SM-MOD-05-ResnetTensorParser]] | `BufferProbe::IBatchMetadataOperator` | 解析 Resnet 輸出張量＋DBSCAN 分群產生物件框 |
| 06 | [[DS710-SM-MOD-06-SampleSignalHandler]] | `SignalHandler::IActionProvider` | 掛接 `nvinfer` 的 `model-updated` 訊號印出模型更新狀態 |
| 07 | [[DS710-SM-MOD-07-SampleVideoFeeder]] | `DataFeeder::IDataProvider` | 從檔案讀取原始影像資料依記憶體策略餵給 `appsrc` |
| 08 | [[DS710-SM-MOD-08-SampleVideoProbe]] | `BufferProbe::IBatchMetadataOperator` | 統計車輛/人數並用 `DisplayMetadata` 疊字於畫面 |
| 09 | [[DS710-SM-MOD-09-SampleVideoReceiver]] | `DataReceiver::IDataConsumer` | 掛接 `appsink` 的 `new-sample` 訊號逐幀統計並印出 |
| 10 | [[DS710-SM-MOD-10-EnsembleRender]] | `DataReceiver::IDataConsumer` | 橋接 ds3d Custom Processor，動態載入渲染器處理融合結果 |
| 11 | [[DS710-SM-MOD-11-LidarFeeder]] | `DataFeeder::IDataProvider` | 橋接 ds3d Custom Processor，動態載入 LiDAR 資料讀取器 |
| 12 | [[DS710-SM-MOD-12-SmartRecordingAction]] | `SignalEmitter::IActionOwner` | 接收雲端(Kafka)指令，轉換成 `start-sr`/`stop-sr` 訊號發送 |
| 13 | [[DS710-SM-MOD-13-SmartRecordingSignal]] | `SignalHandler::IActionProvider` | 監聽 `nvdsdssr` 的 `sr-done` 訊號印出錄影完成資訊 |

## 分類觀察

- **Metadata 處理類**（`BufferProbe`，01/02/03/04/05/08）：涵蓋讀寫（`IBatchMetadataOperator`）與唯讀（`IBatchMetadataObserver`/`IBufferObserver`）兩種介面變體，涉及事件訊息、KITTI 落檔、效能量測、張量後處理、OSD 疊字等常見後處理情境。
- **資料輸入/輸出類**（`DataFeeder`/`DataReceiver`，07/09/10/11）：對應 `appsrc`/`appsink` 的資料生產與消費端，其中 10/11 另外橋接 ds3d 框架支援 LiDAR／感測器融合場景。
- **訊號掛接類**（`SignalHandler`/`SignalEmitter`，06/12/13）：涵蓋被動監聽（`SignalHandler`）與主動發送（`SignalEmitter`）兩種方向，12/13 共同構成智慧錄影（Smart Recording）功能的雲端指令/完成回報閉環。

## 相關筆記

- Task #53：Service Maker 應用範例解析（17篇，`service-maker/sources/apps/`），尚待進行。
- 傳統 DeepStream 7.1 sample_apps 原始碼解析：`v7.1/samples/_index.md`
