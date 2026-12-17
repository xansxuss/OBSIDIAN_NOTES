---
title: DeepStream 6.4 官方文件 - Smart Video Record
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_Smart_video.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 事件式智慧錄影模組，NvDsSRContext API、影像快取機制(事件前後畫面)、MP4/MKV容器、含音訊錄製。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - SmartRecord
  - nvidia
---

# DeepStream 6.4 官方文件 - Smart Video Record

## 功能概述

**Smart Video Record（智慧錄影）**用於**事件觸發式**（本地或雲端事件）的原始影像錄製，只在有重要事件發生時才錄影，而非全程錄影，可與推論管線**並行執行**不互相影響。自 **DeepStream 6.0** 起，智慧錄影**同時支援音訊與視訊**，並將兩者封裝進同一個容器檔。

## 影像快取機制

系統維護一個**影像快取（video cache）**，確保錄製的影片同時含有**事件發生前與發生後**的畫面，快取大小可依使用場景調整。快取中儲存的是**已編碼**的畫面（以節省 CPU 記憶體）。由於快取中的第一幀未必是 I-frame，系統會捨棄部分畫面以滿足此條件，因此**實際產生的影片長度可能略短於設定值**。

## Smart Video Record 模組 API

| API | 說明 |
|---|---|
| `NvDsSRCreate(NvDsSRContext **ctx, NvDsSRInitParams *params)` | 建立智慧錄影實例，回傳配置好的 `NvDsSRContext` |
| `NvDsSRStart(ctx, sessionId, startTime, duration, userData)` | 開始錄影；`startTime` 為相對目前時間往前推的秒數（須小於快取大小），`duration` 為錄影長度秒數 |
| `NvDsSRStop(ctx, sessionId)` | 停止指定 session 的錄影 |
| `NvDsSRDestroy(ctx)` | 釋放 `NvDsSRCreate()` 配置的資源 |

> 詳細定義見標頭檔 `gst-nvdssr.h`；實際使用範例可參考 `deepstream_source_bin.c`（搭配 [[DS640-SA-04-test5]]）與 `deepstream-testsr` 範例應用程式。

## 設定參數（`[sourceX]` 群組）

| 參數 | 說明 |
|---|---|
| `smart-rec-video-cache=<秒數>` | 影像快取大小（增加會提高記憶體用量） |
| `smart-rec-duration=<秒數>` | 錄影長度 |
| `smart-rec-start-time=<秒數>` | 開始錄影的時間點為目前時間往前推的秒數 |
| `smart-rec-default-duration=<秒數>` | 若未收到Stop事件，預設在此秒數後自動停止錄影 |
| `smart-rec-container=<0/1>` | 容器格式：`0`=MP4、`1`=MKV |
| `smart-rec-file-prefix=<前綴>` | 產生檔名的前綴（預設 `Smart_Record`，多路串流建議各自設定唯一前綴） |

## 相關筆記

- [[DS640-SA-04-test5]] — 實際啟用智慧錄影的範例應用程式（`smart-record` 屬性設定）
- [[DS640-PG-Gst-nvdsudpsrc]] — 另一類與影像串流/事件處理相關的插件
