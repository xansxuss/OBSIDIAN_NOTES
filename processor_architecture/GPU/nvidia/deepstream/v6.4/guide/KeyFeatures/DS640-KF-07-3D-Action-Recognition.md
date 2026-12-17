---
title: DeepStream 6.4 官方文件 - DeepStream 3D Action Recognition App
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_3D_Action.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: deepstream-3d-action-recognition範例，TAO 3D/2D動作辨識模型(NCDHW/NSHW)，nvdspreprocess時序批次處理。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/KeyFeatures
tags:
  - DeepStream
  - deepstream-6.4
  - KeyFeatures
  - ActionRecognition
  - TAO
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream 3D Action Recognition App

## 功能概述

`deepstream-3d-action-recognition` 範例應用程式（位於 `sources/apps/sample_apps/deepstream-3d-action-recognition`）示範基於**序列批次處理（sequence batching）**的 **3D 或 2D 模型推論管線**，用於**動作辨識**。

## 架構原理

`Gst-nvdspreprocess` 插件會**重新處理**送往 [[DS640-PG-Gst-nvinfer]] 的輸入張量：它載入一個**自訂序列前處理函式庫** `libnvds_custom_sequence_preprocess.so`，執行：
1. **時序批次（temporal batching）**：將連續多幀累積成序列
2. **空間批次（spatial batching）**：對多個 ROI、多路串流做批次

該自訂函式庫會先**正規化**每個裁切出的 ROI 畫面，累積進緩衝序列；時序批次就緒後再進行跨 ROI/跨串流的空間批次，最終將批次完成的張量緩衝區交回 `Gst-nvdspreprocess`，由其附加為前處理輸入metadata，傳遞給下游 `Gst-nvinfer` 做推論。應用程式會探測張量資料與動作分類結果，轉換成顯示用metadata輸出到畫面。

## 模型規格

此 3D/2D 模型由 **NVIDIA TAO Toolkit** 預先訓練（來源：NGC `nvidia:tao:actionrecognitionnet`，可辨識 `push`、`fall_floor`、`walk`、`run`、`ride_bike` 5類動作）：

| 模型 | 輸入張量形狀 |
|---|---|
| 3D 模型（`resnet18_3d_rgb_hmdb5_32`） | **NCDHW**：N=批次總ROI數、C=通道數(須為3)、D=連續幀序列長度(>1)、H/W=高寬 |
| 2D 模型（`resnet18_2d_rgb_hmdb5_32`） | **NSHW**：S = 通道數×序列長度（由[C,D]重塑而來） |

## 時序取樣參數（subsample / stride）

假設輸入幀序為 1,2,3...15...：
- `subsample=1`：前處理函式庫**先抽幀**再處理，例如抽取 1,3,5,7,9... 依序送往推論
- `subsample=0, stride=2`：直接做**滑動視窗**切分，例如 Batch A=[1,2,3,4,5...], Batch B=[3,4,5,6,7...]
- `subsample=1, stride=2`：**先抽幀再滑動視窗**，抽幀後序列為 1,3,5,7,9,11...，再於此結果上做滑動切分

## 主要設定項（`[action-recognition]` 群組）

| 參數 | 說明 |
|---|---|
| `uri-list` | 來源串流清單（分號分隔） |
| `display-sync` | 是否依時間戳同步顯示 |
| `preprocess-config` | `Gst-nvdspreprocess` 插件設定檔路徑，如 `config_preprocess_3d_custom.txt` |
| `infer-config` | `Gst-nvinfer` 設定檔路徑 |
| `muxer-height` / `muxer-width` | [[DS640-PG-Gst-nvstreammux]] 輸出解析度 |
| `muxer-batch-timeout` | 批次推送逾時（微秒） |
| `tiler-height` / `tiler-width` | 平鋪顯示解析度 |

搭配 **DS-Triton** 推論時，需改用 `deepstream_triton_action_recognition_config.txt`，並指定 `triton-infer-config` 設定檔。自訂序列前處理須在 `nvinfer`/`nvinferserver` 設定中指定 `network-input-order=2`（CUSTOM）。

## 相關筆記

- [[DS640-PG-Gst-nvinfer]] — 本功能下游的推論插件
- [[DS640-PG-Gst-nvstreammux]] — `muxer-*` 參數所屬的串流合併插件
- [[DS640-TAO-Integration]] — TAO預訓練模型整合總覽
