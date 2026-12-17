---
title: DeepStream 6.4 官方文件 - Sample Configurations and Streams
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_sample_configs_streams.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DS6.4套件內samples目錄結構說明，含deepstream-app設定檔、Triton推論設定檔、測試串流與模型檔案。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - config
  - nvidia
---

# DeepStream 6.4 官方文件 - Sample Configurations and Streams

## 套件內容

`samples/` 目錄包含執行範例應用程式所需的**設定檔、測試串流與模型**，主要子目錄：

| 子目錄 | 說明 |
|---|---|
| `samples/configs/deepstream-app/` | [[DS640-SA-03-deepstream-app]] 參考應用程式的設定檔，例如 `source30_1080p_dec_infer-resnet_tiled_display_int8.txt`（展示30路串流解碼+主推論） |
| `samples/configs/deepstream-app-triton/` | 搭配 **Triton Inference Server** 推論的設定檔版本 |
| `samples/configs/tao_pretrained_models/` | TAO Toolkit 預訓練模型相關設定檔（搭配[[DS640-TAO-Integration]]） |
| `samples/streams/` | 測試用影音串流檔案（如 `sample_1080p_h264.mp4`） |
| `samples/models/` | 範例模型檔案（如 resnet10.caffemodel、SONYC音訊分類ONNX模型等） |

## 執行方式提醒

- 設定檔內若使用**新版 nvstreammux**（參見 [[DS640-PG-Gst-nvstreammux-New]]），需設定環境變數 `USE_NEW_NVSTREAMMUX=yes`
- 可用 `deepstream-app --help` 查看應用程式的完整命令列用法

## 相關筆記

- [[DS640-SA-03-deepstream-app]] — 本頁設定檔對應的參考應用程式
- [[DS640-TAO-Integration]] — TAO預訓練模型設定檔的使用方式
