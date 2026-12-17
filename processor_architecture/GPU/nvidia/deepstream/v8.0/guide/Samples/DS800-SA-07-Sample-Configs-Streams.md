---
title: "DeepStream 8.0 範例設定檔與測試串流"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_sample_configs_streams.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-15
description: DeepStream 8.0 SDK內建samples目錄的設定檔、測試媒體與預訓練模型內容總覽
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Samples
tags:
  - DeepStream
  - NVIDIA
  - 設定檔
  - 範例串流
---

## 概述

本篇整理 DeepStream 8.0 SDK 安裝包中 `samples/` 目錄下的設定檔、測試媒體、預訓練模型與輔助腳本內容，方便查閱各參考應用實際可用的設定檔位置。

## samples/configs/deepstream-app

[[DS800-SA-03-Ref-App-Deepstream]] 的設定檔集合，涵蓋：
- 30路與4路解碼＋推論場景
- 追蹤器：IOU、NvSORT、NvDeepSORT、NvDCF 各變體
- 次要分類器（secondary classifier）
- 前處理（preprocess）
- USB / CSI 攝影機輸入（**CSI 僅限 Jetson**）
- Demux 模式
- [[Gst-nvstreammux]] 新版設定

> 其中 GPU 1 的設定檔**僅適用 x86**平台。

## samples/configs/deepstream-app-triton

使用 Triton Inference Server 的參考應用設定檔，涵蓋：
- 30路 / 4路解碼
- 搭配次要分類器與追蹤器
- 單一來源分類（classification）
- 分割（segmentation）、偵測（detection）

同時包含 [[DS800-PG-Gst-nvinferserver]] 元件用的主要偵測器與車輛款式/類型分類器設定檔。

## samples/configs/deepstream-app-triton-grpc

與上述相同，但改用 **gRPC** 協定與 Triton 溝通，同樣提供30路與4路版本以及對應的 nvinferserver 元件設定檔。

## samples/configs/tao_pretrained_models

提供取得 TAO Toolkit 預訓練模型與設定檔的說明文件（README）。

## samples/streams

測試媒體檔案，包含：
- H.264 / H.265 / MJPEG / elementary-stream 格式影片
- JPEG 靜態影像
- 數個 360 度環景攝影機串流
- 音訊 WAV 檔
- 點雲（point cloud）輸入資料（供 Lidar 應用使用）

## samples/models

內建的範例模型：
- **主要偵測器**：ResNet18，4類別，輸入尺寸 960×544
- **車輛款式分類器**：ResNet18，20類別，輸入尺寸 224×224
- **車輛類型分類器**：ResNet18，6類別，輸入尺寸 224×224

## 輔助腳本

| 腳本 | 用途 |
|------|------|
| `prepare_classification_test_video.sh` | 產生分類測試用影片（需 ffmpeg） |
| `prepare_ds_triton_model_repo.sh` | 準備 Triton 模型倉儲(model repository) |
| `prepare_ds_triton_tao_model_repo.sh` | 下載 TAO 模型供 Triton 使用 |
| `uninstall.sh` | 移除先前的 DeepStream 安裝 |

## 相關筆記

- [[DS800-SA-03-Ref-App-Deepstream]] — deepstream-app 參考應用
- [[DS800-PG-Gst-nvinferserver]] — Triton 推論插件
