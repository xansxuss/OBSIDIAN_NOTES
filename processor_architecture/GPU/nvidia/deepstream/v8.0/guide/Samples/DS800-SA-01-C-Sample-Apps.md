---
title: "DeepStream 8.0 Samples — C/C++ 範例程式總覽"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_C_Sample_Apps.html
author:
published:
created: 2026-11-20
description: DeepStream 8.0 全部 34 個 C/C++ 範例程式的路徑與功能說明
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Samples
tags:
  - DeepStream
  - NVIDIA
  - 範例程式
  - CPP
  - GStreamer
---

## 概述

DeepStream SDK 安裝包含 34 個 C/C++ 範例程式，位於 `/opt/nvidia/deepstream/deepstream-8.0/sources/` 下。  
原始碼路徑皆相對於 `sources/` 目錄。

---

## 基礎測試應用程式（test1~test5）

| 範例 | 路徑 | 說明 |
|------|------|------|
| deepstream-test1 | `apps/sample_apps/deepstream-test1` | 單路 H.264 串流：filesrc → decode → nvstreammux → nvinfer → nvdsosd → renderer |
| deepstream-test2 | `apps/sample_apps/deepstream-test2` | 在 test1 基礎上加入追蹤器與兩個二次分類器 |
| deepstream-test3 | `apps/sample_apps/deepstream-test3` | 多路輸入（uridecodebin）、批次合成、metadata 擷取 |
| deepstream-test4 | `apps/sample_apps/deepstream-test4` | 訊息轉換（nvmsgconv）+ Broker 插件（nvmsgbroker），車輛/人物事件訊息 |
| deepstream-test5 | `apps/sample_apps/deepstream-test5` | 多串流訊息推送（Kafka/Azure），以 config 驅動 broker sink |

---

## 參考應用程式

| 範例 | 路徑 | 說明 |
|------|------|------|
| deepstream-app | `apps/sample_apps/deepstream-app` | 完整參考應用程式，含偵測 + 兩個分類器，以 config 設定 |
| deepstream-server | `apps/sample_apps/deepstream-server` | 透過 REST API 動態控制管線 |

---

## 感測器融合與 3D 應用

| 範例 | 路徑 | 說明 |
|------|------|------|
| deepstream-3d-lidar-sensor-fusion | `apps/sample_apps/deepstream-3d-lidar-sensor-fusion` | DS3D 感測器融合：BEVFusion（6 相機 + LiDAR）、V2X 模型 |
| deepstream-3d-depth-camera | `apps/sample_apps/deepstream-3d-depth-camera` | 深度相機擷取、3D 點雲渲染 |
| deepstream-lidar-inference-app | `apps/sample_apps/deepstream-lidar-inference-app` | PointPillar 推論（Triton）+ GLES 渲染 |
| deepstream-3d-action-recognition | `apps/sample_apps/deepstream-3d-action-recognition` | 2D/3D 動作辨識（序列批次） |

---

## 影像與光流

| 範例 | 路徑 | 說明 |
|------|------|------|
| deepstream-nvof-test | `apps/sample_apps/deepstream-nvof-test` | 光流（運動向量 metadata）與視覺化 |
| deepstream-image-decode-test | `apps/sample_apps/deepstream-image-decode-test` | MJPEG/JPEG 靜態圖解碼（基於 test3） |
| deepstream-image-meta-test | `apps/sample_apps/deepstream-image-meta-test` | 將編碼影像附加為 metadata 並儲存為 JPEG |
| deepstream-opencv-test | `apps/sample_apps/deepstream-opencv-test` | 在 dsexample 插件中使用 OpenCV（需 `WITH_OPENCV=1`） |
| deepstream-can-orientation-app | `apps/sample_apps/deepstream-can-orientation-app` | 罐頭方向偵測（VPI template matching） |

---

## Metadata 與自訂處理

| 範例 | 路徑 | 說明 |
|------|------|------|
| deepstream-user-metadata-test | `apps/sample_apps/deepstream-user-metadata-test` | 自訂 metadata 附加與跨元件讀取 |
| deepstream-gst-metadata-test | `apps/sample_apps/deepstream-gst-metadata-test` | nvstreammux 前設定 metadata、後端讀取 |
| deepstream-infer-tensor-meta-app | `apps/sample_apps/deepstream-infer-tensor-meta-app` | nvinfer 原始張量輸出作為 metadata（需手動編譯） |
| deepstream-preprocess-test | `apps/sample_apps/deepstream-preprocess-test` | 對每路串流 ROI 區域進行自訂前處理再推論 |
| deepstream-nvdsanalytics-test | `apps/sample_apps/deepstream-nvdsanalytics-test` | 批次分析：ROI 過濾、越線、方向、人群密度 |

---

## 資料輸入輸出與 IPC

| 範例 | 路徑 | 說明 |
|------|------|------|
| deepstream-appsrc-test | `apps/sample_apps/deepstream-appsrc-test` | AppSrc / AppSink 介接外部資料 |
| deepstream-appsrc-cuda-test | `apps/sample_apps/deepstream-appsrc-cuda-test` | 外部 CUDA 幀送入管線 |
| deepstream-dewarper-test | `apps/sample_apps/deepstream-dewarper-test` | 360° 相機去魚眼（CSV 校正檔） |
| deepstream-ipc-test-app | `apps/sample_apps/deepstream-ipc-test-app` | 跨行程共享解碼器緩衝區（IPC sink/src，Jetson） |
| deepstream-ucx-test | `apps/sample_apps/deepstream-ucx-test` | gst-nvdsucx 通訊插件（kernel 5.15 驗證） |
| deepstream-multigpu-nvlink-test | `apps/sample_apps/deepstream-multigpu-nvlink-test` | NVLink 多 GPU 管線（gst-nvdsxfer） |

---

## 訊息傳遞與雲端

| 範例 | 路徑 | 說明 |
|------|------|------|
| AMQP protocol test | `libs/amqp_protocol_adaptor` | AMQP 協定測試 |
| Azure MQTT test | `libs/azure_protocol_adaptor` | Azure IoT device-to-edge/cloud MQTT 訊息 |

---

## 其他特殊應用

| 範例 | 路徑 | 說明 |
|------|------|------|
| deepstream-transfer-learning-app | `apps/sample_apps/deepstream-transfer-learning-app` | 儲存低信心物件影像供後續訓練 |
| deepstream-testsr | `apps/sample_apps/deepstream-testsr` | 事件觸發智慧錄影（Smart Record） |
| deepstream-avsync-app（Alpha） | `apps/sample_apps/deepstream-avsync-app` | 音訊/影像/文字同步（需 Riva ASR） |
| deepstream-nmos | `apps/sample_apps/deepstream-nmos` | 以 NMOS Node 型態整合，支援 controller 動態重設管線 |
| Triton Ensemble Example | `sources/TritonBackendEnsemble` | Triton Ensemble config + 自訂 C++ backend + 多輸入張量（stream ID） |

---

## 相關筆記

- [[DS800-PG-Gst-nvinfer]] — 推論插件
- [[DS800-PG-Gst-nvtracker]] — 追蹤插件
- [[DS800-PG-Gst-nvdsxfer]] — NVLink 跨 GPU 傳輸
- [[DS800-PG-Gst-nvdspreprocess]] — 自訂前處理
