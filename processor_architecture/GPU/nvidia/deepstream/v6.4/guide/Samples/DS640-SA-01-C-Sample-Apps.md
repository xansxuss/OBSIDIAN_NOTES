---
title: DeepStream 6.4 官方文件 - C/C++ Sample Apps Source Details
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_C_Sample_Apps.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DS6.4 C/C++範例應用程式總表(deepstream-test1~5、reference app、3D光達等)，各自路徑與用途一覽。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - nvidia
---

# DeepStream 6.4 官方文件 - C/C++ Sample Apps Source Details

## 概述

DeepStream SDK 套件（Debian 安裝或 tar 包）皆隨附一套 C/C++ 範例應用程式原始碼，路徑位於 `sources/apps/sample_apps/` 底下。本頁為官方文件列出的範例應用程式總表（路徑與用途摘要）。

> 會寫出檔案的範例（如 `deepstream-image-meta-test`、`deepstream-testsr`、`deepstream-transfer-learning-app`）建議以 `sudo` 執行。

## 範例應用程式一覽

| 應用程式 | 路徑 | 說明 |
|---|---|---|
| **deepstream-test1** | `apps/sample_apps/deepstream-test1` | 單一 H.264 串流示範：filesrc→decode→nvstreammux→nvinfer(主偵測器)→nvdsosd→renderer，使用 resnet10.caffemodel 偵測 |
| **deepstream-test2** | `apps/sample_apps/deepstream-test2` | 在 test1 基礎上加入 nvtracker(追蹤器)與nvinfer(次要分類器)串接，形成偵測+追蹤+分類管線 |
| **deepstream-test3** | `apps/sample_apps/deepstream-test3` | 展示多路輸入串流支援，以及如何串接多個GIE(主+次要推論) |
| **deepstream-test4** | `apps/sample_apps/deepstream-test4` | 在 test1 基礎上示範搭配 Gst-nvmsgconv/Gst-nvmsgbroker 將 metadata 以 JSON 送往雲端 |
| **deepstream-test5** | `apps/sample_apps/deepstream-test5` | 建立在 deepstream-app 之上，展示多串流訊息傳送/接收、智慧錄影等進階功能，詳見[[DS640-SA-04-test5]] |
| **deepstream-app** | `apps/sample_apps/deepstream-app` | 官方**參考應用程式**完整原始碼，詳見[[DS640-SA-03-deepstream-app]] |
| **deepstream-image-decode-test** | `apps/sample_apps/deepstream-image-decode-test` | MJPEG/JPEG 解碼與推論範例 |
| **deepstream-user-metadata-test** | `apps/sample_apps/deepstream-user-metadata-test` | 示範如何擴充自訂 user metadata（含copy/free函式實作） |
| **deepstream-infer-tensor-meta-app** | `apps/sample_apps/deepstream-infer-tensor-meta-app` | 示範如何取用 [[DS640-PG-Gst-nvinfer]] 輸出的原始 Tensor metadata |
| **deepstream-perf-demo** | `apps/sample_apps/deepstream-perf-demo` | 效能展示範例 |
| **deepstream-image-meta-test** | `apps/sample_apps/deepstream-image-meta-test` | 示範將編碼後影像附加為 metadata 並存成 jpeg 檔 |
| **deepstream-transfer-learning-app** | `apps/sample_apps/deepstream-transfer-learning-app` | 遷移學習範例 |
| **deepstream-testsr** | `apps/sample_apps/deepstream-testsr` | 事件式智慧錄影（Smart Record）展示，使用 resnet18_trafficcamnet_pruned.onnx 偵測 |
| **deepstream-nmos** | `apps/sample_apps/deepstream-nmos` | NMOS（Networked Media Open Specifications）應用程式，詳見[[DS640-SA-06-nmos]] |
| **deepstream-audio** | `apps/sample_apps/deepstream-audio` | 音訊推論參考應用程式（Alpha），詳見[[DS640-SA-05-audio]] |
| **deepstream-dewarper-test** | `apps/sample_apps/deepstream-dewarper-test` | 搭配 [[DS640-PG-Gst-nvdewarper]] 的魚眼去畸變範例 |

## 相關筆記

- [[DS640-SA-02-Python-Sample-Apps]] — 對應的 Python 範例應用程式（獨立套件）
- [[DS640-SA-08-Custom-Gst-Plugin]] — gst-dsexample 自訂插件範例
