---
title: "DeepStream 8.0 NvDsActionRecognitionExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsActionRecognitionExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream TAO 2D／3D 動作辨識模型設定元件 NvDsActionRecognition2D/3D 及其參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - ActionRecognition
  - TAO
  - NVIDIA
---

使用 NVIDIA TAO Toolkit 動作辨識模型的元件。

## 元件

`NvDsActionRecognition2D` 與 `NvDsActionRecognition3D`（基底 `INvDsInferModelConfigComponent`）分別是 TAO 2D／3D 動作辨識模型的設定，可辨識 Push、Fall、Walk、Run、Ride Bike。模型檔須先從 NGC（actionrecognitionnet）下載，並解壓到 `/opt/nvidia/deepstream/deepstream/samples/models/tao_pretrained_models/actionRecognition`。

兩者參數相同（皆為選用）：

| 參數 | 說明 | 預設 |
|---|---|---|
| `model-engine-file` | 模型 engine 檔路徑，絕對路徑或相對於 extension 目錄 | — |
| `enable-dla` | 推論時啟用 DLA | False |
| `use-dla-core` | 使用的 DLA 核心 | 0 |
| `tensor-meta-pool-size` | 輸出 tensor meta 池大小 | 6 |
| `network-mode` | 推論資料格式：0 FP32、1 INT8、2 FP16 | 2 |
| `classifier-threshold` | 最低標籤機率；最高機率的標籤超過此值才輸出 | 0.0 |

相關：[[DS800-EXT-24-NvDsInference]]（推論元件）。
