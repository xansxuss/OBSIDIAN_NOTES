---
title: "DeepStream 8.0 NvDsSampleModelsExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsSampleModelsExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream SDK 隨附範例模型設定元件：4類偵測、車色/車廠/車型分類與SONYC音訊分類模型參數
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - SampleModels
  - NVIDIA
---

使用 DeepStream SDK 隨附範例模型的元件。每個元件都是 `INvDsInferModelConfigComponent`，內含該模型的 caffemodel／ONNX、prototxt、標籤檔、INT8 校正檔與 `nvinfer` 設定檔，可交給 [[DS800-EXT-24-NvDsInference]] 的 `NvDsInferVideo` 或 `NvDsInferAudio` 使用。

## 元件總覽

| 元件 | 說明 |
|---|---|
| `NvDsResnet10_4ClassDetectorModel` | 4 類主要偵測模型：車輛、行人、自行車、路標 |
| `NvDsSecondaryCarColorClassifierModel` | 次要車色分類模型 |
| `NvDsSecondaryCarMakeClassifierModel` | 次要車廠分類模型 |
| `NvDsSecondaryVehicleTypeClassifierModel` | 次要車型分類模型 |
| `NvDsSonyCAudioClassifierModel` | 以 SONYC 都市噪音資料庫訓練的音訊分類模型（ONNX） |
| `NvDsCarDetector360dModel` | 360 度情境的車輛偵測模型 |

## 偵測模型參數（Resnet10 4 類／Car Detector 360d）

兩者參數相同，預設值不同：

| 參數 | 說明 | Resnet10 | 360d |
|---|---|---|---|
| `cluster-mode` | 1 DBSCAN、2 NMS、3 DBSCAN+NMS 混合、4 不分群 | 2 | 1 |
| `pre-cluster-threshold` | 分群前的偵測門檻（所有類別） | 0.4 | 0.5 |
| `post-cluster-threshold` | 分群後的偵測門檻 | 0.0 | 0.0 |
| `nms-iou-threshold` | 兩個提案間最大 IOU，超過則拒絕信心較低者 | 0.5 | 0.5 |
| `eps` | DBSCAN 的 epsilon | 0.7 | 0.9 |
| `min-boxes` | DBSCAN 形成密集區所需最少點數 | 3 | 3 |
| `dbscan-min-score` | 有效分群所需的鄰居信心總和下限 | 0.0 | 0.0 |
| `topK` | 只保留偵測分數最高的 K 個物件 | 20 | 20 |
| `detected-min-w/h`、`detected-max-w/h` | 輸出物件的最小／最大寬高（像素） | 0／未設 | 0／1920 |
| `input-object-min/max-width/height` | 次要模式下，只處理此尺寸範圍的物件 | 0 | 0 |
| `roi-top-offset`、`roi-bottom-offset` | RoI 與 frame 上／下緣的偏移，只輸出 RoI 內的物件 | 0 | 0 |
| `infer-dims` | 影像輸入層的 binding 維度，格式 `<dim1>;<dim2>;<dim3>` | — | — |
| `network-mode` | 0 FP32、1 INT8、2 FP16 | 1 | 1 |
| `model-engine-file` | engine 檔路徑（絕對或相對於 extension 目錄） | — | — |
| `enable-dla`、`use-dla-core` | 是否使用 DLA／DLA 核心 | False、0 | False、0 |
| `scaling-compute-hw` | 縮放 frame／裁切到網路解析度所用硬體：0 平台預設（dGPU 為 GPU、Jetson 為 VIC）、1 GPU、2 VIC（僅 Jetson） | 0 | 0 |
| `scaling-filter` | 0 Nearest、1 Bilinear、2 Cubic（GPU）/5-Tap（VIC）、3 Super/10-Tap、4 Lanzos/Smart、5 Nicest（僅 VIC） | 0 | 0 |
| `tensor-meta-pool-size` | 輸出 tensor meta 池大小 | 6 | 6 |

## 次要分類模型參數（車色／車廠／車型）

三者參數與預設值相同：

| 參數 | 說明 | 預設 |
|---|---|---|
| `classifier-async-mode` | 對偵測到的物件做推論，並非同步附加 metadata | True |
| `classifier-threshold` | 最低標籤機率；最高機率的標籤超過此值才輸出 | 0.51 |
| `input-object-min-width`／`-height` | 只對寬、高至少此值的物件推論 | 128 |
| `input-object-max-width`／`-height` | 最大尺寸限制 | 未設 |
| `network-mode` | 0 FP32、1 INT8、2 FP16 | 1 |
| 其餘 | `enable-dla`（False）、`use-dla-core`（0）、`infer-dims`、`model-engine-file`、`scaling-compute-hw`（0）、`scaling-filter`（0）、`tensor-meta-pool-size`（6） | — |

## SONYC 音訊分類模型參數

| 參數 | 說明 | 預設 |
|---|---|---|
| `classifier-threshold` | 最低標籤機率 | 0.0 |
| `network-mode` | 0 FP32、1 INT8、2 FP16 | 0 |
| `enable-dla` / `use-dla-core` | DLA 設定 | False／0 |
| `tensor-meta-pool-size` | 輸出 tensor meta 池大小 | 6 |
| `infer-dims`、`model-engine-file` | 同上 | — |

使用範例請見 [[DS800-EXT-30-NvDsSample]] 的車輛分類 probe。
