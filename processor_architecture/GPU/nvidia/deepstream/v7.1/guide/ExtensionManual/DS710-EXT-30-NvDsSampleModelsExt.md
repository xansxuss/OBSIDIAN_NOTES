---
title: DeepStream 7.1 Extensions Manual - NvDsSampleModelsExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsSampleModelsExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 內附範例模型設定元件：ResNet10 四類偵測器、車色 / 車廠 / 車型分類器、SONYC 音訊分類、360d 車輛偵測與推論參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - Model
  - nvinfer
---

# DeepStream 7.1 NvDsSampleModelsExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `909dc1ea-c654-44c1-97a3-0b8fec12141a` |
| 版本 | 1.7.0 |

所有元件基底皆為 `INvDsInferModelConfigComponent`（接到 NvDsInferVideo / Audio 的 `infer-model-config`）。

## 元件

| 元件 | 說明 |
|------|------|
| `NvDsResnet10_4ClassDetectorModel` | 主偵測：車輛、行人、自行車、路標 |
| `NvDsSecondaryCarColorClassifierModel` | 車色分類 |
| `NvDsSecondaryCarMakeClassifierModel` | 車廠分類 |
| `NvDsSecondaryVehicleTypeClassifierModel` | 車型分類 |
| `NvDsSonyCAudioClassifierModel` | SONYC 城市噪音音訊分類 |
| `NvDsCarDetector360dModel` | 360d 車輛偵測 |

## 偵測器參數（ResNet10 / 360d）

| 參數 | ResNet10 預設 | 360d 預設 | 說明 |
|------|--------------|-----------|------|
| `cluster-mode` | 2（NMS） | 1（DBSCAN） | 1 DBSCAN、2 NMS、3 Hybrid、4 None |
| `pre-cluster-threshold` | 0.4 | 0.5 | 分群前門檻 |
| `post-cluster-threshold` | 0.0 | 0.0 | 分群後門檻 |
| `nms-iou-threshold` | 0.5 | 0.5 | NMS IOU |
| `eps` / `min-boxes` / `dbscan-min-score` | 0.7 / 3 / 0.0 | 0.9 / 3 / 0.0 | DBSCAN |
| `topK` | 20 | 20 | 保留前 K |
| `detected-min-w/h` / `detected-max-w/h` | 0 / — | 0 / 1920 | 輸出物件尺寸 |
| `roi-top-offset` / `roi-bottom-offset` | 0 | 0 | ROI |
| `network-mode` | 1（INT8） | 1 | 0 FP32、1 INT8、2 FP16 |

## 分類器參數（三種相同）

| 參數 | 預設 | 說明 |
|------|------|------|
| `classifier-async-mode` | True | 非同步推論 |
| `classifier-threshold` | 0.51 | 最低機率 |
| `input-object-min-width/height` | 128 | 物件最小尺寸 |
| `network-mode` | 1 | INT8 |

## 共通參數

`model-engine-file`、`infer-dims`、`enable-dla`（False）、`use-dla-core`（0）、`scaling-compute-hw`（0 預設、1 GPU、2 VIC）、`scaling-filter`（0~5，VIC）、`tensor-meta-pool-size`（6）、`input-object-max-width/height`

SONYC 音訊：`classifier-threshold`（0.0）、`network-mode`（0 FP32）等。
