---
title: DeepStream 6.4 Extensions Manual - NvDsSampleModelsExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsSampleModelsExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 內附範例模型設定元件：ResNet10四類偵測器、車色/車廠/車型分類器、360d車輛偵測與推論參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - Model
  - nvinfer
---

# DeepStream 6.4 NvDsSampleModelsExt

> `NvDsSonyCAudioClassifierModel`（SONYC 音訊分類）依附於 `NvDsInferAudio`，6.4 是否提供該音訊推論元件尚未確認（見 [[DS640-EXT-23-NvDsInferenceExt]] 的排除說明），故本篇僅收錄已確認適用的影像模型元件。

所有元件基底皆為 `INvDsInferModelConfigComponent`（接到 NvDsInferVideo 的 `infer-model-config`）。

## 元件

| 元件 | 說明 |
|------|------|
| `NvDsResnet10_4ClassDetectorModel` | 主偵測：車輛、行人、自行車、路標 |
| `NvDsSecondaryCarColorClassifierModel` | 車色分類 |
| `NvDsSecondaryCarMakeClassifierModel` | 車廠分類 |
| `NvDsSecondaryVehicleTypeClassifierModel` | 車型分類 |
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
