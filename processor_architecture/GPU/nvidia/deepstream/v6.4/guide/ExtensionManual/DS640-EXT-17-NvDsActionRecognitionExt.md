---
title: DeepStream 6.4 Extensions Manual - NvDsActionRecognitionExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsActionRecognitionExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: TAO動作辨識模型設定元件：NvDsActionRecognition2D/3D(push、fall、walk、run、ride bike)與推論參數。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - ActionRecognition
  - TAO
---

# DeepStream 6.4 NvDsActionRecognitionExt

## 元件（基底 `INvDsInferModelConfigComponent`）

| 元件 | 說明 |
|------|------|
| `NvDsActionRecognition2D` | TAO 2D ActionRecognitionNet 設定 |
| `NvDsActionRecognition3D` | TAO 3D ActionRecognitionNet 設定 |

模型需下載解壓到 `/opt/nvidia/deepstream/deepstream-6.4/samples/models/tao_pretrained_models/actionRecognition`

## 參數（兩者相同、皆選填）

| 參數 | 型別 | 預設 | 說明 |
|------|------|------|------|
| `model-engine-file` | FILE | — | engine 路徑（絕對或相對 extension 目錄） |
| `enable-dla` | BOOL | False | 啟用 DLA |
| `use-dla-core` | UINT64 | 0 | DLA core |
| `tensor-meta-pool-size` | UINT64 | 6 | 輸出 tensor meta pool |
| `network-mode` | UINT64 | 2 | 0 FP32、1 INT8、2 FP16 |
| `classifier-threshold` | FLOAT64 | 0.0 | 輸出標籤最低機率 |

接到 `NvDsInferVideo` 的 `infer-model-config`；前處理用 `NvDsPreProcess`（時間批次）。

## 相關筆記

- [[DS640-KF-07-3D-Action-Recognition]]
- [[DS640-EXT-23-NvDsInferenceExt]]
