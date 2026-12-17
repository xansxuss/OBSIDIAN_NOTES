---
title: DeepStream 6.4 Extensions Manual - NvDsInferenceExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsInferenceExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: 推論擴充：NvDsInferVideo(nvinfer)、NvDsPreProcess，以及OTA模型更新signal與屬性控制器。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - nvinfer
  - nvdspreprocess
---

# DeepStream 6.4 NvDsInferenceExt

> 6.4 官方 TOC 的 KeyFeatures 與 PluginGuide 查證結果：`nvinferaudio`、`NvDsAsr`（nvdsasr）等語音 / 音訊推論元件為 7.0+ 才新增，6.4 尚未確認提供對應元件，故本篇僅收錄已確認適用 6.4 的 `NvDsInferVideo`、`NvDsPreProcess`。

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsModelUpdatedSignal` | INvDsSignal | OTA 模型更新狀態（連接 NvDsInferVideo 與 handler） |
| `NvDsInferVideoPropertyController` | INvDsPropertyController | 執行期控制 NvDsInferVideo 屬性 |
| `NvDsInferVideo` | INvDsElement | queue → nvvidconv → nvinfer |
| `NvDsPreProcess` | INvDsElement | 各串流自訂前處理（nvdspreprocess） |

## NvDsInferVideo

| 參數 | 預設 | 說明 |
|------|------|------|
| `batch-size` | 1 | 最大 batch |
| `config-file-path` | — | nvinfer 設定檔 |
| `infer-model-config` | — | INvDsInferModelConfigComponent（取代 config-file-path） |
| `model-engine-file` | — | engine 路徑 |
| `process-mode` | 1 | 1 primary、2 secondary |
| `unique-id` | 15 | GIE ID |
| `interval` | 0 | 跳過的 batch 數 |
| `gpu-id` | 0 | GPU |
| `infer-on-gie-id` | -1 | 只對此 GIE 的 metadata 推論 |
| `infer-on-class-ids` | — | 冒號分隔 |
| `filter-out-class-ids` | — | 分號分隔 |
| `input-tensor-meta` | — | 使用 nvdspreprocess 附加的 tensor |
| `output-tensor-meta` / `output-instance-mask` / `raw-output-file-write` | False | 輸出選項 |
| `model-updated-signal` / `property-controller` | — | 連接元件 |
| `video-in` / `video-out` | — | NV12、RGBA |

## NvDsPreProcess

`config-file`、`enable`（True）、`gpu-id`（0）、`unique-id`（15）、`video-in` / `video-out`（NV12、RGBA、I420）

## 相關筆記

- [[DS640-PG-Gst-nvinfer]] / [[DS640-PG-Gst-nvdspreprocess]]
- [[DS640-EXT-30-NvDsSampleModelsExt]] — 模型設定提供者
- [[DS640-KF-03-On-the-Fly-Model-Update]]
