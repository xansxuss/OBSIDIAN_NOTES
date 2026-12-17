---
title: DeepStream 7.1 Extensions Manual - NvDsInferenceExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsInferenceExt.html
author: NVIDIA
published:
created: 2026-11-28
description: 推論擴充：NvDsInferVideo（nvinfer）、NvDsInferAudio、NvDsAsr、NvDsPreProcess，以及 OTA 模型更新 signal 與屬性控制器。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvinfer
  - nvdspreprocess
---

# DeepStream 7.1 NvDsInferenceExt

> ⚠️ 7.1 本頁拒絕自動擷取，依通用版同章節整理。

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `0b02963e-c24e-4c13-ace0-c4cdf36c7c71` |
| 版本 | 1.4.0（通用版頁面） |

## 元件

| 元件 | 基底 | 說明 |
|------|------|------|
| `NvDsModelUpdatedSignal` | INvDsSignal | OTA 模型更新狀態（連接 NvDsInferVideo 與 handler） |
| `NvDsInferVideoPropertyController` | INvDsPropertyController | 執行期控制 NvDsInferVideo 屬性 |
| `NvDsInferVideo` | INvDsElement | queue → nvvidconv → nvinfer |
| `NvDsAsr` | INvDsElement | 語音辨識（nvdsasr） |
| `NvDsInferAudio` | INvDsElement | 音訊推論（nvinferaudio） |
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

## NvDsAsr

| 參數 | 預設 | 說明 |
|------|------|------|
| `config-file`（必填） | — | 自訂函式庫 context 設定 |
| `customlib-name` | `libnvds_speech_riva.so` | 自訂函式庫 |
| `create-speech-ctx-func` | `creat_asr_ctx` | 建立 context 的符號 |
| `audio-in` / `audio-out` | — | 音訊 |

## NvDsInferAudio

`audio-framesize`、`audio-hopsize`、`audio-transform`、`batch-size`（1）、`classifier-type`、`config-file-path`、`gpu-id`、`infer-model-config`、`model-engine-file`、`output-tensor-meta`、`raw-output-file-write`、`unique-id`（15）、`audio-in` / `audio-out`（S16LE）

## NvDsPreProcess

`config-file`、`enable`（True）、`gpu-id`（0）、`unique-id`（15）、`video-in` / `video-out`（NV12、RGBA、I420）

## 相關筆記

- [[DS710-PG-Gst-nvinfer]] / [[DS710-PG-Gst-nvdspreprocess]]
- [[DS710-EXT-30-NvDsSampleModelsExt]] — 模型設定提供者
