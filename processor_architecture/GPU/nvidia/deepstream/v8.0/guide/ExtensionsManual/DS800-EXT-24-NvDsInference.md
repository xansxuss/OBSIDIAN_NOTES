---
title: "DeepStream 8.0 NvDsInferenceExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsInferenceExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 串流推論元件：NvDsInferVideo（nvinfer bin）、NvDsAsr、NvDsInferAudio 與 NvDsPreProcess
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Inference
  - NVIDIA
---

DeepStream SDK 串流推論元件。

## 元件總覽

| 元件 | 說明 |
|---|---|
| `NvDsModelUpdatedSignal` | 回報即時（on-the-fly）模型更新狀態的連接元件（`INvDsSignal`），須連到發出訊號的 `NvDsInferVideo` 與接收端元件 |
| `NvDsInferVideoPropertyController` | 控制 `NvDsInferVideo` 屬性的輔助連接元件（`INvDsPropertyController`） |
| `NvDsInferVideo` | TensorRT bin，內部管線 `queue→nvvidconv→nvinfer` |
| `NvDsAsr` | 對輸入音訊做自動語音辨識（nvdsasr 外掛） |
| `NvDsInferAudio` | 音訊推論（nvinferaudio 外掛） |
| `NvDsPreProcess` | 以自訂演算法對不同串流做前處理（nvdspreprocess 外掛） |

## NvDsInferVideo

| 參數 | 說明 | 預設 |
|---|---|---|
| `config-file-path` | 此 `nvinfer` 實例的設定檔 | — |
| `infer-model-config` | `INvDsInferModelConfigComponent` handle（如 [[DS800-EXT-18-NvDsActionRecognition]] 的模型設定） | — |
| `model-engine-file` | 預先產生的序列化 engine 絕對路徑 | — |
| `batch-size` | 推論最大批次 | 1 |
| `gpu-id` | GPU ID | 0 |
| `process-mode` | 1 primary、2 secondary | 1 |
| `unique-id` | 元素唯一 ID | 15 |
| `interval` | 連續略過推論的批次數 | 0 |
| `infer-on-gie-id` | 只對此 GIE ID 產生的 metadata 推論（-1 為全部） | -1 |
| `infer-on-class-ids` | 只處理指定 class ID 的物件，如 `0:2:3` | — |
| `filter-out-class-ids` | 忽略指定 class ID 的物件，如 `0;2;3` | — |
| `input-tensor-meta` | 使用附在 metadata 的預先處理 tensor，不在外掛內前處理 | — |
| `output-tensor-meta` | 把推論輸出 tensor 附加為 buffer metadata | False |
| `output-instance-mask` | 網路輸出含 instance mask 並附加到 metadata | False |
| `raw-output-file-write` | 把原始推論輸出寫入檔案 | False |
| `model-updated-signal` / `property-controller` | 對應的訊號／屬性控制元件 | — |
| `video-in` / `video-out` | 支援 video（NV12、RGBA） | — |

## NvDsAsr

| 參數 | 說明 | 預設 |
|---|---|---|
| `config-file` | 自訂函式庫中 `algo ctx` 的設定檔 | — |
| `create-speech-ctx-func` | 在自訂函式庫中建立 `algo ctx` 的符號名稱 | `creat_asr_ctx` |
| `customlib-name` | 使用的自訂函式庫 | `libnvds_speech_riva.so` |
| `audio-in` / `audio-out` | 支援多種音訊格式 | — |

## NvDsInferAudio

| 參數 | 說明 | 預設 |
|---|---|---|
| `audio-framesize` / `audio-hopsize` | 轉換使用的 frame／hop 大小 | — |
| `audio-transform` | 轉換名稱與參數 | — |
| `classifier-type` | 此 `nvinfer` 實例的分類器類型 | — |
| `config-file-path`、`infer-model-config`、`model-engine-file` | 同上 | — |
| `batch-size`、`gpu-id`、`unique-id` | 同上 | 1、0、15 |
| `output-tensor-meta`、`raw-output-file-write` | 同上 | False |
| `audio-in` / `audio-out` | 格式 S16LE | — |

## NvDsPreProcess

| 參數 | 說明 | 預設 |
|---|---|---|
| `config-file` | 前處理設定檔 | — |
| `enable` | 啟用外掛，否則 passthrough | True |
| `gpu-id` / `unique-id` | GPU ID／元素 ID | 0／15 |
| `video-in` / `video-out` | video（NV12、RGBA、I420） | — |

相關：[[DS800-EXT-25-NvDsInferenceUtils]]。
