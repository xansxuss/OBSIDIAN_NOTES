---
title: "DeepStream 8.0 NvDsTemplateExt"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/ExtensionsManual/NvDsTemplateExt.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-11
description: DeepStream 音訊／視訊 template 元件（NvDsAudioTemplate/NvDsVideoTemplate），可掛接自訂演算法函式庫
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/ExtensionsManual
tags:
  - DeepStream
  - ExtensionsManual
  - Template
  - NVIDIA
---

可掛接自訂演算法的 template 元件，用於資料處理。

## NvDsAudioTemplate

可掛接自訂演算法做 Transform／In-Place 處理。

| 參數 | 說明 | 預設 |
|---|---|---|
| `audio-in` / `audio-out` | audio（S16LE、F32LE） | — |
| `audio-template-config` | `INvDsAudioTemplatePluginConfigComponent` handle（如 [[DS800-EXT-30-NvDsSample]] 的 `NvDsSampleAudioTemplateLib`） | — |
| `customlib-name` | 自訂函式庫名稱 | — |
| `customlib-props` | 自訂函式庫屬性，`key:value` 字串，可設定多次（內部以 vector 維護） | — |
| `gpu-id` | GPU ID | 0 |

## NvDsVideoTemplate

可掛接自訂演算法做 Transform／In-Place 處理。

| 參數 | 說明 | 預設 |
|---|---|---|
| `video-in` / `video-out` | video（NV12、RGBA） | — |
| `video-template-config` | `INvDsVideoTemplatePluginConfigComponent` handle | — |
| `customlib-name` / `customlib-props` | 同上 | — |
| `config-file` | 載入屬性的設定檔（優先於個別屬性） | null |
| `dummy-meta-insert` | 啟用插入假 metadata | — |
| `fill-dummy-batch-meta` | 填入 nvstreammux 送來的假 batch meta | — |
| `gpu-id` | GPU ID | 0 |
| `name` / `parent` | 物件名稱／父物件 | `nvdsvideotemplate0`／— |
| `qos` | 處理 QoS 事件 | false |
