---
title: DeepStream 6.4 Extensions Manual - NvDsTemplateExt
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/ExtensionsManual/NvDsTemplateExt.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Template元件：NvDsVideoTemplate/NvDsAudioTemplate載入自訂演算法函式庫(customlib-name/props)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-6.4
  - GraphComposer
  - GXF-Extension
  - nvdsvideotemplate
---

# DeepStream 6.4 NvDsTemplateExt

## 元件

| 元件 | 說明 |
|------|------|
| `NvDsVideoTemplate` | 自訂演算法掛入 transform / in-place 情境（nvdsvideotemplate） |
| `NvDsAudioTemplate` | 自訂演算法掛入 in-place 情境（nvdsaudiotemplate） |

## 參數

| 參數 | Video | Audio | 說明 |
|------|:-----:|:-----:|------|
| `customlib-name` | ✓ | ✓ | 自訂函式庫 |
| `customlib-props` | ✓ | ✓ | `key:value`，可重複 |
| `gpu-id` | ✓ | ✓ | 預設 0 |
| `video-template-config` / `audio-template-config` | ✓ | ✓ | 設定提供者元件 |
| `dummy-meta-insert` | ✓ | | 插入假 metadata |
| `fill-dummy-batch-meta` | ✓ | | 填入假 batch meta |
| `video-in` / `video-out` | ✓ | | NV12、RGBA |
| `audio-in` / `audio-out` | | ✓ | S16LE、F32LE |

- 設定提供者：[[DS640-EXT-29-NvDsSampleExt]] 的 `NvDsSampleVideoTemplateLib` / `NvDsSampleAudioTemplateLib`
- 參考圖 deepstream-template-plugin **僅 dGPU**

## 相關筆記

- [[DS640-PG-Gst-nvdsvideotemplate]] / [[DS640-PG-Gst-nvdsaudiotemplate]]
