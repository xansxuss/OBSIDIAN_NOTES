---
title: DeepStream 7.1 Extensions Manual - NvDsTemplateExt
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/ExtensionsManual/NvDsTemplateExt.html
author: NVIDIA
published:
created: 2026-11-28
description: Template 元件：NvDsVideoTemplate / NvDsAudioTemplate 載入自訂演算法函式庫（customlib-name / props）。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/ExtensionManual
tags:
  - DeepStream
  - deepstream-7.1
  - GraphComposer
  - GXF-Extension
  - nvdsvideotemplate
---

# DeepStream 7.1 NvDsTemplateExt

## 中繼資料

| 欄位 | 值 |
|------|----|
| UUID | `845a7fd3-51e8-4076-b3d9-e2974880925e` |
| 版本 | 1.6.0 |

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

- 設定提供者：[[DS710-EXT-29-NvDsSampleExt]] 的 `NvDsSampleVideoTemplateLib` / `NvDsSampleAudioTemplateLib`
- 參考圖 deepstream-template-plugin **僅 dGPU**

## 相關筆記

- [[DS710-PG-Gst-nvdsvideotemplate]] / [[DS710-PG-Gst-nvdsaudiotemplate]]
