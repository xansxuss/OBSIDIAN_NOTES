---
title: DeepStream 6.4 插件指南 - Gst-nvdsaudiotemplate
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvdsaudiotemplate.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvdsaudiotemplate自訂音訊處理插件範本，S16LE/F32LE格式，customlib掛載自訂演算法。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvdsaudiotemplate
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvdsaudiotemplate

## 功能概述

`Gst-nvdsaudiotemplate` 是 [[DS640-PG-Gst-nvdsvideotemplate]] 的**音訊對應版本**，同樣提供自訂函式庫掛載介面，讓開發者以自訂演算法處理音訊 buffer，而無需實作全新插件。支援格式為 **S16LE** 與 **F32LE**。插件接受批次化的 NVMM（硬體）或 RAW（軟體）buffer，輸出批次化的硬體與軟體 buffer。

## 核心自訂函式庫介面

| 介面函式 | 說明 |
|---|---|
| `SetInitParams` | 初始化參數設定 |
| `HandleEvent` | 處理標準與自訂 GStreamer 事件 |
| `GetCompatibleCaps` | 回傳 SINK/SRC pad 應設定的固定化 caps |
| `ProcessBuffer` | 將 GstBuffer 傳給自訂函式庫做進一步處理 |
| `SetProperty` | 設定底層函式庫使用的屬性 |

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `customlib-name` | 自訂函式庫 `.so` 名稱 |
| `gpu-id` | 運算所用 GPU 裝置 |
| `customlib-props` | 自訂函式庫屬性，格式 `key:value` 字串 |

## 典型管線片段（單一串流）

```
audiotestsrc wave=0 num-buffers=1000 ! audioconvert ! \
nvdsaudiotemplate customlib-name="libcustom_impl.so" customlib-props="noise-factor:100" ! \
wavenc ! filesink location=audio.wav
```

> 多路串流場景需搭配新版 nvstreammux（`export USE_NEW_NVSTREAMMUX=yes`，見 [[DS640-PG-Gst-nvstreammux-New]]）。

## 相關筆記

- [[DS640-PG-Gst-nvdsvideotemplate]] — 影像對應版本的範本插件
