---
title: DeepStream 7.1 Gst-nvdsaudiotemplate 插件
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_gst-nvdsaudiotemplate.html
author: NVIDIA
published:
created: 2026-11-23
description: Gst-nvdsaudiotemplate 音訊樣板插件：以 custom library 處理單路或批次音訊（S16LE/F32LE），介面與範例管線。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - Gst-nvdsaudiotemplate
  - audio
  - custom-plugin
---

# DeepStream 7.1 Gst-nvdsaudiotemplate 插件

## 一、功能概述

- 音訊版樣板插件：透過 custom library hook 對單幀或批次音訊做自訂處理，不必另寫插件
- 介面設計與 [[DS710-PG-Gst-nvdsvideotemplate]] 相同

| 方向 | 內容 |
|------|------|
| 輸入 | NVMM 或 RAW GstBuffer，**S16LE / F32LE** |
| 輸出 | 轉換後 GstBuffer；支援批次 NVMM 與 RAW |

## 二、GObject 屬性

| 屬性 | 說明 | 預設 |
|------|------|------|
| `gpu-id` | GPU 編號（僅 dGPU） | — |
| `customlib-name` | 自訂函式庫名稱或路徑 | null |
| `customlib-props` | `key:value`，可設多次 | null |

## 三、Custom Library 介面（`customlib_impl`）

| 方法 | 作用 |
|------|------|
| `SetInitParams` | 依協商解析度建立輸出 buffer pool |
| `HandleEvent` | 處理標準與自訂事件（pad added / deleted） |
| `GetCompatibleCaps` | 回傳 sink / src pad 固定 caps |
| `ProcessBuffer` | 處理每個 GstBuffer |
| `SetProperty` | 傳入自訂屬性 |

BufferResult：`Buffer_Ok`（插件推送）、`Buffer_Async`（函式庫自行推送）；`Buffer_Error` / `Buffer_Drop` 尚未實作。

## 四、範例

參考函式庫 `libcustom_impl.so`，屬性例：`noise-factor`。

```bash
# 單路：在測試音訊上加雜訊並存 wav
gst-launch-1.0 audiotestsrc wave=0 num-buffers=1000 ! audioconvert \
  ! nvdsaudiotemplate customlib-name="libcustom_impl.so" customlib-props="noise-factor:100" \
  ! wavenc ! filesink location=audio.wav buffer-mode=2

# 多路（需新版 streammux）
export USE_NEW_NVSTREAMMUX=yes
gst-launch-1.0 audiotestsrc wave=0 ! audioconvert ! m.sink_0 nvstreammux name=m \
  ! nvdsaudiotemplate customlib-name="libcustom_impl.so" customlib-props="noise-factor:10" \
  ! nvstreamdemux name=d d.src_0 ! wavenc ! filesink location=audio.wav buffer-mode=2 \
  audiotestsrc wave=1 ! audioconvert ! m.sink_1
```

## 相關筆記

- [[DS710-PG-Gst-nvdsvideotemplate]] — 影像版
- [[DS710-PG-Gst-nvstreammux-New]] — 音訊批次需新版 mux
- [[DS800-PG-Gst-nvdsaudiotemplate]] — DS 8.0 版本（可對照）
