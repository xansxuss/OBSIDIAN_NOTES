---
title: "DeepStream 8.0 Plugin Guide — Gst-nvdsaudiotemplate"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_gst-nvdsaudiotemplate.html
author:
published:
created: 2026-11-20
description: Gst-nvdsaudiotemplate 音訊處理模板插件，透過自訂函式庫介面掛載任意音訊演算法
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - NVIDIA
  - GStreamer
  - nvdsaudiotemplate
  - 音訊處理
  - 自訂函式庫
---

## 功能概述

Gst-nvdsaudiotemplate 是音訊處理版本的 OSS 模板插件，提供自訂函式庫掛載介面，讓開發者無需撰寫完整 GStreamer 插件即可插入任意音訊演算法（單路或批次音訊幀處理）。設計與影像版 [[DS800-PG-Gst-nvdsvideotemplate]] 平行，但針對音訊緩衝區。

---

## 輸入與輸出

| 方向 | 資料 |
|------|------|
| 輸入 | NVMM 或 RAW GstBuffer，格式：**S16LE** 或 **F32LE** |
| 輸出 | 經轉換的 GstBuffer（由自訂函式庫決定） |

---

## 自訂函式庫介面（`customlib_impl`）

| 介面函式 | 說明 |
|---------|------|
| `SetInitParams` | 依協商 caps 建立輸出緩衝池，並設定 SINK/SRC pad 的 caps |
| `HandleEvent` | 轉送 GstEvent 給自訂函式庫處理 |
| `ProcessBuffer` | 傳入 GstBuffer 供自訂函式庫處理（核心處理函式） |
| `SetProperty` | 將插件屬性傳遞給底層自訂函式庫 |

抽象基底類別（`DSCustomLibraryBase`）封裝了 buffer pool 建立與 caps 協商，開發者可繼承後專注於演算法邏輯。

---

## 主要 Gst Properties

| 屬性 | 型別 | 預設值 | 說明 |
|------|------|--------|------|
| `gpu-id` | Unsigned int, 0–4294967295 | 0 | GPU 裝置 ID（dGPU） |
| `customlib-name` | String | null | 自訂演算法函式庫路徑（`.so`） |
| `customlib-props` | String | null | 傳給自訂函式庫的 `key:value` 屬性，可設定多次 |

---

## 範例 Pipeline

### 單路串流

```bash
gst-launch-1.0 audiotestsrc wave=0 num-buffers=1000 ! audioconvert ! \
  nvdsaudiotemplate customlib-name="libcustom_impl.so" \
                   customlib-props="noise-factor:100" ! \
  wavenc ! filesink location=audio.wav buffer-mode=2
```

### 多路串流（需啟用新版 nvstreammux）

```bash
export USE_NEW_NVSTREAMMUX=yes
gst-launch-1.0 audiotestsrc wave=0 ! audioconvert ! \
  nvstreammux name=m ... ! \
  nvdsaudiotemplate customlib-name="libcustom_impl.so" \
                   customlib-props="noise-factor:10" ! \
  nvstreamdemux name=d d.src_0 ! \
  wavenc ! filesink location=audio.wav buffer-mode=2
```

---

## 與影像模板的對比

| 項目 | nvdsaudiotemplate | nvdsvideotemplate |
|------|-------------------|-------------------|
| 緩衝區類型 | 音訊（S16LE/F32LE） | 影像（NV12/RGBA） |
| 平台 | dGPU + Jetson | dGPU + Jetson |
| 介面函式 | SetInitParams / ProcessBuffer / SetProperty | HandleInitParams / ProcessBuffer / SetProperty |

---

## 相關筆記

- [[DS800-PG-Gst-nvdsvideotemplate]] — 影像版自訂模板插件
- [[DS800-PG-Gst-nvinfer]] — 推論插件
