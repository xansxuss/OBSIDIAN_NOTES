---
title: DeepStream 6.4 插件指南 - Gst-nvurisrcbin
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvurisrcbin.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvurisrcbin封裝uridecodebin的來源bin，含檔案循環播放、RTSP重連、Smart Record功能。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvurisrcbin
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvurisrcbin

## 功能概述

`Gst-nvurisrcbin` 是一個 **GStreamer 來源 bin**（封裝多個元件的複合元件），本質上是對開源 `uridecodebin` 的包裝，額外加上三項 DeepStream 特有功能：

1. **檔案循環播放（file looping）**：來源為本機檔案（`uri` 以 `file:/` 開頭）時可設定自動重頭播放
2. **RTSP 自動重連**：RTSP 串流斷線時自動嘗試重新連線
3. **Smart Record（智慧錄影）**：來源為 RTSP 時，可依雲端訊息或本地事件觸發的方式，錄製一段時間的原始串流

讓使用者能用單一 bin 元件快速組出 AI 多媒體分析的簡易管線，而不必手動組裝 `uridecodebin`/`rtspsrc` 等底層元件。

## 主要 Gst 屬性

| 屬性 | 說明 |
|---|---|
| `uri` | 檔案或 RTSP 來源的 URI |
| `type` | 來源類型：`0`（auto，依 URI scheme 自動判斷）、`1`（uri，任意 GStreamer 支援的 URI）、`2`（rtsp，啟用 Smart Record 等 RTSP 專屬功能） |
| `smart-record` | 智慧錄影模式：`0`=停用（smart-rec-disable）、`1`=僅雲端訊息觸發（smart-rec-cloud）、`2`=雲端與本地事件皆可觸發（smart-rec-multi）（僅 `type=2` RTSP 來源適用） |
| `file-loop` | 啟用檔案來源的循環播放 |
| `rtsp-reconnect-interval` | RTSP 重連嘗試間隔 |
| `drop-frame-interval` | 跳幀設定 |
| `gpu-id` | 解碼等運算所用 GPU |

## 典型管線片段

```
gst-launch-1.0 nvurisrcbin uri=file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4 ! \
m.sink_0 nvstreammux name=m width=1280 height=720 batch-size=1 ! nvmultistreamtiler ! nveglglessink
```

> 可用 `gst-inspect-1.0 nvurisrcbin` 查詢完整屬性清單。

## 相關筆記

- [[DS640-PG-Gst-nvmultiurisrcbin]] — 整合多個 `nvurisrcbin` 實例 + `nvstreammux` 的更高層封裝
