---
title: DeepStream 6.4 官方文件 - DeepStream Reference Application (deepstream-app)
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_ref_app_deepstream.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: deepstream-app參考應用程式架構與設定檔群組(Application/Streammux/GIE/Tracker/OSD/Sink/Preprocess/Tests等)。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/Samples
tags:
  - DeepStream
  - deepstream-6.4
  - Samples
  - deepstream-app
  - nvidia
---

# DeepStream 6.4 官方文件 - DeepStream Reference Application (deepstream-app)

## 應用程式架構

`deepstream-app` 是以 **GStreamer** 為基礎的官方**參考應用程式**，由一組 GStreamer 插件（封裝多項底層 API）串接成一個完整的分析管線圖。它是入門 DeepStream 最常用的起點，涵蓋解碼、批次處理、推論、追蹤、OSD 繪製、顯示/編碼輸出等完整流程。

## 設定檔格式

設定檔採用 **key file 格式**（基於 freedesktop 規範：`https://specifications.freedesktop.org/desktop-entry-spec/latest`），執行方式：

```bash
deepstream-app -c <設定檔路徑>
```

設定檔範例位於 `/opt/nvidia/deepstream/deepstream-6.4/samples/configs/deepstream-app/` 目錄下（可用 `deepstream-app --help` 查看完整用法）。

## 設定檔群組（Configuration Groups）

| 群組 | 說明 |
|---|---|
| **Application Group** | 與特定元件無關的整體應用程式設定（如 `enable-perf-measurement`） |
| **Tiled-display Group** | 多路平鋪顯示設定（對應 [[DS640-PG-Gst-nvmultistreamtiler]]） |
| **Source Group** | 來源串流屬性，支援多個同時來源，群組須命名為 `[source0]`、`[source1]` … |
| **Streammux Group** | [[DS640-PG-Gst-nvstreammux]] 元件的屬性設定 |
| **Preprocess Group** | [[DS640-PG-Gst-nvdspreprocess]] (Alpha) 相關設定，如 `nvbuf-memory-type=3` |
| **Primary GIE / Secondary GIE Group** | 主要/次要推論引擎（[[DS640-PG-Gst-nvinfer]]）設定，次要GIE群組須命名為 `[secondary-gie0]`、`[secondary-gie1]` … |
| **Tracker Group** | [[DS640-PG-Gst-nvtracker]] 設定 |
| **OSD Group** | [[DS640-PG-Gst-nvdsosd]] 繪製設定 |
| **Sink Group** | 輸出端設定，可有多個 sink，群組命名為 `[sink0]`、`[sink1]` … |
| **Message Consumer Group** | 訊息消費端元件設定，可有多個，命名為 `[message-consumer0]`、`[message-consumer1]` … |
| **NvDs-analytics Group** | [[DS640-PG-Gst-nvdsanalytics]] 設定檔路徑與啟用開關 |
| **Tests Group** | 診斷與除錯用設定（實驗性） |

> 每個來源需個別命名群組，例如：
> ```
> [source0]
> key1=value1
> [source1]
> key1=value1
> ```

## 相關筆記

- [[DS640-SA-04-test5]] — 建立在 deepstream-app 之上的進階範例，加入雲端訊息傳送/接收
- [[DS640-SA-07-Sample-Configs-Streams]] — 官方隨附的設定檔範例清單
