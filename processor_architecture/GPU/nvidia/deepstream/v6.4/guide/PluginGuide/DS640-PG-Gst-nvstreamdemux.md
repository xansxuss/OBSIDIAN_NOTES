---
title: DeepStream 6.4 插件指南 - Gst-nvstreamdemux
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_plugin_gst-nvstreamdemux.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: Gst-nvstreamdemux插件將批次拆解回各來源獨立buffer，零拷貝、不還原muxer的縮放。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-6.4
  - PluginGuide
  - nvstreamdemux
  - nvidia
---

# DeepStream 6.4 插件指南 - Gst-nvstreamdemux

## 功能概述

`Gst-nvstreamdemux` 是 [[DS640-PG-Gst-nvstreammux]] 的**逆操作**：把批次化的畫面重新拆解成各自獨立的 Gst Buffer，依照各畫面原本所屬的來源分別推送到對應的輸出 pad。拆解依據的資訊來自 `Gst-nvstreammux` 附加的 `NvDsBatchMeta`；每個畫面原始的 buffer 時間戳（PTS）也會還原寫回拆解後的 Gst Buffer。

## 零拷貝設計

該插件**不會複製影像資料**——拆解出的每個 Gst Buffer 只是指向批次中對應畫面的指標。因此輸入的批次 Gst Buffer 不會立即歸還上游：只有當所有由它拆解出的獨立 Gst Buffer 都被下游元件歸還給 demuxer 後，原始的批次 Gst Buffer 才會被歸還上游。

> 注意：即使上游 `Gst-nvstreammux` 已經把畫面縮放成統一解析度，`Gst-nvstreammux` **不會**把畫面縮放還原回各來源原始解析度——拆解出的畫面仍維持批次時的（已縮放）解析度。

## 典型使用情境

常用於需要**依來源分別輸出**的管線末端，例如每一路影像各自存成獨立檔案、各自推送到不同的 RTSP sink，或各自送往不同的下游處理分支。

## 相關筆記

- [[DS640-PG-Gst-nvstreammux]] / [[DS640-PG-Gst-nvstreammux-New]] — 本插件操作所依據的批次來源
- [[DS640-PG-01-MetaData]] — `NvDsBatchMeta` 拆解依據的 metadata 結構
- [[multi-stream-inference]] — 使用者多路推論架構，若改用 DeepStream，nvstreamdemux 是多路輸出分流的現成選項
