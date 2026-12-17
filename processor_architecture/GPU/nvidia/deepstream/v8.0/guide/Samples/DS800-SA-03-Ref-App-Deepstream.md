---
title: "DeepStream 8.0 參考應用程式 — deepstream-app"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_ref_app_deepstream.html
author: NVIDIA
published: 2025-01-01
created: 2026-12-15
description: DeepStream 8.0 官方參考應用deepstream-app的架構、設定檔群組與效能調校重點
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/Samples
tags:
  - DeepStream
  - NVIDIA
  - 參考應用
  - deepstream-app
  - GStreamer
---

## 概述

`deepstream-app` 是以 GStreamer 為基礎的官方參考應用程式，由一整組 DeepStream 插件組成完整的推論 pipeline。支援攝影機、RTSP 串流與已編碼檔案輸入，並可同時處理多路來源。

**涵蓋的核心插件**：
- [[Gst-nvstreammux]] — 多路串流批次合成
- [[Gst-nvdspreprocess]] — ROI 前處理
- [[Gst-nvinfer]] — 主要/次要模型 TensorRT 推論
- [[Gst-nvtracker]] — 物件追蹤
- [[Gst-nvmultistreamtiler]] — 多路平鋪顯示
- [[Gst-nvdsosd]] — 畫面疊加繪製
- [[Gst-nvmsgconv]] / [[Gst-nvmsgbroker]] — metadata 轉換與雲端訊息轉發

## 設定檔架構

應用程式行為由單一 key-file 格式設定檔控制，可用來啟用/停用元件、調整元件屬性、或設定與 pipeline 無關的應用層級選項。

**主要設定群組**：

| 群組 | 用途 |
|------|------|
| Application | 全域應用程式設定（非特定元件） |
| Tiled-display | 多路平鋪顯示配置 |
| Source（source0, source1, ...） | 各路輸入來源（V4L2攝影機、URI檔案、multi-URI、RTSP、CSI攝影機(僅Jetson)） |
| Source-list / Source-attr-all | 大量來源的共用屬性設定 |
| Streammux | 批次合成相關設定 |
| Preprocess | ROI 前處理設定 |
| Primary-gie / Secondary-gieN | 主要/次要推論設定 |
| Tracker | 追蹤器設定 |
| Message-converter / Message-consumer | 雲端訊息轉換與消費 |
| OSD | 畫面疊加顯示設定 |
| Sink（sink0, sink1, ...） | 輸出設定（可多個並存） |
| Tests | 測試相關設定 |
| NvDs-analytics | 分析插件設定 |

每個設定鍵都標明型別、允許值範圍、範例，以及是否適用於 dGPU 或 Jetson 平台。

## 輸入來源類型

V4L2 攝影機、URI 檔案、multi-URI、RTSP、CSI 攝影機（僅 Jetson）。支援 Smart Record 與 RTSP 自動重連設定。

## 輸出 Sink 類型

fakesink、視窗顯示、檔案輸出、RTSP 串流、DRM sink（Jetson）、訊息 broker。

## 效能調校重點

- `batch-size` 應配合實際來源數設定
- `streammux` 解析度建議設為輸入串流的實際解析度
- 即時串流使用 `live-source=1`
- 僅需 metadata 時可停用 OSD、tiler 與顯示 sink
- Jetson 平台建議鎖定最高時脈（jetson_clocks）
- 提升推論吞吐量：設定 `interval` 跳過部分影格、改用 FP16/INT8 精度、串接次要模型進行 cascade 推論
- 降低誤判（spurious detection）：調整各類別信心門檻、ROI 偏移、物件尺寸上下限

## 執行方式

```bash
cd /opt/nvidia/deepstream/deepstream-8.0/samples/configs/deepstream-app
deepstream-app -c source30_1080p_dec_infer-resnet_tiled_display.txt
```

## 相關筆記

- [[DS800-GS-Ch4-Quickstart]] — Quickstart Guide 中的 deepstream-app 執行步驟
- [[DS800-SA-07-Sample-Configs-Streams]] — 內建設定檔與測試媒體清單
- [[DS800-SA-04-Ref-App-Test5]] — 進階功能版參考應用 deepstream-test5
