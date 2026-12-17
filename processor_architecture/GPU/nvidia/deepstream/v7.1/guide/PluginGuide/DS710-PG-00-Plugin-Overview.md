---
title: DeepStream 7.1 GStreamer 插件總覽
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_plugin_Intro.html
author: NVIDIA
published:
created: 2026-11-23
description: DeepStream 7.1 Plugin Guide 開頭章節：插件手冊範圍、平台需求與 36 個 GStreamer 插件分類總表。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-7.1
  - GStreamer
  - PluginGuide
---

# DeepStream 7.1 GStreamer 插件總覽

## 一、手冊範圍

- 說明 DeepStream GStreamer 插件的**輸入、輸出與控制參數**，以及 SDK 使用的 metadata
- 對象：開發 DeepStream 應用程式或自訂插件的工程師
- 介紹透過 TensorRT **IPlugin 介面**實作自訂推論層的方法
- 平台：Jetson 模組或 NVIDIA dGPU；dGPU 需 driver **535+** 與 **TensorRT 10.3.0.26+**（x86_64）

## 二、插件分類總表

### 推論與前後處理

| 插件 | 用途 |
|------|------|
| [[DS710-PG-Gst-nvdspreprocess]]（Alpha） | 自訂前處理、ROI |
| [[DS710-PG-Gst-nvinfer]] | TensorRT 推論 |
| [[DS710-PG-Gst-nvinferserver]] | Triton 推論 |
| [[DS710-PG-Gst-nvdspostprocess]]（Alpha） | 自訂後處理 |
| [[DS710-PG-Gst-nvtracker]] | 多目標追蹤（IOU / NvSORT / NvDeepSORT / NvDCF） |
| [[DS710-PG-Gst-nvdsanalytics]] | ROI / 越線 / 方向 / 過密分析 |

### 批次化與串流管理

| 插件 | 用途 |
|------|------|
| [[DS710-PG-Gst-nvstreammux]] | 舊版批次化 |
| [[DS710-PG-Gst-nvstreammux-New]] | 新版批次化（音視訊、不縮放） |
| [[DS710-PG-Gst-nvstreamdemux]] | 拆回各路 |
| [[DS710-PG-Gst-nvurisrcbin]] | URI 來源 bin（重連、循環、Smart Record） |
| [[DS710-PG-Gst-nvmultiurisrcbin]] | 多路動態來源 + REST API |
| [[DS710-PG-Gst-nvvideotestsrc]] | GPU 測試影像 |

### 影像處理與顯示

| 插件 | 用途 |
|------|------|
| [[DS710-PG-Gst-nvvideoconvert]] | 格式轉換 / 縮放 / 裁切 |
| [[DS710-PG-Gst-nvdewarper]] | 魚眼 / 360 度校正 |
| [[DS710-PG-Gst-nvmultistreamtiler]] | 多路拼接 |
| [[DS710-PG-Gst-nvdsosd]] | 疊加繪製 |
| [[DS710-PG-Gst-nvof]] | 硬體光流 |
| [[DS710-PG-Gst-nvofvisual]] | 光流視覺化 |
| [[DS710-PG-Gst-nvsegvisual]] | 分割視覺化 |

### 編解碼

| 插件 | 用途 |
|------|------|
| [[DS710-PG-Gst-nvvideo4linux2]] | H.264/H.265/AV1 硬體編解碼 |
| [[DS710-PG-Gst-nvjpegdec]] | JPEG 解碼（x86 / Jetson） |
| [[DS710-PG-Gst-nvimagedec]] | JPEG 解碼（含 SBSA） |
| [[DS710-PG-Gst-nvjpegenc]] | JPEG 編碼（x86 / Jetson） |
| [[DS710-PG-Gst-nvimageenc]] | JPEG 編碼（含 SBSA） |

### IoT 與網路傳輸

| 插件 | 用途 |
|------|------|
| [[DS710-PG-Gst-nvmsgconv]] | metadata → JSON payload |
| [[DS710-PG-Gst-nvmsgbroker]] | 送往 Kafka / MQTT / AMQP / Redis / Azure |
| [[DS710-PG-Gst-nvdsudpsrc]] | Rivermax UDP 接收（ST 2110） |
| [[DS710-PG-Gst-nvdsudpsink]] | Rivermax UDP 發送（ST 2110） |
| [[DS710-PG-Gst-nvdsucx]] | UCX / RDMA 跨主機 |
| [[DS710-PG-Gst-nvdsxfer]] | 單機多 GPU NVLink 傳輸 |

### 樣板與 metadata 工具

| 插件 | 用途 |
|------|------|
| [[DS710-PG-Gst-nvdsvideotemplate]] | 影像自訂函式庫樣板 |
| [[DS710-PG-Gst-nvdsaudiotemplate]] | 音訊自訂函式庫樣板 |
| [[DS710-PG-Gst-nvdsmetautils]] | metadata 序列化（SEI 等） |

### 3D / 感測器融合（DS3D）

| 插件 | 用途 |
|------|------|
| [[DS710-PG-Gst-nvds3dfilter]] | ds3d::datafilter |
| [[DS710-PG-Gst-nvds3dbridge]] | 2D → ds3d/datamap |
| [[DS710-PG-Gst-nvds3dmixer]] | 多路 datamap 合併 |

## 三、Metadata

詳見 [[DS710-PG-01-MetaData]]。

## 相關筆記

- [[DS710-GS-Ch1-Welcome]] — 管線架構總覽
