---
title: DeepStream 8.0 GStreamer 插件總覽
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_plugin_Intro.html
author: NVIDIA
published:
created: 2026-12-11
description: DeepStream 8.0 Plugin Guide開頭章節：插件手冊範圍、平台需求與全部Gst-*插件分類總表(含新增nvunixfd/nvdsdynamicsrcbin)。
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/PluginGuide
tags:
  - DeepStream
  - deepstream-8.0
  - GStreamer
  - PluginGuide
---

# DeepStream 8.0 GStreamer 插件總覽

## 一、手冊範圍

- 說明 DeepStream GStreamer 插件的**輸入、輸出與控制參數**，以及 SDK 使用的 metadata
- 對象：開發 DeepStream 應用程式或自訂插件的工程師
- 8.0 新增：**Blackwell / Jetson Thor** 支援、Triton 25.03(x86)/25.08(Jetson)、Jetson 基於 **JP 7.0（r38.2 BSP）**
- ⚠️ **Gst-nveglglessink 插件已棄用**：Jetson 請改用 [[DS800-PG-Gst-nvvideotestsrc]]同系列的 `nv3dsink`

## 二、插件分類總表

### 推論與前後處理

| 插件 | 用途 |
|------|------|
| [[DS800-PG-Gst-nvdspreprocess]]（Alpha） | 自訂前處理、ROI |
| [[DS800-PG-Gst-nvinfer]] | TensorRT 推論 |
| [[DS800-PG-Gst-nvinferserver]] | Triton 推論 |
| [[DS800-PG-Gst-nvdspostprocess]]（Alpha） | 自訂後處理 |
| [[DS800-PG-Gst-nvtracker]] | 多目標追蹤（IOU / NvSORT / NvDeepSORT / NvDCF / MaskTracker-Preview） |
| [[DS800-PG-Gst-nvdsanalytics]] | ROI / 越線 / 方向 / 過密分析（新增 REST API 支援、已開源） |

### 批次化與串流管理

| 插件 | 用途 |
|------|------|
| [[DS800-PG-Gst-nvstreammux]] | 舊版批次化 |
| [[DS800-PG-Gst-nvstreammux-New]] | 新版批次化（音視訊、不縮放） |
| [[DS800-PG-Gst-nvstreamdemux]] | 拆回各路 |
| [[DS800-PG-Gst-nvurisrcbin]] | URI 來源 bin（重連、循環、Smart Record） |
| [[DS800-PG-Gst-nvmultiurisrcbin]] | 多路動態來源 + REST API |
| [[DS800-PG-Gst-nvdsdynamicsrcbin]]（Developer Preview，**8.0新增**） | 單一解碼器執行個體切換多路來源，不需重建管線 |
| [[DS800-PG-Gst-nvvideotestsrc]] | GPU 測試影像 |

### 影像處理與顯示

| 插件 | 用途 |
|------|------|
| [[DS800-PG-Gst-nvvideoconvert]] | 格式轉換 / 縮放 / 裁切 |
| [[DS800-PG-Gst-nvdewarper]] | 魚眼 / 360 度校正 |
| [[DS800-PG-Gst-nvmultistreamtiler]] | 多路拼接 |
| [[DS800-PG-Gst-nvdsosd]] | 疊加繪製 |
| [[DS800-PG-Gst-nvof]] | 硬體光流 |
| [[DS800-PG-Gst-nvofvisual]] | 光流視覺化 |
| [[DS800-PG-Gst-nvsegvisual]] | 分割視覺化 |

### 編解碼

| 插件 | 用途 |
|------|------|
| [[DS800-PG-Gst-nvvideo4linux2]] | H.264/H.265/AV1 硬體編解碼 |
| [[DS800-PG-Gst-nvjpegdec]] | JPEG 解碼（x86 / Jetson） |
| [[DS800-PG-Gst-nvimagedec]] | JPEG 解碼（含 SBSA，**8.0已開源**） |
| [[DS800-PG-Gst-nvjpegenc]] | JPEG 編碼（x86 / Jetson） |
| [[DS800-PG-Gst-nvimageenc]] | JPEG 編碼（含 SBSA，**8.0已開源**） |

### IoT 與網路傳輸

| 插件 | 用途 |
|------|------|
| [[DS800-PG-Gst-nvmsgconv]] | metadata → JSON payload |
| [[DS800-PG-Gst-nvmsgbroker]] | 送往 Kafka / MQTT / AMQP / Redis / Azure |
| [[DS800-PG-Gst-nvdsudpsrc]] | Rivermax UDP 接收（ST 2110，**8.0已開源**，新增音訊幀大小設定） |
| [[DS800-PG-Gst-nvdsudpsink]] | Rivermax UDP 發送（ST 2110，**8.0已開源**） |
| [[DS800-PG-Gst-nvdsucx]] | UCX / RDMA 跨主機 |
| [[DS800-PG-Gst-nvdsxfer]] | 單機多 GPU NVLink 傳輸 |
| [[DS800-PG-Gst-nvunixfd]]（**8.0新增**） | Unix domain socket IPC 跨行程共享硬體 buffer |

### 樣板與 metadata 工具

| 插件 | 用途 |
|------|------|
| [[DS800-PG-Gst-nvdsvideotemplate]] | 影像自訂函式庫樣板 |
| [[DS800-PG-Gst-nvdsaudiotemplate]] | 音訊自訂函式庫樣板 |
| [[DS800-PG-Gst-nvdsmetautils]] | metadata 序列化（SEI 等） |

### 3D / 感測器融合（DS3D）

| 插件 | 用途 |
|------|------|
| [[DS800-PG-Gst-nvds3dfilter]] | ds3d::datafilter |
| [[DS800-PG-Gst-nvds3dbridge]] | 2D → ds3d/datamap |
| [[DS800-PG-Gst-nvds3dmixer]] | 多路 datamap 合併 |

## 三、Metadata

詳見 [[DS800-PG-01-MetaData]]。

## 相關筆記

- [[DS800-GS-Ch1-Welcome]] — 管線架構總覽
- [[DS640-PG-00-Plugin-Overview]] — 6.4 對照版本
