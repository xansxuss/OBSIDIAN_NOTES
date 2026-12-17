---
title: DeepStream 6.4 文件總覽與架構介紹
source: https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/text/DS_Overview.html
author: NVIDIA
published: 2023-12-14
created: 2026-12-11
description: DeepStream 6.4 官方文件目錄結構、GStreamer管線架構總覽，為v6.4筆記系列的導覽起點。
categorization: processor_architecture/GPU/nvidia/deepstream/v6.4/guide
tags:
  - DeepStream
  - deepstream-6.4
  - Overview
  - GStreamer
  - nvidia
---

# DeepStream 6.4 文件總覽與架構介紹

## 官方文件目錄結構（濃縮版）

DeepStream 6.4 官方文件分為以下大類（依 [docs.nvidia.com/metropolis/deepstream/6.4](https://docs.nvidia.com/metropolis/deepstream/6.4/dev-guide/) 的 TOC 整理）：

- **Getting Started**：歡迎頁、Readme First、Quickstart Guide、Docker Containers
- **Samples**：C/C++ 範例原始碼說明、Python 範例與 binding、deepstream-app / deepstream-test5 / deepstream-audio / deepstream-nmos 參考應用、GitHub 參考應用、範例設定檔與串流、OpenCV自訂插件整合範例
- **TAO Toolkit Integration**
- **Tutorials and How-to's**：自訂 YOLO 模型、NvMultiObjectTracker 參數調校指南、DeepStream 3D Custom Manual
- **Performance**
- **Custom Model**：自訂模型使用說明
- **Key Features**（約12篇）：Smart Video Record、IoT、On the Fly Model Update、NTP Timestamp、AV Sync、REST API Server（Alpha）、3D Action Recognition App、3D Depth Camera App、Lidar Inference App（Alpha）、NMOS、Gst-nvdspostprocess、Can Orientation App
- **Application Migration**：6.3 → 6.4 遷移指南
- **Plugin Guide**（約40篇）：GStreamer Plugin Overview、MetaData、nvdspreprocess、nvinfer/nvinferaudio/nvinferserver、nvtracker、nvstreammux（含New版）、nvstreamdemux、nvmultistreamtiler、nvdsosd、nvvideoconvert、nvdewarper、nvof/nvofvisual、nvsegvisual、nvvideo4linux2、nvjpegdec/enc、nvimagedec/enc、nvmsgconv/broker、nvdsanalytics、nvdsasr、nvds_text_to_speech、nvdsudpsrc/sink、nvds3dfilter、nvdsucx、nvdsxfer、nvvideotestsrc、nvmultiurisrcbin、nvurisrcbin 等
- **Troubleshooting and FAQ**
- **Graph Composer**：Overview、Platforms、Getting Started、GXF（Graph eXecution Format/Engine）、GXF Core APIs、Extensions Manual（約35個擴充模組）、Tools（Registry/Composer/Container Builder/GXF CLI）
- **FAQ Guide**
- **DeepStream API Guide**
- **Legal / Feedback**

本筆記庫對應結構規劃（比照 v7.1/v8.0 慣例）：
- `v6.4/guide/GettingStarted/` — 歡迎頁、遷移、安裝、快速啟動、Docker
- `v6.4/guide/KeyFeatures/` — Key Features 各篇
- `v6.4/guide/PluginGuide/` — GStreamer 插件各篇
- `v6.4/guide/GraphComposer/`、`v6.4/guide/ExtensionManual/` — Graph Composer 相關
- `v6.4/guide/Samples/` — 官方 Samples 文件說明頁（與 `v6.4/samples/` 的實際原始碼拆解筆記不同，前者是官方文件頁、後者是範例程式碼本身的解析）
- `v6.4/guide/` 根目錄 — RN、Overview、APIGuide、Performance、CustomModel、Migration-Guide 等單篇筆記
- `v6.4/samples/` — 實際 `deepstream-6.4/sources/apps/sample_apps/` 範例程式碼拆解（比照 [[hw-decode-pipeline]] 相關整理慣例）

## DeepStream 6.4 版本重點

DeepStream 6.4 於 2023 年 12 月發布，支援 NVIDIA Tesla、Ampere、Hopper、Ada Lovelace 等 GPU 架構，以及 Jetson AGX Orin、Orin NX、Orin Nano，Jetson 端基於 JetPack 6.0 DP（L4T r36.2）。詳細新功能見 [[DS640-RN]]。

## 支援平台

| 分類 | 支援清單 |
|------|----------|
| GPU | NVIDIA Tesla、Ampere、Hopper、Ada Lovelace |
| Jetson | AGX Orin、Orin NX、Orin Nano（JetPack 6.0 DP） |
| 作業系統 | Ubuntu 22.04（x86） |

## 核心功能與架構總覽（GStreamer 管線）

DeepStream 是建構於開源 GStreamer 框架上的圖形架構，提供超過 20 個硬體加速插件，插件間採零記憶體複製以支援高效能。典型管線分為以下階段（與 [[DS710-Overview]] 整理的架構一致，是 DeepStream 各版本共通的核心設計）：

```
輸入解碼 → 前處理(可選) → 批次化 → 推論 → 追蹤 → 視覺化 → 輸出
```

| 階段 | 插件 | 說明 |
|------|------|------|
| 1. 輸入與解碼 | `Gst-nvvideo4linux2` | 串流於 CPU 擷取，於 NVDEC 解碼 |
| 2. 前處理（可選） | `Gst-nvdewarper`、`Gst-nvvideoconvert` | 去魚眼校正與色彩轉換，運行於 GPU 或 VIC |
| 3. 批次化 | `Gst-nvstreammux`（或啟用新版） | 將多路幀資料批次化以供推論 |
| 4. 推論 | `Gst-nvinfer`（TensorRT）、`Gst-nvinferserver`（Triton） | 可運行於 GPU 或 DLA |
| 5. 追蹤 | `Gst-nvtracker` | 跨幀追蹤物件，6.4 強化了 ReID 精度與 TAO/ONNX 模型支援 |
| 6. 視覺化 | `Gst-nvdsosd` | 繪製 BBox、遮罩與標籤 |
| 7. 輸出 | `Gst-nvmsgconv`、`Gst-nvmsgbroker` | 結果可渲染、儲存、透過 RTSP 串流或傳送至雲端 |

## 相關筆記

- [[DS640-RN]] — DS 6.4 Release Notes 完整新功能清單
- [[DS710-Overview]] — DS 7.1 文件總覽（架構相同，可對照版本間差異，7.1 新增 Service Maker Python Alpha）
- [[hw-decode-pipeline]] — 使用者跨dGPU/iGPU硬體解碼pipeline規劃，DeepStream為其中一環
