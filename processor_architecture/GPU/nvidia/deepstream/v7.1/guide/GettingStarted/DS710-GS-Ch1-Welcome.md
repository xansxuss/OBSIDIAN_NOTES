---
title: DeepStream 7.1 Ch1 歡迎與文件總覽
source: https://docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Overview.html
author: NVIDIA
published: 2024-10-22
created: 2026-11-23
description: DeepStream 7.1 官方文件目錄結構、新功能、支援平台與 GStreamer 管線架構總覽。
categorization: processor_architecture/GPU/nvidia/deepstream/v7.1/guide/GettingStarted
tags:
  - DeepStream
  - deepstream-7.1
  - Overview
  - GStreamer
  - nvidia
---

# DeepStream 7.1 Ch1 歡迎與文件總覽

## 官方文件目錄結構（濃縮版）

官方文件分為以下大類：
- **Getting Started**：歡迎頁、遷移指南、安裝、快速啟動、Docker 容器
- **Samples**：C/C++ 與 Python 範例、deepstream-app、deepstream-test5、deepstream-nmos
- **TAO Toolkit 整合**
- **Tutorials**
- **Performance / Accuracy**
- **Custom Model**
- **Key Features**：3D Sensor Fusion、BEVFusion、V2XFusion、Smart Video Record 等
- **Application Migration**：7.0 → 7.1
- **Plugin Guide**：約 40 個插件頁面
- **Troubleshooting and FAQ**
- **WSL2**
- **API Guide**
- **Service Maker**：Overview、C/C++、Python（alpha）、Flow/Pipeline API
- **Libraries**：開發者預覽版
- **Graph Composer**
- **Extension Manual**：約 50 個擴充頁面
- **Tools**
- **FAQ Guide**
- **Legal**

本筆記庫對應結構：
- `v7.1/guide/GettingStarted/` — 歡迎頁、遷移、安裝、快速啟動、Docker
- `v7.1/guide/PluginGuide/` — GStreamer 插件
- `v7.1/guide/` — ServiceMaker、Troubleshooting、WSL2、APIGuide、TAO 等單篇筆記

## DeepStream 7.1 新功能重點

7.1 針對多款 NVIDIA GPU 與 Jetson 平台新增功能支援，是首個支援 Ubuntu 22.04 LTS 的版本。官方特別提醒：開始開發前需先了解如何將自訂模型從 7.0 遷移至 7.1。

- 完整新功能清單（Triton 24.08、Service Maker Python Alpha、Tracker 強化、原始碼釋出等）參見 [[DS710-RN]]
- 遷移注意事項（TensorRT 版本相容性、calibration cache 重建）參見 [[DS710-GS-Ch2-Migration-Guide]]

## 支援平台

| 分類 | 支援清單 |
|------|----------|
| GPU | NVIDIA T4、Hopper、Ampere、ADA |
| Jetson | Orin NX、AGX Orin、Orin Nano |
| 作業系統 | Ubuntu 22.04 LTS |
| NVAIE 客戶 | 僅支援 x86 平台 |

## 核心功能

| 功能分類 | 說明 |
|----------|------|
| 串流輸入輸出 | 支援 USB/CSI 攝影機、檔案、RTSP 串流輸入；輸出可至螢幕、磁碟、RTSP 或雲端 |
| 硬體加速 | 使用 VIC、GPU、DLA、NVDEC、NVENC 硬體加速器 |
| 邊緣到雲端通訊 | 支援 SASL/Plain 驗證與雙向 TLS 的安全雙向訊息傳遞 |
| 訊息代理 | 內建支援 Kafka、MQTT、AMQP、Azure IoT，亦可自訂 adapter |
| 開發方式 | C/C++ 與 Python（透過 binding），以及無程式碼開發的 Graph Composer |
| 部署方式 | 可用 NGC 容器部署，並透過 Kubernetes 於邊緣進行調度；deepstream-app 完全可設定，deepstream-test1~test4 為入門範例程式 |

## 架構總覽（GStreamer 管線）

DeepStream 是建構於開源 GStreamer 框架上的圖形架構，提供超過 20 個硬體加速插件，插件間採零記憶體複製以支援高效能。典型管線分為以下階段：

```
輸入解碼 → 前處理(可選) → 批次化 → 推論 → 追蹤 → 視覺化 → 輸出
```

| 階段 | 插件 | 說明 |
|------|------|------|
| 1. 輸入與解碼 | `Gst-nvvideo4linux2` | 串流於 CPU 擷取，於 NVDEC 解碼 |
| 2. 前處理（可選） | `Gst-nvdewarper`、`Gst-nvvideoconvert` | 去魚眼校正與色彩轉換，運行於 GPU 或 VIC |
| 3. 批次化 | `Gst-nvstreammux` | 將多路幀資料批次化以供推論 |
| 4. 推論 | `Gst-nvinfer`（TensorRT）、`Gst-nvinferserver`（Triton） | TensorRT 透過 Gst-nvinfer 執行，Triton 透過 Gst-nvinferserver 執行，可運行於 GPU 或 DLA |
| 5. 追蹤 | `Gst-nvtracker` | 跨幀追蹤物件 |
| 6. 視覺化 | `Gst-nvdsosd` | 繪製 BBox、遮罩與標籤 |
| 7. 輸出 | `Gst-nvmsgconv`、`Gst-nvmsgbroker` | 結果可渲染、儲存、透過 RTSP 串流或傳送至雲端；Gst-nvmsgconv 將 metadata 轉換為 schema payload，Gst-nvmsgbroker 負責傳送 |

## 相關筆記

- [[DS710-GS-Ch2-Migration-Guide]] — DS 7.0 → 7.1 遷移指南
- [[DS710-GS-Ch3-Installation]] — 安裝指南（Jetson / x86 / ARM SBSA）
- [[DS800-ServiceMaker-Intro]] — DS 8.0 ServiceMaker（架構相近，可對照）
