---
title: "DeepStream 8.0 — Getting Started Ch1：歡迎與架構概觀"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Overview.html
author:
published:
created: 2026-11-20
description: DeepStream SDK 核心概念、硬體加速架構與適用場景概觀
categorization: edge_AI/deepstream/v8.0/GettingStarted
tags:
  - DeepStream
  - NVIDIA
  - 推論框架
  - GStreamer
  - 邊緣AI
  - 影像分析
  - TensorRT
  - Triton
---

## 什麼是 DeepStream SDK

DeepStream 是 NVIDIA 的串流分析工具包，專為建置 AI 視訊分析應用設計。輸入來源支援 USB/CSI 攝影機、本地影片檔或 RTSP 串流，利用 AI 與電腦視覺從影像像素萃取洞察資訊。

### 典型應用場景

| 領域 | 應用 |
|------|------|
| 智慧城市 | 交通流量分析、行人偵測 |
| 醫療 | 健康與安全監控（醫院場景） |
| 零售 | 自助結帳、來客分析 |
| 製造 | 零件瑕疵檢測 |

---

## 核心架構

### 底層框架堆疊

```
應用層（deepstream-app / deepstream-test1~4 / 自訂應用）
    ↓
DeepStream 插件層（20+ 硬體加速 GStreamer Plugins）
    ↓
底層函式庫：CUDA / TensorRT / Triton Inference Server / 多媒體函式庫
    ↓
硬體：NVDEC / NVENC / GPU / VIC / DLA
```

- 以開源 **GStreamer** 建構最佳化的圖形（Graph）架構
- 插件間採用**零拷貝（Zero-Copy）**傳遞資料，降低記憶體頻寬消耗
- DeepStream 將底層函式庫封裝為插件，開發者不需個別學習各函式庫

### 硬體加速元件

| 加速器 | 負責工作 |
|--------|---------|
| **NVDEC** | 影像解碼 |
| **NVENC** | 影像編碼 |
| **GPU** | 影像前處理、推論 |
| **VIC**（Vision Image Compositor） | 影像色彩轉換、合成等前處理 |
| **DLA**（Deep Learning Accelerator） | 深度學習推論（Jetson 平台） |

---

## GStreamer 管線流程

```
輸入來源（RTSP / 本地檔 / 攝影機）
    ↓ Gst-nvvideo4linux2（NVDEC 解碼）
    ↓ Gst-nvdewarper（魚眼/360° 校正，選用）
    ↓ Gst-nvvideoconvert（色彩格式轉換，GPU/VIC）
    ↓ Gst-nvstreammux（多路批次組合）
    ↓ Gst-nvinfer（TensorRT 推論）
      或 Gst-nvinferserver（Triton：TF/PyTorch/ONNX）
    ↓ Gst-nvtracker（多物件追蹤）
    ↓ Gst-nvdsosd（邊界框/遮罩/標籤視覺化）
    ↓ 輸出：螢幕顯示 / 本地儲存 / RTSP 推流
         / Gst-nvmsgconv + Gst-nvmsgbroker（IoT 雲端傳送）
```

### 關鍵插件說明

| 插件 | 功能 |
|------|------|
| [[Gst-nvinfer]] | 使用 [[TensorRT]] 進行原生推論 |
| [[Gst-nvinferserver]] | 透過 [[Triton Inference Server]] 執行 TF/PyTorch/ONNX 模型 |
| [[Gst-nvstreammux]] | 多路影格組成批次，提升推論效率 |
| [[Gst-nvtracker]] | 多物件追蹤，支援 IOU/NvSORT/NvDeepSORT/NvDCF |
| Gst-nvmsgbroker | 雲端訊息傳送，支援 Kafka、MQTT、AMQP、Azure IoT |

---

## Python 支援

- 使用 **Gst-Python** 建構管線，可在管線任意位置掛載 probe 函式存取中繼資料
- 底層資料為 C 原生型別，需透過 **PyBindings** 或 NumPy 封裝層在 Python 中存取
- 推論後的 tensor 需經解析與聚類演算法才能產生邊界框
- 詳細參考：Python Sample Apps and Bindings Source Details

---

## 部署平台與容器化

| 部署方式 | 說明 |
|---------|------|
| **邊緣裝置** | NVIDIA Jetson（AGX Orin、AGX Thor） |
| **資料中心/邊緣 GPU** | T4、A100 等 dGPU |
| **容器** | NGC 提供預建映像，透過 NVIDIA Container Runtime 部署 |
| **編排** | Kubernetes + Helm chart（NGC 提供範例） |
| **通訊安全** | SASL/Plain 驗證、雙向 TLS |

---

## DeepStream 8.0 新增重點

- 新增對 **NVIDIA Blackwell** 架構 GPU 與 **Jetson AGX Thor** 的支援
- 支援 **Ubuntu 24.04 LTS**
- 從 DeepStream 7.1 升級的自訂模型需確認遷移方式（見 [[DS80-Migration-Guide]]）
- NVAIE 客戶目前僅支援 x86 平台

---

## 參考應用

| 應用 | 說明 |
|------|------|
| **deepstream-app** | 功能完整的端到端設定式範例，也是效能基準測試工具 |
| **deepstream-test1~4** | 由淺入深入門範例（C/C++ 與 Python 均有） |
| **Graph Composer** | 圖形化介面，無需程式碼即可建立管線 |
