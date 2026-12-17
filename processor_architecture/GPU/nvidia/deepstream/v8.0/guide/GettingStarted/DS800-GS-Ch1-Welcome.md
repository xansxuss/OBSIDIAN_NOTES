---
title: "DeepStream 8.0 — Getting Started Ch1：歡迎與架構概觀"
source: https://docs.nvidia.com/metropolis/deepstream/8.0/text/DS_Overview.html
author:
published:
created: 2026-11-20
description: DeepStream SDK 核心概念、硬體加速架構與適用場景概觀
categorization: processor_architecture/GPU/nvidia/deepstream/v8.0/guide/GettingStarted
tags:
  - DeepStream
  - NVIDIA
  - 推論框架
  - GStreamer
  - 影像分析
  - TensorRT
  - Triton
---

## 什麼是 DeepStream

DeepStream 是 NVIDIA 推出的串流分析工具包，用於構建 AI 驅動的影像分析應用。核心架構基於 [[GStreamer]] pipeline，透過硬體加速插件實現高效推論。

底層依賴 CUDA-X 技術棧：
- [[CUDA]] — GPU 平行運算
- [[TensorRT]] — AI 推論加速
- [[Triton Inference Server]] — 多模型推論服務
- NVIDIA 多媒體函式庫 — 硬體編解碼

> **重要**：DS 8.0 開始前，需先了解如何將 7.1 自訂模型遷移至 8.0。

## DS 8.0 支援平台

- **dGPU（x86）**：NVIDIA T4、Ampere、Hopper、Ada Lovelace、Blackwell
- **Jetson**：AGX Thor（新增）
- **ARM SBSA**：GH200、GB200
- **OS**：Ubuntu 24.04 LTS（新增支援）
- **NVAIE 客戶**：僅支援 x86 平台

## 核心硬體加速元件

| 元件 | 說明 |
|------|------|
| NVDEC | 硬體影像解碼 |
| NVENC | 硬體影像編碼 |
| GPU | AI 推論、影像後處理 |
| VIC（Jetson）| 影像轉換加速器 |
| DLA（Jetson）| 深度學習加速器（Thor 不支援） |

## 架構概念

DeepStream 應用本質上是 **GStreamer pipeline**，由多個硬體加速 Gst 插件串接而成。資料流向：

```
輸入源（RTSP/檔案/USB攝影機）
  → 解碼（NVDEC）
  → 前處理（縮放/格式轉換）
  → AI 推論（nvinfer / nvinferserver）
  → 追蹤（nvtracker）
  → OSD 疊加（nvosd）
  → 輸出（顯示/RTSP/錄製）
```

## 雙向通訊（Bidirectional Messaging）

DS 8.0 支援雙向訊息傳遞，可透過訊息代理（MQTT、Kafka 等）與後端系統進行即時通訊，實現遠端控制與事件回報。

## 部署方式

- **裸機**：直接安裝 SDK
- **容器**：使用 NVIDIA Container Runtime，映像檔於 NGC 取得

## 相關筆記

- [[TRT1050-REF-ONNX-Opset-Guide]] — TensorRT 推論引擎
- Ch2 Migration Guide
- Ch3 Installation
- Ch4 Quickstart Guide
- Ch5 Docker Containers
