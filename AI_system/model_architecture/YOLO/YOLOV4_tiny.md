---
title: YOLOv4-Tiny 參考資源
source: https://github.com/AlexeyAB/darknet
author:
published:
created: 2026-07-28
description: YOLOv4-Tiny 輕量化物件偵測模型的參考連結與架構說明。
categorization: AI_system/model_architecture/YOLO
tags:
  - YOLOv4-Tiny
  - YOLO
  - 物件偵測
  - 輕量化
  - 嵌入式
---

## 參考資源

| 資源 | 說明 |
|---|---|
| [YOLOv4-Tiny 詳細教學](https://medium.com/aiguys/yolov4-tiny-explained-8bae04b4c2b5) | 架構說明與訓練教學 |
| [YOLOv4-Tiny vs YOLOv4 比較](https://towardsdatascience.com/yolov4-tiny-or-yolov4-which-one-is-right-for-me-f29fd5b4e3a9) | 效能與精度的取捨分析 |
| [Custom YOLOv4-Tiny 訓練](https://medium.com/analytics-vidhya/train-a-custom-yolov4-tiny-object-detector-using-google-colab-b58be08c9593) | Google Colab 自訂資料集訓練 |

## YOLOv4-Tiny 架構概述

YOLOv4-Tiny 是 YOLOv4 的輕量版本，專為邊緣裝置（Jetson Nano、樹莓派等）設計：

```
Input (416×416)
    ↓
CSPDarknet53-Tiny Backbone（2個 CSP block）
    ↓
PANet Neck（輕量版）
    ↓
2個 Detection Head（13×13, 26×26）
```

## YOLOv4 vs YOLOv4-Tiny 比較

| 面向 | YOLOv4 | YOLOv4-Tiny |
|---|---|---|
| Backbone | CSPDarknet53 | CSPDarknet53-Tiny |
| 參數量 | ~64M | ~6M |
| mAP (COCO) | ~65% | ~40% |
| FPS (GTX 1080Ti) | ~62 | ~400+ |
| 適用場景 | 高精度需求 | 即時/邊緣部署 |
| Detection Heads | 3個尺度 | 2個尺度 |

## 適用場景

- **嵌入式部署**：Jetson Nano、Xavier NX
- **即時性需求高**：>30 FPS 要求
- **硬體資源受限**：RAM < 4GB

## 相關筆記

- [[YOLO/YOLOV7|YOLOv7]]
- [[YOLO/YOLOv8_yaml架構詳解|YOLOv8]]
- [[YOLO/YOLOX架構詳解|YOLOX]]
- [[model_architecture/YOLO/yolov4_github|YOLOv4 GitHub 資源]]
