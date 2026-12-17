---
title: YOLOv7 部署與論文筆記
source: https://hackmd.io/kZftj6AgQmWJsbXsswIwEQ
author:
published:
created: 2026-07-28
description: YOLOv7 在 Jetson 上的部署教學與論文架構重點筆記。
categorization: AI_system/model_architecture/YOLO
tags:
  - YOLOv7
  - YOLO
  - Jetson
  - 部署
  - 論文筆記
---

## 參考資源

| 資源 | 說明 |
|---|---|
| [Deploy YOLOv7 on Nvidia Jetson](https://hackmd.io/kZftj6AgQmWJsbXsswIwEQ) | Jetson 系列部署 YOLOv7 的完整流程 |
| [YOLOv7 論文筆記](https://hackmd.io/xhLeIsoSToW0jL61QRWDcQ) | 論文核心架構分析 |

## YOLOv7 核心創新

YOLOv7 論文（2022）提出多項訓練技術改進：

### E-ELAN（Extended Efficient Layer Aggregation Networks）
- 擴展 YOLO 中 CSP 架構的特徵聚合方式
- 在不破壞梯度流的前提下，更有效整合不同層特徵

### Model Scaling for Concatenation-based Models
- 針對模型深度/寬度縮放提出複合縮放策略
- 避免縮放時特徵圖通道不匹配

### Trainable Bag-of-Freebies（免費漲點技術）
- **Re-parameterization planning**：訓練時多分支、推論時合併為單一分支
- **Coarse-to-fine lead guided label assignment**：多尺度標籤分配策略

## Jetson 部署流程

```bash
# 1. 轉換為 TensorRT engine
python export.py --weights yolov7.pt --include engine --device 0

# 2. 推論
python detect.py --weights yolov7.engine --source 0  # 攝影機即時
```

## YOLOv7 效能（COCO val）

| 模型 | mAP | FPS (V100) | 參數量 |
|---|---|---|---|
| YOLOv7 | 51.4% | 161 | 36.9M |
| YOLOv7-X | 53.1% | 114 | 71.3M |
| YOLOv7-W6 | 54.9% | 84 | 70.4M |

## 相關筆記

- [[YOLO/YOLOV4_tiny|YOLOv4-Tiny]]
- [[YOLO/YOLOv8_yaml架構詳解|YOLOv8]]
- [[YOLO/YOLOX架構詳解|YOLOX]]
- [[YOLO/two_decoupled_heads|Decoupled Head 設計]]
